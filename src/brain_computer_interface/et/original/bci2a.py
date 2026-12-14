"""BCI Competition IV-2a 的官方口径数据加载与预处理。

对应 ``et/original/eegconformer4bci2a.py`` 所配套的官方预处理
（``eeyhsong/EEG-Conformer/preprocessing/BCIIV2a.m``）：

* ``A0xT.mat`` / ``A0xE.mat`` 各含 288 个试次、22 个 EEG 通道（后 3 列为 EOG）；
* 试次窗从 mat 的 ``trial`` 起点后 2 s 开始、取 4 s（250 Hz → 1000 点），即
  相对试次起点的 ``[2, 6)`` 秒；
* 4–40 Hz Chebyshev II 带通（6 阶、60 dB 阻带），逐试次 ``filtfilt``；
* 训练集全局 mean/std 同时用于测试集（官方 ``get_source_data`` 的做法）。

``trial`` 是注视叉出现时刻（t=0），cue 在 t=2 s。这一点用受试者 1 的
C3/C4 8–13 Hz 功率时程验证过：功率在 t=2 s 处从 38.5 骤降到 14.9，
因此取 ``[0, 4)`` 只会覆盖 cue 后 2 s 的运动想象。
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import cheby2, filtfilt

from brain_computer_interface.et.data import bnci_mat_path, configure_bnci2014

#: moabb ``BNCI2014_001`` 的 22 个 EEG 通道（顺序即 mat 的前 22 列）。
EEG_CH_NAMES = (
    "Fz",
    "FC3",
    "FC1",
    "FCz",
    "FC2",
    "FC4",
    "C5",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "C6",
    "CP3",
    "CP1",
    "CPz",
    "CP2",
    "CP4",
    "P1",
    "Pz",
    "P2",
    "POz",
)

CLASS_NAMES = ("left_hand", "right_hand", "feet", "tongue")

DEFAULT_SFREQ = 250.0
#: 每个 session 的试次数（官方脚本按 288 写死）。
TRIALS_PER_SESSION = 288


@dataclass(frozen=True)
class SessionData:
    """单个 session 的试次张量与元信息。

    Attributes
    ----------
    X : numpy.ndarray
        ``(n_trials, 22, n_times)``，单位为 µV，尚未做全局标准化。
    y : numpy.ndarray
        ``(n_trials,)``，取值 ``0..3``，顺序同 :data:`CLASS_NAMES`。
    subject : int
        受试者编号（1–9）。
    session : str
        ``"T"``（session 1）或 ``"E"``（session 2）。
    sfreq : float
        采样率（Hz）。
    """

    X: np.ndarray
    y: np.ndarray
    subject: int
    session: str
    sfreq: float

    @property
    def n_trials(self) -> int:
        """试次数。"""
        return int(self.X.shape[0])


def _bandpass_coeffs(
    sfreq: float,
    l_freq: float,
    h_freq: float,
    order: int = 6,
    stop_db: float = 60.0,
) -> tuple[np.ndarray, np.ndarray]:
    """构造与 MATLAB ``cheby2(6, 60, [Wl*2 Wh*2]/fc)`` 等价的带通系数。

    注意 MATLAB 的 ``Wn`` 以 Nyquist 为 1，因此 ``[4*2, 40*2]/250`` 与
    scipy 的 ``[4/(250/2), 40/(250/2)]`` 是同一组归一化频率。
    """
    nyquist = sfreq / 2.0
    high = min(h_freq, nyquist - 1.0)
    if not 0 < l_freq < high < nyquist:
        raise ValueError(
            f"非法带通 [{l_freq}, {h_freq}] Hz（采样率 {sfreq} Hz，Nyquist {nyquist} Hz）"
        )
    b, a = cheby2(
        order,
        stop_db,
        [l_freq / nyquist, high / nyquist],
        btype="band",
        output="ba",
    )
    return np.asarray(b), np.asarray(a)


def load_session(
    subject: int,
    session: str,
    *,
    window_start_seconds: float = 2.0,
    window_seconds: float = 4.0,
    l_freq: float = 4.0,
    h_freq: float = 40.0,
    filter_mode: str = "epoch",
    n_chans: int = 22,
) -> SessionData:
    """加载并预处理一个 session，返回官方式 ``(n_trials, 22, n_times)``。

    Parameters
    ----------
    subject : int
        受试者编号（1–9）。
    session : str
        ``"T"`` 或 ``"E"``。
    window_start_seconds : float
        相对试次起点（注视叉出现）的窗起点，官方为 2 s。
    window_seconds : float
        窗长，官方为 4 s。
    l_freq, h_freq : float
        带通截止频率，官方为 4–40 Hz。
    filter_mode : str
        ``"epoch"``（逐试次 ``filtfilt``，与官方 ``BCIIV2a.m`` 一致）或
        ``"continuous"``（先对连续信号滤波再切窗，边界更干净）。
    n_chans : int
        保留的 EEG 通道数，官方取 mat 的前 22 列。

    Returns
    -------
    SessionData
        试次张量、标签与元信息。``X`` 为 ``float32``。
    """
    session = session.upper()
    if session not in ("T", "E"):
        raise ValueError(f"session 只能是 'T' 或 'E'，收到 {session!r}")

    filename = bnci_mat_path(subject, session)
    if not Path(filename).is_file():
        raise FileNotFoundError(
            f"缺少 {filename}；参考 EXPLORATION.md §10.2 的 curl 命令下载，"
            "或加 --allow-download 让 moabb 自动下载。"
        )

    mat = loadmat(str(filename), struct_as_record=False, squeeze_me=True)
    runs = np.atleast_1d(mat["data"])
    sfreq = float(runs[0].fs)
    start_offset = int(round(window_start_seconds * sfreq))
    n_times = int(round(window_seconds * sfreq))
    if start_offset < 0:
        raise ValueError(f"window_start_seconds 必须非负，收到 {window_start_seconds}")

    b, a = _bandpass_coeffs(sfreq, l_freq, h_freq)
    # MATLAB filtfilt 的默认边界长度为 3*(nfilt-1)，nfilt = max(len(a), len(b))
    padlen = 3 * (max(len(a), len(b)) - 1)
    epochs: list[np.ndarray] = []
    labels: list[int] = []
    skipped = 0

    for run in runs:
        X_run = np.asarray(run.X, dtype=np.float64)
        trial = np.asarray(run.trial).ravel().astype(np.int64)
        y_run = np.asarray(run.y).ravel().astype(np.int64)
        if trial.size == 0:
            continue
        if filter_mode == "continuous":
            X_run = np.nan_to_num(X_run, nan=0.0, posinf=0.0, neginf=0.0)
            X_run = filtfilt(b, a, X_run, axis=0, padlen=padlen)
        elif filter_mode != "epoch":
            raise ValueError(f"未知 filter_mode={filter_mode!r}，可选 epoch/continuous")

        for position, label in zip(trial, y_run):
            # mat 的 trial 是 1-based；官方 s((Pos+500):(Pos+1499), :) 对应
            # 0-based 的 (Pos-1)+500 起、共 1000 点。
            start = int(position) - 1 + start_offset
            stop = start + n_times
            if start < 0 or stop > X_run.shape[0]:
                skipped += 1
                continue
            epochs.append(X_run[start:stop, :n_chans].T)
            labels.append(int(label) - 1)

    if not epochs:
        raise ValueError(f"受试者 {subject} session {session} 没有可用试次")
    if skipped:
        print(
            f"[subject {subject:02d}/{session}] 跳过 {skipped} 个越界试次",
            flush=True,
        )

    X = np.stack(epochs).astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    if filter_mode == "epoch":
        X = filtfilt(b, a, X, axis=-1, padlen=padlen)
    y = np.asarray(labels, dtype=np.int64)
    return SessionData(
        X=X.astype(np.float32),
        y=y,
        subject=int(subject),
        session=session,
        sfreq=sfreq,
    )


def standardize_global(
    train: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict]:
    """用训练集的全局 mean/std 标准化训练集与测试集（官方做法）。

    Returns
    -------
    tuple
        ``(train_standardized, test_standardized, {"mean": float, "std": float})``。
        两个数组均为 ``float32``。
    """
    mean = float(np.mean(train, dtype=np.float64))
    std = float(np.std(train, dtype=np.float64))
    if not np.isfinite(std) or std <= 0:
        raise ValueError(f"训练集标准差非法：{std}")
    train_z = ((train - mean) / std).astype(np.float32)
    test_z = ((test - mean) / std).astype(np.float32)
    return train_z, test_z, {"mean": mean, "std": std}


def load_subject(
    subject: int,
    *,
    window_start_seconds: float = 2.0,
    window_seconds: float = 4.0,
    l_freq: float = 4.0,
    h_freq: float = 40.0,
    filter_mode: str = "epoch",
    standardize: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """按官方协议加载一名受试者：session T 训练、session E 测试。

    Returns
    -------
    tuple
        ``(X_train, y_train, X_test, y_test, meta)``；``meta`` 记录采样率、
        标准化统计、试次数等，便于写进记录。
    """
    configure_bnci2014([subject])
    train = load_session(
        subject,
        "T",
        window_start_seconds=window_start_seconds,
        window_seconds=window_seconds,
        l_freq=l_freq,
        h_freq=h_freq,
        filter_mode=filter_mode,
    )
    test = load_session(
        subject,
        "E",
        window_start_seconds=window_start_seconds,
        window_seconds=window_seconds,
        l_freq=l_freq,
        h_freq=h_freq,
        filter_mode=filter_mode,
    )

    if train.n_trials != TRIALS_PER_SESSION or test.n_trials != TRIALS_PER_SESSION:
        print(
            f"[subject {subject:02d}] 注意：T/E 试次数为 "
            f"{train.n_trials}/{test.n_trials}，官方为 {TRIALS_PER_SESSION}",
            flush=True,
        )

    meta = {
        "sfreq": train.sfreq,
        "ch_names": list(EEG_CH_NAMES),
        "n_train": train.n_trials,
        "n_test": test.n_trials,
        "window_start_seconds": window_start_seconds,
        "window_seconds": window_seconds,
        "l_freq": l_freq,
        "h_freq": h_freq,
        "filter_mode": filter_mode,
        "standardize": standardize,
    }

    if standardize:
        X_train, X_test, stats = standardize_global(train.X, test.X)
        meta.update(stats)
    else:
        X_train, X_test = train.X, test.X
        meta.update({"mean": None, "std": None})

    return X_train, train.y, X_test, test.y, meta
