"""数据集定位（Shin2017A / BCI IV-2a）与试次缓存。

支持两个数据集，二者共用同一套预处理与折划分协议，便于横向比较：

* ``Shin2017A``（默认）：本机已有一份从 NEMAR 镜像下来的 BIDS 派生数据
  （``~/mne_data/NEMAR/nm000267/sourcedata/subject NN/with occular artifact``），
  目录名与 moabb ``bbci_eeg_fnirs`` 期望的 ``EEG/subject NN/...`` 完全一致，因此
  只需把 ``MNE_DATASETS_BBCIFNIRS_PATH`` 指向一个包含该软链的目录，moabb 就会
  直接读本地文件而不会去下载那个 1 GB 的慢速 zip；
* ``BNCI2014_001``（BCI Competition IV-2a）：9 名受试者、2 个 session、
  每 session 288 试次（左/右/双脚/舌头各 72），22 个 EEG 通道、250 Hz、
  ``[+2, +6) s`` 的 4 s 任务窗，单被试试次数是 ``Shin2017A`` 的近 10 倍。
  moabb 把该数据放在 ``<MNE_DATASETS_BNCI_PATH>/MNE-bnci-data/~bci/database/001-2014``
  （缺省 ``~/mne_data``），本模块只校验本地文件，不做隐式下载。

``configure_shin2017`` / ``configure_bnci2014`` 负责本地接线（幂等），
``load_subject_cached`` 负责把 ``(X, y, ch_names)`` 缓存成 ``npz``，避免每次
实验都重新解析上百 MB 的 mat 文件。
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from brain_computer_interface.eeg_fnirs.train_all_subjects import (
    load_subject_with_channels,
)

DATASET_NAME = "Shin2017A"
NEMAR_SOURCE = Path("/root/mne_data/NEMAR/nm000267/sourcedata")


@dataclass(frozen=True)
class DatasetSpec:
    """数据集的静态元信息：受试者、窗长、采样率与类别顺序。

    Attributes
    ----------
    name : str
        moabb 里的数据集类名。
    subjects : tuple[int, ...]
        可用的受试者编号。
    window_seconds : float
        单试次窗长（秒），由数据集的 MI 区间决定。
    sfreq : float
        采样率（Hz），决定 tokenizer 里“1 s 块”对应的采样点数。
    class_names : tuple[str, ...]
        moabb 事件名，顺序即标签编码（第 i 个 → 标签 i）。
    note : str
        写进报告的一行说明。
    """

    name: str
    subjects: tuple[int, ...]
    window_seconds: float
    sfreq: float
    class_names: tuple[str, ...]
    note: str

    @property
    def n_classes(self) -> int:
        """类别数。"""
        return len(self.class_names)


DATASET_SPECS: dict[str, DatasetSpec] = {
    "Shin2017A": DatasetSpec(
        name="Shin2017A",
        subjects=tuple(range(1, 30)),
        window_seconds=10.0,
        sfreq=200.0,
        class_names=("left_hand", "right_hand"),
        note="30 通道、200 Hz、10 s 窗，每被试 60 试次（左/右手）",
    ),
    "BNCI2014_001": DatasetSpec(
        name="BNCI2014_001",
        subjects=tuple(range(1, 10)),
        window_seconds=4.0,
        sfreq=250.0,
        class_names=("left_hand", "right_hand", "feet", "tongue"),
        note=(
            "BCI IV-2a：22 通道、250 Hz、4 s 窗，每被试 2×288 试次（4 类）；"
            "当前切窗为 trial 起点后 0–4 s，官方 EEGConformer 口径的 2–6 s 见 "
            "et/original/bci2a.py"
        ),
    ),
}

DATASET_NAMES = tuple(DATASET_SPECS)

# ``--classes`` 的取值：``lr`` 只用左/右手（与 Shin2017A 可比），``all`` 用全部类别。
CLASS_SETS = {"lr": ("left_hand", "right_hand"), "all": None}


def dataset_spec(dataset: str = DATASET_NAME) -> DatasetSpec:
    """返回数据集元信息，名字非法时给出可选项。"""
    if dataset not in DATASET_SPECS:
        raise ValueError(f"未知数据集 {dataset!r}，可选：{', '.join(DATASET_NAMES)}")
    return DATASET_SPECS[dataset]


def resolve_classes(dataset: str = DATASET_NAME, classes: str = "auto") -> tuple[str, ...]:
    """把 ``--classes`` 解析成具体的事件名序列（顺序即标签编码）。

    Parameters
    ----------
    dataset : str
        数据集名。
    classes : str
        ``"auto"``（默认，等价于 ``"lr"``）、``"lr"``（左/右手）或 ``"all"``
        （数据集原生全部类别）。

    Returns
    -------
    tuple[str, ...]
        与标签 0..K-1 一一对应的事件名；``Shin2017A`` 只有 ``("left_hand",
        "right_hand")``，因此两种取值结果相同。
    """
    spec = dataset_spec(dataset)
    key = "lr" if classes in (None, "auto") else classes
    if key not in CLASS_SETS:
        raise ValueError(f"未知的 classes={classes!r}，可选：auto、lr、all")
    wanted = CLASS_SETS[key] or spec.class_names
    missing = [name for name in wanted if name not in spec.class_names]
    if missing:
        raise ValueError(
            f"数据集 {dataset} 没有类别 {missing}，可选：{spec.class_names}"
        )
    return tuple(wanted)


def class_tag(classes: str = "auto") -> str:
    """``--classes`` 的短标签，用于缓存文件名。"""
    return "all" if classes == "all" else "lr"


def configure_shin2017(base: Optional[Path] = None) -> Path:
    """确保 moabb 能离线读到 ``Shin2017A``，返回 ``MNE_DATASETS_BBCIFNIRS_PATH``。

    如果环境变量已经设置，直接沿用；否则在 ``~/mne_data/shin_moabb`` 下建立
    ``MNE-eegfnirs-data/EEG`` → NEMAR ``sourcedata`` 的软链，并写入环境变量。

    Parameters
    ----------
    base : Path | None
        存放 ``MNE-eegfnirs-data`` 的根目录，缺省为 ``~/mne_data/shin_moabb``。

    Returns
    -------
    Path
        实际生效的 ``MNE_DATASETS_BBCIFNIRS_PATH``。
    """
    existing = os.environ.get("MNE_DATASETS_BBCIFNIRS_PATH")
    if existing:
        return Path(existing)

    base = Path(base) if base is not None else Path.home() / "mne_data" / "shin_moabb"
    eeg_dir = base / "MNE-eegfnirs-data" / "EEG"
    if not eeg_dir.exists():
        if not NEMAR_SOURCE.is_dir():
            raise FileNotFoundError(
                f"既没有设置 MNE_DATASETS_BBCIFNIRS_PATH，也找不到本地 NEMAR 缓存 "
                f"{NEMAR_SOURCE}；请先下载 Shin2017A 或手动指定数据目录"
            )
        eeg_dir.parent.mkdir(parents=True, exist_ok=True)
        eeg_dir.symlink_to(NEMAR_SOURCE, target_is_directory=True)
    os.environ["MNE_DATASETS_BBCIFNIRS_PATH"] = str(base)
    return base


def bnci_data_root() -> Path:
    """返回 moabb 存放 BNCI 系列数据的根目录（缺省 ``~/mne_data``）。"""
    from moabb.datasets.download import get_dataset_path

    return Path(get_dataset_path("BNCI", None))


def bnci_mat_path(subject: int, run: str = "T") -> Path:
    """返回 moabb 期望的单个 ``A<SS><T|E>.mat`` 路径。

    路径由 mne 的 ``_url_to_local_path`` 从官方 URL 推出，与
    ``moabb.datasets.bnci._load_data_001_2014`` 内部一致；``run`` 为 ``"T"``
    （session 1）或 ``"E"``（session 2）。
    """
    from mne.utils import _url_to_local_path
    from moabb.datasets.bnci.base import BNCI_URL

    url = f"{BNCI_URL}001-2014/A{subject:02d}{run}.mat"
    return Path(_url_to_local_path(url, str(bnci_data_root() / "MNE-bnci-data")))


def configure_bnci2014(
    subjects: Optional[Sequence[int]] = None, allow_download: bool = False
) -> Path:
    """确保 BCI IV-2a（``BNCI2014_001``）的 mat 文件已在本机。

    moabb 的 BNCI 下载地址（``bnci-horizon-2020.eu``）在部分网络下不可达，
    因此默认只校验本地文件、不发起下载；缺失时抛出 ``FileNotFoundError`` 并给出
    可复制的 ``curl`` 命令（镜像 ``lampx.tugraz.at`` 与官方内容一致）。

    Parameters
    ----------
    subjects : sequence[int] | None
        需要检查的受试者，缺省为全部 9 名。
    allow_download : bool
        为真时把 moabb 的下载源固定为 ``upstream``，缺失文件交给 moabb 自己下载。

    Returns
    -------
    Path
        ``MNE-bnci-data`` 所在的根目录（即 ``MNE_DATASETS_BNCI_PATH``）。
    """
    # NEMAR 镜像对 BNCI 系列是可选来源；本机不通时不必每次打印回退告警
    os.environ.setdefault("MOABB_DOWNLOAD_PROVIDER", "upstream")
    root = bnci_data_root()
    if allow_download:
        return root

    subjects = list(
        subjects if subjects is not None else dataset_spec("BNCI2014_001").subjects
    )
    missing = [
        path
        for subject in subjects
        for path in (bnci_mat_path(subject, "T"), bnci_mat_path(subject, "E"))
        if not path.is_file()
    ]
    if missing:
        from moabb.datasets.bnci.base import BNCI_URL

        hint = "\n".join(
            f"  curl -L -o '{path}' '{BNCI_URL}001-2014/{path.name}'"
            for path in missing[:4]
        )
        raise FileNotFoundError(
            f"缺少 BCI IV-2a 数据文件（{len(missing)} 个），例如：\n{hint}\n"
            f"目标目录：{missing[0].parent}\n"
            "可并行下载全部 18 个文件，或加 --allow-download 让 moabb 自动下载。"
        )
    return root


def cache_path(
    cache_dir: Path,
    subject: int,
    window_seconds: Optional[float] = None,
    dataset: str = DATASET_NAME,
    classes: str = "auto",
) -> Path:
    """返回单名受试者的缓存文件名，数据集、窗长与类别集都写进文件名。

    ``Shin2017A`` 保持历史命名 ``sub-XX_win<s>s.npz``，以免旧缓存失效；
    其它数据集使用 ``<dataset>_sub-XX_win<s>s_<lr|all>.npz``。
    """
    spec = dataset_spec(dataset)
    window_seconds = spec.window_seconds if window_seconds is None else window_seconds
    if dataset == DATASET_NAME:
        return Path(cache_dir) / f"sub-{subject:02d}_win{window_seconds:g}s.npz"
    return (
        Path(cache_dir)
        / f"{dataset}_sub-{subject:02d}_win{window_seconds:g}s_{class_tag(classes)}.npz"
    )


def load_bnci2014_subject_with_channels(
    subject: int,
    classes: Sequence[str] = ("left_hand", "right_hand"),
    window_seconds: Optional[float] = None,
    notch_hz: float = 50.0,
    l_freq: float = 8.0,
    h_freq: float = 30.0,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """加载并预处理 BCI IV-2a 的单个受试者，返回 ``(X, y, ch_names)``。

    预处理与 ``Shin2017A`` 共用同一套顺序（陷波 → 只留 EEG → V 转 µV →
    带通 → 指数滑动标准化），只把带通默认改成运动想象常用的 8–30 Hz。
    两个 session 的 12 个 run 会被拼成一个数据集，标签来自 moabb 的标注。

    Parameters
    ----------
    subject : int
        受试者编号（1–9）。
    classes : sequence[str]
        要保留的事件名，顺序即标签编码；缺省为左/右手两类。
    window_seconds : float | None
        单试次窗长（秒），缺省用数据集元信息里的 4 s。
    notch_hz : float
        工频陷波频率，0 表示关闭。
    l_freq, h_freq : float
        带通截止频率，``h_freq <= 0`` 时不做带通。

    Notes
    -----
    当前实现用 ``trial_start_offset_samples=0``，即相对 mat ``trial``（注视叉）
    的 **0–4 s**；官方 EEGConformer 的 2–6 s 窗在
    :mod:`brain_computer_interface.et.original.bci2a` 中单独实现。

    Returns
    -------
    X : numpy.ndarray
        ``(n_trials, n_chans, n_times)``，单位为 µV。
    y : numpy.ndarray
        ``(n_trials,)``，取值 ``0..K-1``，顺序同 ``classes``。
    ch_names : list[str]
        与 ``X`` 第二维对应的通道名。
    """
    from braindecode.datasets import MOABBDataset
    from braindecode.preprocessing import (
        Preprocessor,
        create_windows_from_events,
        exponential_moving_standardize,
        preprocess,
    )

    spec = dataset_spec("BNCI2014_001")
    configure_bnci2014([subject])
    window_seconds = spec.window_seconds if window_seconds is None else window_seconds
    mapping = {name: index for index, name in enumerate(classes)}

    dataset = MOABBDataset(dataset_name="BNCI2014_001", subject_ids=[subject])
    sfreq = float(dataset.datasets[0].raw.info["sfreq"])

    preprocessors = []
    if notch_hz:
        preprocessors.append(
            Preprocessor("notch_filter", freqs=notch_hz, apply_on_array=False)
        )
    preprocessors += [
        Preprocessor("pick_types", eeg=True, meg=False, stim=False),
        Preprocessor(lambda data: np.multiply(data, 1e6)),  # V -> µV
        Preprocessor("filter", l_freq=l_freq, h_freq=h_freq if h_freq > 0 else None),
        Preprocessor(
            exponential_moving_standardize,
            factor_new=1e-3,
            init_block_size=int(round(4.0 * sfreq)),
        ),
    ]
    preprocess(dataset, preprocessors, n_jobs=1)

    window_size = int(round(window_seconds * sfreq))
    windows = create_windows_from_events(
        dataset,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=window_size,
        window_stride_samples=window_size,
        mapping=mapping,
        preload=True,
    )
    X = np.stack([windows[i][0] for i in range(len(windows))]).astype(np.float32)
    y = np.array([windows[i][1] for i in range(len(windows))], dtype=np.int64)
    ch_names = list(dataset.datasets[0].raw.info["ch_names"])
    return X, y, ch_names


def load_subject_cached(
    subject: int,
    cache_dir: Path,
    window_seconds: Optional[float] = None,
    notch_hz: float = 50.0,
    refresh: bool = False,
    dataset: str = DATASET_NAME,
    classes: str = "auto",
    l_freq: Optional[float] = None,
    h_freq: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """读取（必要时生成）单名受试者的 ``(X, y, ch_names)`` 缓存。

    Parameters
    ----------
    subject : int
        受试者编号（``Shin2017A`` 为 1–29，``BNCI2014_001`` 为 1–9）。
    cache_dir : Path
        缓存目录，文件名见 :func:`cache_path`。
    window_seconds : float | None
        单试次窗长（秒），缺省取数据集元信息里的值。
    notch_hz : float
        工频陷波频率，0 表示关闭。
    refresh : bool
        为真时忽略已有缓存重新生成。
    dataset : str
        ``Shin2017A`` 或 ``BNCI2014_001``。
    classes : str
        ``auto`` / ``lr`` / ``all``，见 :func:`resolve_classes`。
    l_freq, h_freq : float | None
        ``BNCI2014_001`` 的带通截止频率，缺省 8–30 Hz；``Shin2017A`` 走既有的
        0.5–40 Hz 流程，这两个参数被忽略。

    Returns
    -------
    X : numpy.ndarray
        ``(n_trials, n_chans, n_times)``，单位为 µV。
    y : numpy.ndarray
        ``(n_trials,)``，取值 ``0..K-1``，顺序同 :func:`resolve_classes`。
    ch_names : list[str]
        与 ``X`` 第二维对应的通道名。
    """
    spec = dataset_spec(dataset)
    window_seconds = spec.window_seconds if window_seconds is None else window_seconds
    path = cache_path(
        cache_dir, subject, window_seconds, dataset=dataset, classes=classes
    )
    if path.is_file() and not refresh:
        data = np.load(path, allow_pickle=False)
        return data["X"], data["y"], [str(name) for name in data["ch_names"]]

    if dataset == DATASET_NAME:
        configure_shin2017()
        X, y, ch_names = load_subject_with_channels(
            subject, window_seconds=window_seconds, notch_hz=notch_hz
        )
    else:
        X, y, ch_names = load_bnci2014_subject_with_channels(
            subject,
            classes=resolve_classes(dataset, classes),
            window_seconds=window_seconds,
            notch_hz=notch_hz,
            l_freq=8.0 if l_freq is None else l_freq,
            h_freq=30.0 if h_freq is None else h_freq,
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    names = np.array(ch_names, dtype="U16")
    np.savez_compressed(path, X=X, y=y, ch_names=names)
    return X, y, ch_names
