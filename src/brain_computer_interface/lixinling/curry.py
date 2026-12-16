"""CURRY 格式（``.cdt`` + ``.cdt.dpo``）读取，支持直接从 zip 读取。

本数据是 CURRY 9 / SynAmps 的导出文件，已用仓库里的两份数据核对过：

* ``.cdt`` 没有文件头，直接是 sample-major 交织的 ``float32``（小端），
  形状 ``(n_samples, n_channels)``，单位见 ``.dpo`` 的 ``DataUnit``（本数据为 µV）；
* 元信息在 ``.cdt.dpo``（UTF-8 BOM、CRLF）：``NumSamples``、``NumChannels``、
  ``SampleFreqHz``、``DataFormat = 6``、``DataUnit = uV``；
* ``LABELS`` 是 62 个 EEG 导联名，``LABELS_OTHERS`` 是 ``VEO``、``HEO``、
  ``Trigger``，后者占 ``.cdt`` 的最后 3 列；
* ``SENSORS`` 是 62 行电极坐标，单位 mm。该坐标是 x 向左为正、y 向前为负、
  z 向上为正；换到 MNE 的 head（RAS）坐标系为 ``(-x, -y, z) / 1000``
  （与 ``standard_1020`` 同名电极逐轴相关约 0.99）。
"""

from __future__ import annotations

import re
import warnings
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

import mne
import numpy as np

# CURRY 导出里这两导按 ``LABELS_OTHERS`` 记录，但物理含义是眼电
EOG_NAMES = ("VEO", "HEO")
STIM_NAMES = ("Trigger",)


@dataclass(frozen=True)
class CurryHeader:
    """``.cdt.dpo`` 里对分析有用的字段。

    Attributes
    ----------
    n_samples : int
        采样点数。
    n_channels : int
        ``.cdt`` 的列数（EEG + 其它）。
    sfreq : float
        采样率（Hz）。
    data_unit : str
        数据单位，本数据为 ``"uV"``。
    labels : tuple[str, ...]
        EEG 导联名，按 ``.cdt`` 的列顺序排列（前 ``n_eeg`` 列）。
    other_labels : tuple[str, ...]
        非 EEG 通道名（本数据为 VEO、HEO、Trigger）。
    positions_mm : numpy.ndarray
        ``(n_eeg, 3)`` 的电极坐标，单位 mm。
    """

    n_samples: int
    n_channels: int
    sfreq: float
    data_unit: str
    labels: tuple[str, ...]
    other_labels: tuple[str, ...]
    positions_mm: np.ndarray

    @property
    def n_eeg(self) -> int:
        """EEG 导联数。"""
        return len(self.labels)

    @property
    def ch_names(self) -> list[str]:
        """全部列名（EEG 在前，其它在后），与 ``.cdt`` 列顺序一致。"""
        return [*self.labels, *self.other_labels]


@dataclass(frozen=True)
class CurryRecording:
    """一段 CURRY 记录：头部 + 只读数据视图。"""

    stem: str
    header: CurryHeader
    data: np.ndarray  # (n_samples, n_channels) float32


def _search_value(text: str, key: str) -> str:
    """从 ``.dpo`` 文本里取 ``key = value`` 的 value。"""
    match = re.search(rf"^\s*{re.escape(key)}\s*=\s*(.*?)\s*$", text, re.M)
    if match is None:
        raise ValueError(f".dpo 中找不到字段 {key!r}")
    return match.group(1)


def _parse_list(text: str, section: str) -> list[str]:
    """解析 ``SECTION START_LIST ... SECTION END_LIST`` 之间的文本行。"""
    pattern = (
        rf"^{re.escape(section)}\s+START_LIST[^\n]*\n"
        rf"(.*?)"
        rf"\n\s*{re.escape(section)}\s+END_LIST"
    )
    match = re.search(pattern, text, re.M | re.S)
    if match is None:
        raise ValueError(f".dpo 中找不到 {section} 列表")
    return [line.strip() for line in match.group(1).splitlines() if line.strip()]


def parse_dpo(text: str) -> CurryHeader:
    """把 ``.cdt.dpo`` 文本解析成 :class:`CurryHeader`。"""
    labels = tuple(_parse_list(text, "LABELS"))
    other_labels = tuple(_parse_list(text, "LABELS_OTHERS"))
    sensor_rows = _parse_list(text, "SENSORS")
    positions = np.array(
        [[float(value) for value in row.split()] for row in sensor_rows], dtype=float
    )
    header = CurryHeader(
        n_samples=int(_search_value(text, "NumSamples")),
        n_channels=int(_search_value(text, "NumChannels")),
        sfreq=float(_search_value(text, "SampleFreqHz")),
        data_unit=_search_value(text, "DataUnit"),
        labels=labels,
        other_labels=other_labels,
        positions_mm=positions,
    )
    if header.n_channels != len(labels) + len(other_labels):
        raise ValueError(
            "NumChannels 与 LABELS + LABELS_OTHERS 数量不一致："
            f"{header.n_channels} != {len(labels)} + {len(other_labels)}"
        )
    if positions.shape != (len(labels), 3):
        raise ValueError(
            f"SENSORS 形状 {positions.shape} 与 EEG 标签数 {len(labels)} 不一致"
        )
    return header


def _recording_from_bytes(
    stem: str, header: CurryHeader, payload: bytes
) -> CurryRecording:
    """按头部把字节流解释成 ``(n_samples, n_channels)`` 的 float32 矩阵。"""
    expected = header.n_samples * header.n_channels * 4
    if len(payload) != expected:
        raise ValueError(
            f"{stem}.cdt 大小 {len(payload)} 与头部推断的 {expected} 不一致"
        )
    data = np.frombuffer(payload, dtype="<f4").reshape(
        header.n_samples, header.n_channels
    )
    return CurryRecording(stem=stem, header=header, data=data)


def _header_from_other_dpo(
    zf: zipfile.ZipFile, names: list[str], payload_len: int
) -> CurryHeader:
    """静息态 ``.cdt.dpo`` 缺失时，借用同 zip 里其它 ``.cdt.dpo`` 的导联信息。

    只校验 ``payload_len`` 能被 ``n_channels * 4`` 整除，并把 ``NumSamples``
    按文件大小重算（本仓库 sub15 的静息态就缺 ``.dpo``）。
    """
    for name in names:
        if not name.endswith(".cdt.dpo"):
            continue
        header = parse_dpo(zf.read(name).decode("utf-8-sig"))
        if payload_len % (header.n_channels * 4):
            continue
        n_samples = payload_len // (header.n_channels * 4)
        warnings.warn(
            f"缺少 .cdt.dpo，借用 {name} 的通道/坐标信息，"
            f"NumSamples 按文件大小推断为 {n_samples}",
            stacklevel=2,
        )
        return replace(header, n_samples=n_samples)
    raise FileNotFoundError("zip 中没有可借用的 .cdt.dpo")


def read_curry(source: str | Path, stem: str) -> CurryRecording:
    """读取一组 ``{stem}.cdt`` + ``{stem}.cdt.dpo``。

    若 zip 里缺少 ``{stem}.cdt.dpo``，会用同一 zip 里其它 ``.cdt.dpo`` 的
    导联/坐标信息，并把 ``NumSamples`` 按文件大小重算（见
    :func:`_header_from_other_dpo`）。

    Parameters
    ----------
    source : str | Path
        zip 文件路径，或已解压后包含 ``{stem}.cdt`` 的目录。
    stem : str
        成员前缀，不含 ``.cdt``，例如 ``"sub1/Healthy_sub1_EEG_resting"``。
    """
    source = Path(source)
    if source.is_dir():
        dpo_text = (source / f"{stem}.cdt.dpo").read_text(encoding="utf-8-sig")
        payload = (source / f"{stem}.cdt").read_bytes()
        header = parse_dpo(dpo_text)
    else:
        with zipfile.ZipFile(source) as zf:
            names = zf.namelist()
            payload = zf.read(f"{stem}.cdt")
            dpo_name = f"{stem}.cdt.dpo"
            if dpo_name in names:
                header = parse_dpo(zf.read(dpo_name).decode("utf-8-sig"))
            else:
                header = _header_from_other_dpo(zf, names, len(payload))
    return _recording_from_bytes(stem, header, payload)


def to_mne_raw(recording: CurryRecording, *, verbose: bool = False) -> mne.io.RawArray:
    """把 :class:`CurryRecording` 转成带电极坐标的 MNE ``RawArray``。

    EEG 通道单位为 V（MNE 约定），``VEO``/``HEO`` 设为 ``eog``，``Trigger``
    设为 ``stim``。电极坐标按 ``(-x, -y, z) / 1000`` 换到 head 坐标系并设置
    montage。
    """
    header = recording.header
    if header.data_unit != "uV":
        raise ValueError(f"仅支持 DataUnit='uV'，收到 {header.data_unit!r}")

    ch_types = ["eeg"] * header.n_eeg
    ch_types += [
        "eog" if name in EOG_NAMES else "stim" for name in header.other_labels
    ]
    info = mne.create_info(
        list(header.ch_names), sfreq=header.sfreq, ch_types=ch_types, verbose=verbose
    )
    info["line_freq"] = 50.0
    # µV -> V，并转成 MNE 的 (n_channels, n_samples)
    data = np.asarray(recording.data, dtype=np.float64).T * 1e-6
    raw = mne.io.RawArray(data, info, verbose=verbose)

    ch_pos = {
        name: np.array([-x, -y, z]) * 1e-3
        for name, (x, y, z) in zip(header.labels, header.positions_mm)
    }
    montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head")
    raw.set_montage(montage, on_missing="raise", verbose=verbose)
    return raw
