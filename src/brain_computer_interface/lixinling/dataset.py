"""lixinling 数据集：按 ``data/ad`` 与 ``data/hc`` 子目录发现被试静息态记录。

两组数据以两种形式存放：

* ``data/hc``：每名被试一个 zip（``sub1.zip`` … ``sub16.zip``），zip 内的
  静息态成员名形如 ``sub1/Healthy_sub1_EEG_resting``；
* ``data/ad``：每名被试一个已解压目录（``1-fanjigang`` … ``9-licuihua``），
  目录内的静息态文件形如 ``fanjigang_resting_pre.cdt``、``wumeiling_rest.cdt``。

每个被试目录/zip 里还有一份 oddball 记录，本模块只定位静息态那份；
oddball 不在当前分析范围内。
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parent / "data"
GROUP_BY_SUBDIR = {"ad": "AD", "hc": "HC"}
LABEL_BY_GROUP = {"HC": 0, "AD": 1}


@dataclass(frozen=True)
class RestingSubject:
    """一名被试的静息态记录位置。

    Attributes
    ----------
    subject_id : str
        被试目录名或 zip 文件名（不含 ``.zip``），例如 ``"sub1"``、
        ``"9-licuihua"``。
    group : str
        ``"AD"`` 或 ``"HC"``。
    source_path : Path
        zip 文件路径（HC）或包含 ``.cdt`` 的目录路径（AD）。
    resting_stem : str
        zip 内或目录内静息态 ``.cdt`` 的前缀（不含 ``.cdt``）。
    """

    subject_id: str
    group: str
    source_path: Path
    resting_stem: str

    @property
    def label(self) -> int:
        """二分类标签：AD = 1，HC = 0。"""
        return LABEL_BY_GROUP[self.group]

    @property
    def display_name(self) -> str:
        """用于日志与输出文件名的名字。"""
        return f"{self.group}-{self.subject_id}"


def _find_resting_stem(names: list[str]) -> str:
    """在文件/成员名列表里找静息态 ``.cdt``，返回其前缀（不含 ``.cdt``）。

    匹配规则：文件名（小写）以 ``.cdt`` 结尾且包含 ``rest``，覆盖
    ``*_resting``、``*_rest``、``*_rest_pre`` 三种命名。
    """
    for name in names:
        lower = name.lower()
        if lower.endswith(".cdt") and "rest" in lower:
            return name[: -len(".cdt")]
    raise FileNotFoundError("记录里找不到包含 'rest' 的 .cdt 成员")


def _zip_subject(zip_path: Path, group: str) -> RestingSubject:
    """从 zip 文件构造 :class:`RestingSubject`。"""
    with zipfile.ZipFile(zip_path) as zf:
        stem = _find_resting_stem(zf.namelist())
    return RestingSubject(
        subject_id=zip_path.stem,
        group=group,
        source_path=zip_path,
        resting_stem=stem,
    )


def _dir_subject(subject_dir: Path, group: str) -> RestingSubject:
    """从解压目录构造 :class:`RestingSubject`。"""
    stem = _find_resting_stem(sorted(path.name for path in subject_dir.glob("*.cdt")))
    return RestingSubject(
        subject_id=subject_dir.name,
        group=group,
        source_path=subject_dir,
        resting_stem=stem,
    )


def list_subjects(data_root: str | Path = DATA_ROOT) -> list[RestingSubject]:
    """返回 ``ad``、``hc`` 两个子目录中所有被试的静息态记录。

    子目录里既支持 ``*.zip`` 文件（HC），也支持已解压的被试目录（AD）。
    """
    root = Path(data_root)
    subjects: list[RestingSubject] = []
    for subdir, group in GROUP_BY_SUBDIR.items():
        group_dir = root / subdir
        if not group_dir.is_dir():
            continue
        for zip_path in sorted(group_dir.glob("*.zip")):
            subjects.append(_zip_subject(zip_path, group))
        for subject_dir in sorted(p for p in group_dir.iterdir() if p.is_dir()):
            subjects.append(_dir_subject(subject_dir, group))
    return subjects


def select_subjects(
    subjects: list[RestingSubject], only: str | None = None
) -> list[RestingSubject]:
    """按 ``--only`` 过滤被试：逗号分隔的 ``display_name`` 或 ``subject_id``。"""
    if not only:
        return list(subjects)
    wanted = {token.strip() for token in only.split(",") if token.strip()}
    picked = [
        s for s in subjects if s.display_name in wanted or s.subject_id in wanted
    ]
    found = {s.display_name for s in picked} | {s.subject_id for s in picked}
    missing = wanted - found
    if missing:
        raise ValueError(f"找不到被试：{sorted(missing)}")
    return picked
