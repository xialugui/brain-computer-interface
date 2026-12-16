"""lixinling 数据集：按 ``data/ad`` 与 ``data/hc`` 子目录发现被试 zip。

当前只有两名被试：``data/hc/sub1.zip``（健康对照）与
``data/ad/9-licuihua.zip``（AD）。每个 zip 里都有静息态与 oddball 两份记录，
本模块只定位 ``resting`` 那份；oddball 不在当前分析范围内。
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
        zip 文件名（不含 ``.zip``），例如 ``"sub1"``、``"9-licuihua"``。
    group : str
        ``"AD"`` 或 ``"HC"``。
    zip_path : Path
        zip 路径。
    resting_stem : str
        zip 内静息态 ``.cdt`` 的成员前缀（不含 ``.cdt``）。
    """

    subject_id: str
    group: str
    zip_path: Path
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
    """在 zip 成员里找包含 ``resting`` 的 ``.cdt``，返回其成员前缀。"""
    for name in names:
        lower = name.lower()
        if lower.endswith(".cdt") and "resting" in lower:
            return name[: -len(".cdt")]
    raise FileNotFoundError("zip 里找不到包含 'resting' 的 .cdt 成员")


def list_subjects(data_root: str | Path = DATA_ROOT) -> list[RestingSubject]:
    """返回 ``ad``、``hc`` 两个子目录中所有被试的静息态记录。"""
    root = Path(data_root)
    subjects: list[RestingSubject] = []
    for subdir, group in GROUP_BY_SUBDIR.items():
        for zip_path in sorted((root / subdir).glob("*.zip")):
            with zipfile.ZipFile(zip_path) as zf:
                stem = _find_resting_stem(zf.namelist())
            subjects.append(
                RestingSubject(
                    subject_id=zip_path.stem,
                    group=group,
                    zip_path=zip_path,
                    resting_stem=stem,
                )
            )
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
