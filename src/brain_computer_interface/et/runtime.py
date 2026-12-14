"""运行时配置：设备解析、随机种子、显存上限、线程与确定性。

所有入口脚本（``benchmark``、``energy_check``、``compare_tokenizers``）都应先调用
``configure_runtime``，而不是各自写 ``torch.device("cpu")`` 或静默回退。半途才发现
“其实一直在用 CPU”是这类实验最常见的浪费。

设计约定：

* ``device="auto"``：有 CUDA 就用 CUDA，否则用 CPU；
* ``device="cuda"``：显式要求 GPU，**不可用时直接报错**，绝不静默回退；
* 共享卡上用 ``gpu_mem_fraction`` 限制单进程显存（本机 A800 长期被其它任务占用
  约 47 GB，不设上限容易互相拖垮）；
* CUDA 下默认关闭 ``cudnn.benchmark``（小模型 + 变长 batch 时更快也更可复现）。
"""

import os
from typing import Optional

import torch


def describe(device: torch.device) -> str:
    """返回适合打进日志的设备描述。"""
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        return (
            f"cuda:{index} {props.name} "
            f"(capability {props.major}.{props.minor}, "
            f"{props.total_memory / 1024**3:.1f} GiB, torch {torch.__version__}, "
            f"cuda {torch.version.cuda})"
        )
    return f"cpu (torch {torch.__version__}, {os.cpu_count()} cores)"


def resolve_device(requested: str = "auto") -> torch.device:
    """把命令行里的 ``auto`` / ``cpu`` / ``cuda`` / ``cuda:0`` 解析成 ``torch.device``。"""
    if requested in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "请求了 CUDA 但 torch.cuda.is_available() 为 False："
            f"torch={torch.__version__} 编译时使用的 runtime 为 "
            f"{torch.version.cuda}，请确认与驱动匹配（本机驱动支持 CUDA 12.4），"
            "详见 `python -m brain_computer_interface.et.gpu_check`。"
        )
    return device


def configure_runtime(
    device: str = "auto",
    seed: int = 0,
    threads: Optional[int] = None,
    gpu_mem_fraction: Optional[float] = 0.15,
    deterministic: bool = False,
) -> torch.device:
    """设置种子、设备、线程与显存上限，返回实际使用的 ``torch.device``。

    Parameters
    ----------
    device : str
        ``auto`` / ``cpu`` / ``cuda`` / ``cuda:N``。
    seed : int
        同时设置 ``torch``、``torch.cuda`` 与 ``numpy`` 的随机种子。
    threads : int | None
        CPU 线程数；``None`` 表示使用全部核心。CUDA 下该参数被忽略。
    gpu_mem_fraction : float | None
        单进程显存占设备总显存的比例上限；``None`` 表示不限制。
    deterministic : bool
        是否尽量使用确定性算法（更慢，但对齐实验更可靠）。

    Returns
    -------
    torch.device
        实际使用的设备。
    """
    if threads is not None:
        # 这两个变量只对之后的 BLAS 初始化生效，所以尽量在 import numpy 前设置
        os.environ.setdefault("OMP_NUM_THREADS", str(threads))
        os.environ.setdefault("MKL_NUM_THREADS", str(threads))

    resolved = resolve_device(device)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:  # numpy 是软依赖，未安装时不阻塞
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass

    if resolved.type == "cuda":
        if gpu_mem_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(float(gpu_mem_fraction))
        torch.backends.cudnn.benchmark = False
        # A800 支持 TF32，开掉矩阵乘的 TF32 对小幅提速有帮助；精度由 gpu_check 把关
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.set_num_threads(threads if threads else max(os.cpu_count() or 1, 1))

    return resolved
