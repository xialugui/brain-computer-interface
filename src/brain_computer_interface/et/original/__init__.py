"""按 EEGConformer 官方脚本口径复现 BCI Competition IV-2a 的被试内结果。

模块划分：

* :mod:`bci2a`：官方预处理（4–40 Hz 逐试次滤波、2–6 s 窗、训练集全局标准化）；
* :mod:`reproduce`：官方训练配方（Adam 2e-4、batch 72、2000 epoch、S&R 增广、
  session T 训练 / session E 测试、每 epoch 在 E 上选最优）；
* :mod:`report`：从逐被试记录生成表格、学习曲线与 ``REPORT.md``。

参考脚本是 :mod:`brain_computer_interface.et.original.eegconformer4bci2a`（保持原样，
只作对照阅读，不被 import：它硬编码了 Windows 路径、CUDA 与 GPL 代码）。

与 :mod:`brain_computer_interface.et.benchmark` 的区别：后者是被试内 5 折、
带内部早停的“诚实”协议；本包复刻的是官方 hold-out 协议，因此两者数字不可直接比较。
"""
