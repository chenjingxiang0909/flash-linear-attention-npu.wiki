| 测试文件 | 用例数 | 主要覆盖 |
|---|---:|---|
| [tests/ops/test_gdn.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d9208dc7fa3670f180f11f155ca8c322fff/tests/ops/test_gdn.py) | 131 | GDN Chunk 和 Recurrent。定长、变长训练与 prefill，输出、末状态和梯度，GQA/GVA、chunk size 16/32/64、QK L2Norm、gate、beta sigmoid、decode 和状态更新。 |
| [tests/ops/test_gdn_kernels.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d9208dc7fa3670f180f11f155ca8c322fff/tests/ops/test_gdn_kernels.py) | 60 | GDN 子算子。Gate 前后向和 cumsum、KKT/三角求解、WY 重算和反向、FwdH、FwdO、DvLocal、Dqkwg、Dhu，以及完整反向与 PyTorch autograd 对比。 |
| [tests/ops/test_kda.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d9208dc7fa3670f180f11f155ca8c322fff/tests/ops/test_kda.py) | 277 | KDA Chunk、Recurrent 和 Gate。定长、变长训练与 prefill，safe_gate、lower_bound、重算、中间状态、L2Norm、输出 buffer、空序列、索引 cache、speculative decoding 和后端分发。 |
| [tests/ops/test_kda_graph.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d9208dc7fa3670f180f11f155ca8c322fff/tests/ops/test_kda_graph.py) | 30 | KDA Graph。Capture/replay 与 eager 对比、变长多次 replay、部分 token、序列容量、中间状态和不支持参数的拒绝行为。 |

