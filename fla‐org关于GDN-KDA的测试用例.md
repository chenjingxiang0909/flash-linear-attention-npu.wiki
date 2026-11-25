### fla-org GDN / KDA 测试清单

| 分类 | 测试文件 | 用例数 | 测试对象 |
|---|---|---:|---|
| GDN 专属 | [tests/ops/test_gdn.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d92/tests/ops/test_gdn.py) | 131 | GDN Chunk 和 Recurrent 公开接口 |
| GDN 专属 | [tests/ops/test_gdn_kernels.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d92/tests/ops/test_gdn_kernels.py) | 60 | GDN 子算子和完整 Chunk 反向 |
| GDN 专属 | [tests/cp/test_gdn.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d92/tests/cp/test_gdn.py) | 10 | GDN 多卡 Context Parallel |
| GDN 专属 | [tests/layers/test_gated_deltanet.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d92/tests/layers/test_gated_deltanet.py) | 5 | GDN Layer 路由和融合 QKV 卷积 |
| GDN 专属 | [tests/models/test_modeling_gated_deltanet.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d92/tests/models/test_modeling_gated_deltanet.py) | 14 | GatedDeltaNet 模型、生成和初始化 |
| KDA 专属 | [tests/ops/test_kda.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d92/tests/ops/test_kda.py) | 277 | KDA Chunk、Recurrent、Gate 和后端分发 |
| KDA 专属 | [tests/ops/test_kda_graph.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d92/tests/ops/test_kda_graph.py) | 30 | KDA Chunk Graph 前后向和 replay |
| KDA 专属 | [tests/cp/test_kda.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d92/tests/cp/test_kda.py) | 18 | KDA 多卡 Context Parallel |
| KDA 专属 | [tests/cp/test_graph.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d92/tests/cp/test_graph.py) | 2 | 两个用例都对照 KDA 的 CP Graph replay 和 eager |
| KDA 专属 | [tests/models/test_modeling_kda.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d92/tests/models/test_modeling_kda.py) | 15 | KDA 模型、生成和初始化 |
| 通用专项，涉及 GDN 和 KDA | [tests/cp/test_intracard.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d92/tests/cp/test_intracard.py) | 8 | 单卡 CP 后端。用 GDN 验证分组头，用 KDA 验证 cache 复用，另测共用的开关和分发行为。 |
| 通用专项，涉及 KDA | [tests/benchmarks/test_graph_benchmark.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d92/tests/benchmarks/test_graph_benchmark.py) | 15 | Graph benchmark 框架。用 `chunk_kda` 验证注册、配置、参数路由和报告，另有通用计时流程测试。 |