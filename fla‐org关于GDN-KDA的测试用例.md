### 主要测试文件
| 测试文件 | 用例数 | 主要覆盖 |
|---|---:|---|
| [tests/ops/test_gdn.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d9208dc7fa3670f180f11f155ca8c322fff/tests/ops/test_gdn.py) | 131 | GDN Chunk 和 Recurrent。定长、变长训练与 prefill，输出、末状态和梯度，GQA/GVA、chunk size 16/32/64、QK L2Norm、gate、beta sigmoid、decode 和状态更新。 |
| [tests/ops/test_gdn_kernels.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d9208dc7fa3670f180f11f155ca8c322fff/tests/ops/test_gdn_kernels.py) | 60 | GDN 子算子。Gate 前后向和 cumsum、KKT/三角求解、WY 重算和反向、FwdH、FwdO、DvLocal、Dqkwg、Dhu，以及完整反向与 PyTorch autograd 对比。 |
| [tests/ops/test_kda.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d9208dc7fa3670f180f11f155ca8c322fff/tests/ops/test_kda.py) | 277 | KDA Chunk、Recurrent 和 Gate。定长、变长训练与 prefill，safe_gate、lower_bound、重算、中间状态、L2Norm、输出 buffer、空序列、索引 cache、speculative decoding 和后端分发。 |
| [tests/ops/test_kda_graph.py](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d9208dc7fa3670f180f11f155ca8c322fff/tests/ops/test_kda_graph.py) | 30 | KDA Graph。Capture/replay 与 eager 对比、变长多次 replay、部分 token、序列容量、中间状态和不支持参数的拒绝行为。 |

### test_gdn_kernels
test_gdn_kernels.py 的 60 个用例涉及 12 个 fla-org 被测入口。对照 PR #4 固定的 fla-npu A5 wheel，8 个有对应算子入口，1 个可通过现有算子组合实现，3 个缺少一一对应的独立 Gate 入口。这里按公开 Python 接口和源码核对。 [fla-org 测试文件](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d92/tests/ops/test_gdn_kernels.py) · [fla-npu 导出列表](https://github.com/flashserve/flash-linear-attention-npu/blob/ccaed06323db64bb635ab90c8c95db473587592e/torch_custom/fla_npu/fla_npu/ops/ascendc/__init__.py#L30)

fla-org 被测入口 | fla-npu 对应入口 | 差距
-- | -- | --
gdn_gate_fwd | 无独立入口 | 上游直接输入 raw gate、`A_log` 和可选 dt_bias，返回逐 token 激活值。fla-npu Prepare 在内部做激活，公开输出是累计后的 gate。
gdn_gate_chunk_cumsum | chunk_gated_delta_rule_fwd_prepare 有融合能力 | 缺少只接收 raw gate 参数、直接返回累计值的入口。已有 chunk_local_cumsum 可做累加，但输入需要先完成激活。
gdn_gate_bwd | 无独立入口 | 上游对照 raw gate 的 dg、`dA_log` 和 ddt_bias。fla-npu 融合 Chunk Bwd 对前向已处理的 gate 求梯度，`dA_log/ddt_bias` 仍是预留槽位。
chunk_gated_delta_rule_fwd_intra | chunk_gated_delta_rule_fwd_prepare，或组合 chunk_scaled_dot_kkt、`solve_tri`、`recompute_w_u_fwd` | 缺少与上游 (w, u, A) 调用契约一致的独立入口。这个文件里的 test_chunk_kkt_solve 只比较 A，可单独对照 KKT 和三角求解。
recompute_w_u_fwd、`prepare_wy_repr_bwd` | 同名入口 | 已有算子。现有入口要求 K=128、`V=128/256`，且 g 必传，覆盖不了上游的小维度和 g=None 用例。
chunk_gated_delta_rule_fwd_h、`chunk_fwd_o` | 同名入口 | 已有算子。FwdH 的发布规格没有覆盖上游 K=V=32 的多序列用例。FwdO 要求 K=128、`V=128/256` 且传入 g。
chunk_bwd_dv_local、`chunk_bwd_dqkwg`、`chunk_gated_delta_rule_bwd_dhu` | 同名入口 | 已有算子。主要缺口是小 K/V 和无 gate 组合。Dqkwg 还要求 w=None。Dhu 还缺上游的 K=256 和 FP32 h0/dht 组合。
chunk_gated_delta_rule | chunk_gated_delta_rule_fwd + chunk_gated_delta_rule_bwd | 已有融合前后向。当前 A5 Bwd 要求 BF16、`K=V=128`、chunk 64，上游完整反向用例还测 K=V=32/64 和 FP32 状态梯度。

### test_kda_graph
`test_kda_graph.py` 的 **30 个用例只测一个 fla-org 算子入口**：`fla.ops.kda.chunk_kda`。它用 `use_graph=True` 捕获和重放，再用 `use_graph=False` 的同一接口做 eager 对照。反向通过 `.backward()` 触发。 [fla-org 测试文件](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d92/tests/ops/test_kda_graph.py)

| fla-org 测试接口或能力 | fla-npu A5 wheel 对应情况 |
|---|---|
| `chunk_kda(..., use_graph=False)` | 已有 `fla_npu.ops.ascendc.chunk_kda_fwd` 和 `chunk_kda_bwd`，PR #4 用它们接入受支持的 eager 前后向。 |
| `chunk_kda(..., use_graph=True, max_num_seqs=N)` | **缺少对应的 Chunk Graph 路径。** 上游允许固定图容量后，在设备上更新 `cu_seqlens` 并多次 replay。wheel 的 Chunk 接口使用 host 侧 offsets 和 chunk 索引，PR #4 的适配器会拒绝 Graph 参数。 |
| Graph 下的部分 token、空序列和 padding | 上游允许 `cu_seqlens[-1]` 小于图的 token 容量，并检查 padding 区域的输出和逐 token 梯度为零。wheel 的 eager Bwd 要求末 offset 等于本次输入的 token 数，缺少这项固定容量契约。 |
| `return_intermediate_states=True` 的 Graph 推理 | wheel 的 `chunk_kda_fwd` 已能导出中间状态 `h`。缺的是 Graph replay 时按固定容量返回 `h`，并随本次序列划分更新有效结果的路径。 |

[wheel 前向接口](https://github.com/flashserve/flash-linear-attention-npu/blob/ccaed06323db64bb635ab90c8c95db473587592e/torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py#L1251) · [反向元数据校验](https://github.com/flashserve/flash-linear-attention-npu/blob/ccaed06323db64bb635ab90c8c95db473587592e/torch_custom/fla_npu/fla_npu/ops/ascendc/_kda_policy.py#L52) · [PR #4 分发检查](https://github.com/chenjingxiang0909/flash-linear-attention/blob/52f85ab43f4af52f9c1f68dfb0a493e29064e1d/fla/ops/kda/backends/ascendc.py#L62)

这 30 个用例中，**15 个走 CUDA/HIP 的 `torch.cuda.CUDAGraph`，15 个走 Ascend 的 `torch.npu.make_graphed_callables`**。对 fla-npu 来说，核心要补的是 **让现有 KDA Chunk 前后向支持 Ascend 计算图，以及 replay 时变化的设备端序列元数据**。要覆盖完整的上游矩阵，还涉及 **`K=64,V=32`、chunk 32、FP16 和带状态反向**等算子规格。 [Ascend Graph 参数矩阵](https://github.com/fla-org/flash-linear-attention/blob/0c5e7d92/tests/ops/test_kda_graph.py#L453)

### 补充说明
下面是刚才补充的 10 个 fla-org 测试文件。按 0c5e7d92 的 pytest 参数和 fixture 展开，共 495 个用例。

类别 | 测试文件 | 用例数 | 主要覆盖
-- | -- | -- | --
GDN 算子 | tests/ops/test_gdn.py | 131 | Chunk 和 Recurrent 公开接口，覆盖定长、变长、前后向、prefill、decode、状态和 gate。
KDA 算子 | tests/ops/test_kda.py | 277 | Chunk、Recurrent 和 Gate，覆盖 safe gate、重算、变长、索引 cache、投机解码和后端分发。
GDN 多卡 CP | tests/cp/test_gdn.py | 10 | 2/4/8 卡 Chunk 前后向，覆盖跨序列切分、边界对齐、GVA 和 V-first。
KDA 多卡 CP | tests/cp/test_kda.py | 18 | 2/4/8 卡 Chunk 前后向，覆盖连续与 zigzag 分片、gate 模式、重算开关和 V-first。
单卡 CP | tests/cp/test_intracard.py | 8 | GDN 分组头、KDA cache，以及单卡分片后端的开关、分发和 Graph 参数拒绝。
KDA CP Graph | tests/cp/test_graph.py | 2 | NVIDIA 上的 KDA CP Graph，覆盖双卡和单 rank 的 capture/replay 与 eager 对照。
Graph benchmark | tests/benchmarks/test_graph_benchmark.py | 15 | KDA Graph benchmark 的 shape、序列配置、参数路由、计时流程和结果表。
GDN Layer | tests/layers/test_gated_deltanet.py | 5 | eval 开梯度时选择 Chunk，以及融合 QKV 卷积与分开执行的前后向一致性。
GDN 模型 | tests/models/test_modeling_gated_deltanet.py | 14 | 定长和变长模型验证、生成、prefill、初始化，以及带 labels 的 logits_to_keep。
KDA 模型 | tests/models/test_modeling_kda.py | 15 | 定长和变长模型验证、生成，以及不同布局和 safe gate 配置下的初始化。
