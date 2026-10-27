## 1. 结论

- A2（Ascend910B3）构建、安装和验证完成，

- 200条ATK CPU双标杆精度用例全部通过，七个输出共1400/1400通过。
- 30条确定性用例，每条50次比较，全部通过；额外34条逐字节一致性检查全部通过。
- 30条memcheck用例全部通过
- GPU与FP64 golden补充对齐已生成56项输出对比、112张CT图片。

## 2. 代码与构建

| 项目           | 结果                                                         |
| -------------- | ------------------------------------------------------------ |
| 算子           | ChunkKdaBwdFinalize                                          |
| ACLNN接口      | aclnnChunkKdaBwdFinalize / aclnnChunkKdaBwdFinalizeGetWorkspaceSize |
| PR             | https://github.com/flashserve/flash-linear-attention-npu/pull/962 |
| A2构建与安装   | 完成，完整包用于精度验证                                     |
| A3/A5验证      | 本批未重复执行                                               |
| QKV类型        | BF16                                                         |
| beta/dBeta类型 | 普通反向支持BF16/FP32，dBeta跟随beta；融合sigmoid使用FP32    |
| 测试环境       | Ascend910B3；CANN9.2.0；ATK26.9.24；PyTorch2.7.1；torch_npu2.7.1.post6 |

精度和性能使用基线 `b9e73b393f0352b59c251f7010f0861cb7ef7c52` 加代码规范整理补丁的版本。确定性和内存检测对应整理前版本。环境及kernel哈希见 `03内存/environment.json`、`03内存/summary.json`；性能版本哈希见 `msprof_op_summary/模型两case_20261026/kernel-manifest.json`。

## 3. ATK标杆

- 保留YAML、executor、generator、200条精度JSON、30条确定性/内存JSON及专项plugins。
- CPU同精度C采用FP32局部计算，指定中间交接保留BF16舍入；FP64 golden不做上述中间舍入，最终转换为接口输出dtype。
- 200条精度用例包含定长100条、变长100条；短序列及chunk边界60条、1K～4K40条、8K～16K60条、32K～128K及相邻边界40条。
- 覆盖空序列、尾块、长短混合、L2Norm反向、beta sigmoid反向、allowNegEigval、BF16/FP32 beta及BNSD/BSND/NTD/TND输出布局。实际tiling key为101、102。
- 使用ATK原生 `cv_fused_double_benchmark`：max_re_ratio=5、avg_re_ratio=1.5、root_mean_squared_ratio=1.5。

## 4. 精度测试

使用正式200条JSON，执行NPU输出、CPU同精度C、CPU FP64 golden的双标杆流程。

| 总用例 | 执行成功 | 执行失败 | 精度通过 | 通过率 |
| -----: | -------: | -------: | -------: | -----: |
|    200 |      200 |        0 |      200 |   100% |

七个输出：dq、dk、dv、dBeta、dG、dA_log、dDt_bias，合计1400项全部通过。

证据：`01精确/ATK原生Excel_代码整理后200条/`。六张卡分片运行，对应六份ATK原生Excel及配套JSON，合计200条。

## 5. 确定性测试

ATK accuracy_dc执行30条用例，每条1次参考、50次比较。

| 总用例 | 执行成功 | 执行失败 | 确定性通过率 |
| -----: | -------: | -------: | -----------: |
|     30 |       30 |        0 |         100% |

额外34条用例对七个输出逐字节比较50次，34/34通过，包含四种8K模型配置。

证据：`02确定性/full-dc.log`、`02确定性/full-dc/`下原生Excel、`02确定性/dc-call-audit.json`、`02确定性/bitwise-final.json`。

## 6. 内存测试

使用30条专项用例执行 `mssanitizer --tool=memcheck`，ATK内存检测字段全部通过。

| 总用例 | 执行成功 | 执行失败 | 内存检测通过率 |
| -----: | -------: | -------: | -------------: |
|     30 |       30 |        0 |           100% |

未报告内存访问错误；保留FFTS_BASE_ADDR、VECTOR_MASK_0、VECTOR_MASK_1寄存器未恢复警告。未执行racecheck、initcheck、synccheck和泄漏检测，未实测单次私有workspace超过4GiB。

证据：`03内存/mss-shard0～4/`下原生Excel、`03内存/mss-shard*-tool.log`、`03内存/warnings-summary.json`。

## 7. 性能测试

使用冻结的代码整理后版本，device1，20 AIC＋40 AIV。QKV BF16、beta FP32。每配置采集两轮，每轮预热20次、统计60次；以msprof Task Duration(us)为准，表中为两轮中位数的平均值，不包含输入生成及Python调用耗时。

- 定长：B=1、H=32、T=32768、K=V=128，QKV输出BSND。
- 变长：B=1、H=96、T=16384、K=V=128，16段平均1024，QKV输出TND。

| 融合配置           | 定长耗时(ms) | Vector占比 | 变长耗时(ms) | Vector占比 |
| ------------------ | -----------: | ---------: | -----------: | ---------: |
| 不融合             |       13.573 |     64.40% |       20.744 |     64.05% |
| 仅L2Norm反向       |       14.675 |     69.35% |       22.384 |     68.90% |
| 仅beta sigmoid反向 |       13.587 |     64.40% |       20.801 |     63.90% |
| 两者都融合         |       14.700 |     69.25% |       22.456 |     68.80% |

两轮中位数最大差异约0.47%；最大流水为Vector，最高69.35%。本轮为msprof直接采集，未执行ATK fluctuation check。

证据：`msprof_op_summary/模型两case_20261026/`下两轮原始CSV、运行日志、summary.json及table.json。

## 8. 目录说明

```text
01精确/                 200条精度日志、JSON及原生Excel
02确定性/               确定性日志、原生Excel及逐字节检查结果
03内存/                 memcheck日志、原生Excel及警告汇总
04GPU对齐/              GPU/FP64 CT图集及GPU复跑脚本
atk标杆/                YAML、executor、generator、JSON及专项plugins
msprof_op_summary/      性能汇总、两个模型case的原始CSV和运行脚本
转测报告.md             本报告
```

GPU图集为补充对齐材料，不替代正式200条CPU双标杆验收；图中默认CT single阈值统计仅作诊断。原始GPU PT单独保存，未打入本目录。

归档地址：`C:\转测文档\kda_bwd_finalize_v2`。

CPU-GPU图集：`04GPU对齐/direct-gpu-golden/index.html`；发送时需携带整个direct-gpu-golden文件夹。

