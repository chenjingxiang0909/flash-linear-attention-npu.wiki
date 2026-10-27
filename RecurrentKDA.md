## 精度复现

```bash
NPU_DEVICE_ID=0 bash atk/scripts/run_accuracy.sh all
```

可分别传入 `base`、`supplement`、`boundary`、`longseq`，对应 8、200、72、200 个用例。
base 保持原有稳定接口调用；补充、边界和长序列保持 ctypes/aclnn 路由。
200 个补充用例使用 `atk/FLA_ATK/recurrent_kda/atk_recurrent_kda.json`；
200 个长序列使用 `atk/tests/atk/recurrent_kda/atk_recurrent_kda_longseq.json`。


## 确定性与 Sanitizer 复现

普通版本下运行：

```bash
NPU_DEVICE_ID=0 bash atk/scripts/run_determinism.sh
```

四类 Sanitizer 需先安装/使能独立的 sanitizer 调试包；OPC 命令必须包含
`--op_debug_level=1 --op_debug_config=dump_cce,sanitizer`，Ascend C 命令需含 `--cce-enable-sanitizer`。
按本地安装情况设置 `RKDA_SANITIZER_OBJECT` 为实际启用的目标 `.o`，再运行：

```bash
NPU_DEVICE_ID=0 bash atk/scripts/run_sanitizer.sh
```


## 性能复现

先使能普通包，每版每轮独立指定 `PROFILE_LABEL` 和真实 `OUTPUT_ROOT`：

```bash
NPU_DEVICE_ID=0 PROFILE_LABEL=current_r1 bash atk/scripts/run_profile.sh normal
NPU_DEVICE_ID=0 PROFILE_LABEL=current_pipe bash atk/scripts/run_profile.sh pipe
```

normal 每个 case 预热 20 次、正式 20 次，8 个 case 共 320 次；两轮合并每版每 case 40 次。
pipe 每个 case 预热 20 次、正式 3 次，共 184 次。顺序和输入与原采样脚本保持一致。

## 交付件目录说明

压缩包解压后保留以下根目录结构。报告、结果和清单使用相对链接，不依赖开发目录。

```text
RecurrentKDA/
├── atk/
│   ├── base/                    # T=1/4 JSON
│   ├── FLA_ATK/                 # 200 补充、mss 单例、common 与统一启动脚本
│   ├── tests/atk/               # 仓内 ATK 工程、200 长序列
│   └── scripts/                 # 精度/确定性/Sanitizer/profiling 复现与结果校验
├── results/
│   ├── accuracy/                # 精度测试结果XLSX
│   ├── determinism/             # 确定性测试结果XLSX
│   ├── sanitizer/               # 内存检测结果XLSX
│   └── performance/             # 性能结果XLSX
```

| 文件 / 目录                                     | 用途与范围                                                   |
| ----------------------------------------------- | ------------------------------------------------------------ |
| `atk/base/base_T1.json`、`base_T4.json`         | 各 4 条，用 RKDA_TEST_T=1/4 与同目录 executor 运行；合计 8 base |
| `atk/base/reference/recurrent_kda_reference.py` | base 实测使用的 CPU 标杆，随包提供                           |
| `atk/FLA_ATK/recurrent_kda/`                    | 补充 200 条及本轮 mss 单例的原始 yaml、JSON、generator、executor |
| `atk/tests/atk/recurrent_kda/`                  | 长序列 executor、200 条长序列 JSON、边界脚本和配套仓内工程   |
| `atk/scripts/run_accuracy.sh`                   | all/base/supplement/boundary/longseq 五种入口，分别复现指定范围 |
| `atk/scripts/run_determinism.sh`                | 普通包，mss case 0，50 轮                                    |
| `atk/scripts/run_sanitizer.sh`                  | 调试包，mss case 0，四类工具，并检查实际启用和原始 ERROR     |
| `atk/scripts/run_profile.sh`、`profile_base.py` | 相同 8 base 的普通耗时 / Vector 采集，需预先使能对应普通版本 |