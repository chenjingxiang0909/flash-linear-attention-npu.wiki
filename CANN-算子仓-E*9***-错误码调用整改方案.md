## 1. 结论

当前Runtime支持内部错误码上报，上报错误码 `E*9999` / `E*8888` + 自由文本，属于无法归类的真实内部异常，资料文档中显示需要联系技术人员解决，导致开发者定位成本高，无法支撑进一步解决问题。

- 扫描nn、cv、math、ops-transformer开源算子仓合计 **34,512** 处 `E*9***` 调用。
- 内部错误码上报不校验是否注册于正式错误码列表，错误码管理不可控
- 当前内部错误码存在滥用问题，当前同时承载用户输入错误、Host/Tiling 错误和真正内部故障，需要整改清晰化。
- 整改方案可以统一概括为“`E*9***` 错误上报封装宏治理”：先整改直接或间接生成泛化内部码的封装宏；其中对 `nnopbase::OP_LOGE(errno, ...)` 这类以 errno 为入参的宏，再按完整 errno 和实际根因进一步映射、分类。

```text
E*9*** 错误上报封装宏治理
  ├─ 1. 滥用封装宏整改
  │    ├─ 直接传入/硬编码 E?9999
  │    ├─ OP_LOGE(opName/context, ...) 隐式补报 EZ9999
  │    ├─ Vector/Cube/GE/Parser/插件包装宏
  │    └─ Runtime 按模块生成内部兜底码
  │
  └─ 2. errno 入参进一步分类
       └─ nnopbase::OP_LOGE(errno, ...)
            ├─ 保留完整 errno
            ├─ 结合故障发生点判断根因
            ├─ 映射正式错误码或透传下层首错
            └─ 只有真正内部故障保留内部码
```

## 2. 当前调用情况

### 2.1 仓库汇总

| 仓库            | 内部错误码调用 | 涉及算子数 |
| --------------- | -------------: | ---------: |
| canndev         |          9,864 |        327 |
| ops-cv          |          2,371 |         85 |
| ops-math        |          5,433 |        355 |
| ops-nn          |         15,385 |        573 |
| ops-transformer |         11,323 |        222 |
| **合计**        |     **44,376** |       1562 |

### 2.2 调用代码分布

| 错误码 |    调用点 | 占校正后总量 | 当前判断                                                     |
| ------ | --------: | -----------: | ------------------------------------------------------------ |
| EZ9999 | 约 37,061 |       83.52% | 最大治理对象；混入大量参数、Tiling 和框架资源场景            |
| E89999 |     6,210 |       13.99% | Vector/算子 Host 泛化内部错误；多数需按具体场景拆分          |
| E79999 |       668 |        1.51% | 主要来自 ONNX/plugin 泛化错误，需要迁移到 parser/unsupported 正式语义 |
| E19999 |       122 |        0.27% | GE 泛化内部错误，需要区分图校验、InferShape 与框架不变量     |
| E69999 |        84 |        0.19% | Cube 泛化内部错误，需要区分 Tiling 与设备执行异常            |
| E59999 |        52 |        0.12% | Cube/plugin 内部错误，需由编译、Tiling 或 Kernel 责任层承接  |
| EZ9903 |    约 178 |        0.40% | Runtime 摘要；包含旧表直接识别的 54 处和 errno 解码得到的 124 处 |
| E29999 |         1 |       <0.01% | FE 泛化内部错误，应迁移到实际 FE 失败语义                    |

### 2.3 调用入口分类

| 调用入口类别        | 校正后调用数 |     占比 | 最终错误码      |
| ------------------- | -----------: | -------: | --------------- |
| `OP_LOGE`           |       18,625 |   41.97% | `EZ9999/EZ9903` |
| 空指针检查宏        |       18,524 |   41.74% | `EZ9999`        |
| Vector/Tiling包装宏 |        6,210 |   13.99% | `E89999`        |
| ONNX插件宏          |          668 |    1.51% | `E79999`        |
| GE/FE直接及包装入口 |          123 |    0.28% | `E19999/E29999` |
| InferAxis包装宏     |           90 |    0.20% | `EZ9999`        |
| Cube包装宏          |           84 |    0.19% | `E69999`        |
| Cube插件宏          |           52 |    0.12% | `E59999`        |
| **合计**            |   **44,376** | **100%** | —               |

## 3. 各触发场景整改方案

结合以下列表排查E* 9***错误码调用点：[E9999整改checklist.xlsx](/vision-file-storage/api/file/download/attachment-v2/WIKI2026091512895044/51003031/20260915T211211Z_ff8e3a22c1bb4877a76c9db379cff7fd.xlsx?attachment_id=51003031)

### 3.1 `OP_LOGE`入口

当前OP_LOGE为主要触发场景，当前排查18,625条`E*9***`候选。

#### 3.1.1 同名宏不同代码实现

```text
nnopbase::OP_LOGE(errno, ...)
  → 将errno转为字符串，再按首位映射错误码

op_common::OP_LOGE(opName/context, ...)
  → 宏内直接REPORT_INNER_ERR_MSG("EZ9999", ...)
```

OP_LOGE存在nnopbase与op\_common两个仓库不同实现，根据入参确定触发错误码与整改方案。

#### 3.1.2 opName/context型调用

约17,211条调用以opName、context或表达式作为第一参数。这类调用会通过`op_common::OP_LOGE`隐式生成`EZ9999`。

整改方案：根因发现点根据shape、dtype、format、attr、环境、资源、Tiling或不支持场景调用正式错误码宏。

#### 3.1.3 errno型调用

`nnopbase/opdev/op_log.h`   当前代码按 errno 首字符映射：

```cpp
const std::unordered_map<char, std::string> ERRNO_PREFIX_TO_ERROR_CODE = {
    {'1', "EZ1001"}, {'3', "EZ9903"}, {'5', "EZ9999"}};
```

op_errno.h`将 ACLNN 内部状态定义在`56xxxx `段。`op_log.h::ReportErrorMessage`当前只检查 errno 的第一个字符，因此`561000～561119`无论内部子类型是什么，经普通`OP_LOGE(errno, ...)`上报后都会变成`EZ9999`：

```text
ACLNN_ERR_INNER_*（561xxx）
        ↓ std::to_string(errno)
ReportErrorMessage(code[0] == '5')
        ↓
EZ9999 AclNN_Inner_Error
```

这造成两个问题：

1. 返回状态已经区分 InferShape、Tiling、找 Kernel、OPP、JSON、workspace 等场景，但用户看到的错误码仍完全相同。
2. 一些调用点错误地使用 `ACLNN_ERR_INNER_NULLPTR/ACLNN_ERR_INNER` 表达用户参数、资源不足或下层失败，进一步扩大 `EZ9999` 的语义范围。

整改时应把“接口返回状态”和“ErrorManager 上报码”分开处理。为了兼容 ABI，函数可以继续返回原有 `561xxx`；但发现根因的位置应先上报对应的正式错误码，外层只透传状态，不再通过普通 `OP_LOGE(ACLNN_ERR_INNER_*, ...)` 生成第二条 `EZ9999`。

| errno/类别                                 | 错误码 | 调用数 | 当前最终码 | 主要现状                                              | 整改方案                                                     |
| ------------------------------------------ | ------ | ------ | ---------- | ----------------------------------------------------- | ------------------------------------------------------------ |
| `ACLNN_ERR_PARAM_INVALID`                  | 161002 | 2,594  | `EZ1001`   | 参数名、actual和约束不完整                            | 检查报错信息是否具体体现参数错误点                           |
| `ACLNN_ERR_PARAM_NULLPTR`                  | 161001 | 60     | `EZ1001`   | 可能只写“null”                                        | 输出触发参数为空的API、参数名和修复动作                      |
| `ACL_ERROR_INVALID_PARAM`                  | 100000 | 28     | `EZ1001`   | ACL与ACLNN参数状态混用                                |                                                              |
| `ACL_ERROR_FAILURE`                        | 500001 | 5      | `EZ9999`   | InferShape、contiguous等明确原因未使用对应场景错误码  | 按实际场景替换为参数、InferShape、内存或下层错误，参考章节4  |
| `ACLNN_ERR_RUNTIME_ERROR`                  | 361001 | 124    | `EZ9903`   | 功能不支持、dtype错误、内存失败等用户错误滥用此错误码 | 仅用于真实Runtime调用失败，必须记录API、原始Runtime码；其他场景重新分类 |
| `ACLNN_ERR_INNER_NULLPTR`                  | 561103 | 1,155  | `EZ9999`   | launcher、L0输出、资源申请、内部对象和用户null混用    | 用户入参为null使用对应错误码，资源失败使用资源相关错误码     |
| `ACLNN_ERR_INNER`                          | 561000 | 79     | `EZ9999`   | 不支持、HCCL、内存分配失败、`memcpy_s`和框架缺陷混用  | 禁止新增；逐点按调用场景迁移                                 |
| `ACLNN_ERR_INNER_INFERSHAPE_ERROR`         | 561001 | 26     | `EZ9999`   | 输入错误和InferShape实现失败未分离                    | 输入问题使用参数相关错误码；合法输入执行失败使用`EZ1014`     |
| `ACLNN_ERR_INNER_CREATE_EXECUTOR`          | 561101 | 12     | `EZ9999`   | 创建执行器失败                                        | 内存不足转资源相关错误码；初始化失败使用专用Executor错误语义 |
| `ACLNN_ERR_INNER_TILING_ERROR`             | 561002 | 6      | `EZ9999`   | 其中存在shape mismatch等明显误用                      | 输入约束转参数相关错误码；Tiling执行失败使用`EZ1008`；包元数据问题转配置码 |
| `ACLNN_ERR_INNER_STATIC_WORKSPACE_INVALID` | 561118 | 6      | `EZ9999`   | 存在launcher失败等与名称不一致调用                    |                                                              |
| `ACLNN_ERR_INNER_FIND_KERNEL_ERROR`        | 561003 | 1      | `EZ9999`   | launcher失败被写为FindKernel                          |                                                              |

errno整改需要结合ACLNN返回值场景，区分用户可处理问题或算子内部实现问题，使用具体明确的正式注册错误码打印。

### 3.2 空指针检查宏入口

| 宏                                    | 调用数     | 主要仓库                                  |
| ------------------------------------- | ---------- | ----------------------------------------- |
| `OP_CHECK_NULL_WITH_CONTEXT`          | 13,027     | ops-cv、ops-math、ops-nn、ops-transformer |
| `OPS_CHECK_NULL_WITH_CONTEXT`         | 5,312      | canndev、ops-nn、ops-transformer          |
| `OPS_CHECK_NULL_WITH_CONTEXT_RET`     | 180        | canndev、ops-nn                           |
| `OPS_CHECK_NOT_NULL_WITH_CONTEXT`     | 3          | ops-nn                                    |
| `MOE_OPS_CHECK_NULL_WITH_CONTEXT_RET` | 2          | ops-transformer                           |
| **合计**                              | **18,524** | —                                         |

不能把所有空指针替换成同一个新错误码，应增加“对象来源”参数或改用不同宏：

| 空对象来源              | 典型对象                                | 推荐处理                                                     |
| ----------------------- | --------------------------------------- | ------------------------------------------------------------ |
| 用户API必选参数         | input/output、aclTensor、aclIntArray    | 使用正式注册参数空指针错误码；输出参数名和API                |
| InferShape/Tiling上下文 | context、shape、desc                    | 若因调用契约缺失，使用阶段性框架错误码；若由用户输入缺失引起，使用参数相关错误码 |
| 平台和编译信息          | platformInfo、compileInfo、JSON         | 环境/配置/包元数据相关错误码；输出配置来源和错误路径         |
| workspace/tiling buffer | workspace、tilingData、blockDim数据     | 区分未分配、容量不足和元数据非法等不同失败原因，输出required/actual bytes |
| L0/内部转换输出         | Contiguous、Cast、Reshape、launcher对象 | 保留下层首错；若无首错，按资源、Runtime或内部不变量分类      |
| 真正内部不变量          | 合法状态下不应为空的缓存/注册对象       | 算子逻辑内部错误，保存断言、生命周期和Fault Capsule          |

### 3.3 Vector/Tiling包装宏入口

| 宏                                    | 调用数    | 主要场景                          |
| ------------------------------------- | --------- | --------------------------------- |
| `VECTOR_INNER_ERR_REPORT_TILIING`     | 4,487     | Tiling、shape/dtype/attr检查      |
| `OPS_REPORT_VECTOR_INNER_ERR`         | 1,651     | Transformer/NN Tiling及上下文检查 |
| `MOE_VECTOR_INNER_ERR_REPORT_TILIING` | 37        | MOE输入、axis、shape、dtype检查   |
| `REGISTER_OP_TILING_V3_CUSTOM`        | 18        | Tiling注册包装                    |
| `REGISTER_OP_TILING_V3_WITH_VECTOR`   | 8         | Vector Tiling注册包装             |
| `TR_EXECUTE`                          | 8         | TupleReduce阶段执行包装           |
| `REGISTER_OP_TILING_V4_CUSTOM`        | 1         | Tiling注册包装                    |
| **合计**                              | **6,210** | —                                 |

按场景整改：

- shape、rank、dim、dtype、format、attr、axis和值域错误：迁移到对应正式参数码。
- 合法输入下Tiling函数执行失败：使用`EZ1008`并记录Tiling函数、key和返回值。
- 当前SoC或参数组合没有实现：使用`EZ3002/EZ3003`等不支持语义。
- compileInfo、JSON或Kernel元数据缺失：使用`EZ1002～EZ1005/EZ1013`范围内匹配场景的正式码。
- context或注册对象异常：区分注册阶段缺陷与运行时生命周期破坏；前者应在CI阻断。
- 注册包装宏不应在被调函数已经首报后再生成`E89999`；只透传原返回值。

### 3.4 ONNX插件入口

`ONNX_PLUGIN_LOGE`共668条，均在canndev的`repository-common`范围，覆盖192个文件。

整改分类：

1. ONNX节点、attribute、输入输出数量或类型不合法：使用模型/图参数正式码，输出node、opset、attribute和actual/expected。
2. 当前Parser未注册：使用现有Parser未注册语义，例如`EZ9010`。
3. 算子、opset、dtype或属性组合不支持：使用正式不支持码，给出支持范围。
4. `NodeProto`动态转换失败或插件对象类型异常：只有确认调用契约正确后才保留插件内部错误；同时保存源节点类型。
5. 多层Parser包装只允许最内层上报一次，外层不得重复生成`E79999`。

### 3.5 GE/FE入口

| 入口                     | 调用数 | 错误码                      |
| ------------------------ | ------ | --------------------------- |
| `REPORT_INNER_ERR_MSG`   | 85     | `E19999` 84条、`E29999` 1条 |
| `GE_OP_LOGE_WITH_REPORT` | 38     | `E19999`                    |

已抽样调用中包含输入数量、shape、rank、dtype、format和ref输出一致性检查。这些是可描述的图语义或参数问题，不应归入GE/FE内部错误。

整改方案：

- 图节点和输入输出关系错误：使用正式Graph/Argument错误码。
- InferShape失败：区分输入不合法和InferShape实现失败。
- dtype/format/ref一致性：输出涉及的input/output、实际值和约束。
- 真正GE/FE状态机、缓存或内部对象一致性破坏才保留`E19999/E29999`。
- `REPORT_INNER_ERR_MSG`不得作为“无需注册正式码”的便捷出口。

### 3.6 InferAxis入口（已废弃日落，不维护）

`INFER_AXIS_TYPE_ERR_REPORT`共90条，主要信息为获取op desc、input desc或axis信息失败。

整改方案：

- desc由用户图缺失或输入数量不符：参数/图错误。
- axis越界、重复或不满足rank约束：正式axis/value错误，给出actual和合法区间。
- desc存在但框架获取失败：保留框架内部属性，记录node、input index和接口返回值。
- InferAxis子函数已有首错时，包装宏只返回，不再补报`EZ9999`。

### 3.7 Cube入口

`OPS_REPORT_CUBE_INNER_ERR`共84条，全部来自ops-transformer；`CUBE_INNER_ERR_REPORT_PLUGIN`共52条，来自canndev插件公共代码。

整改方案：

- Cube Tiling中的context/workspace为空按4.2节对象来源处理。
- M/N/K、dtype、format、layout和平台能力不符合约束时使用正式参数或不支持码。
- 编译、Tiling和Kernel启动失败分别由各自阶段码承接，不统一使用`E69999`。
- Caffe/ONNX插件转换失败应由Parser/模型转换错误承接，不使用`E59999`表示Cube内部故障。
- 真正Cube内部算法不变量异常需记录M/N/K、分形、L0/L1容量和Tiling key。

### 3.8 Runtime入口

`ACLNN_ERR_RUNTIME_ERROR`共124条。它只应表示实际Runtime API调用失败，但现有调用中还出现“当前SoC不支持”、dtype不匹配和内存申请失败等场景。

整改方案：

- Runtime调用失败：保留`EZ9903`摘要。
- 能力不支持：改用正式unsupported错误码。
- 用户dtype/shape错误：改用参数错误码。
- 内存申请失败：改用资源错误码并给出申请字节数。
- 下层已记录具体错误时，当前层不得再使用`OP_LOGE(ACLNN_ERR_RUNTIME_ERROR, ...)`覆盖首错。

## 4. 不同错误场景推荐使用错误码

### 4.1 用户参数 shape、dim、size 或跨 Tensor 关系错误

典型文本：

- `rank must be ...`
- `query and key must have same B/N/S/D`
- `shape check failed`
- `cannot broadcast`
- `last dim should be aligned`
- `actual_seq_len array is too long`

问题：这类错误用户能够通过修改输入解决，却大量使用 `OP_LOGE`、`OPS_REPORT_VECTOR_INNER_ERR` 或 `VECTOR_INNER_ERR_REPORT_TILIING`，最终显示 `EZ9999/E89999`。

改进：

| 子场景                   |           推荐错误码 |
| ------------------------ | -------------------: |
| 单 Tensor shape 错误     |        EZ0008/EZ0009 |
| 多 Tensor shape 关系错误 |               EZ0010 |
| rank/维数错误            | EZ0011/EZ0012/EZ0013 |
| shape size 错误          | EZ0014/EZ0015/EZ0016 |
| list/元素个数错误        |        EZ0025/EZ0038 |
| 其他跨参数组合约束       |        EZ0027/EZ0037 |

要求：错误信息必须包含参数名、实际 shape、期望 shape/关系、当前 layout 和修复动作。

### 4.2 dtype、format、layout、属性和值域错误

典型文本：

- `dtype must be FLOAT/int32`
- `only support ND/NHWC/BSND/TND`
- `interpolation_mode only supports ...`
- `sparse_mode/pre_tokens/next_tokens is invalid`
- `head_num/core parameters out of range`

问题：这些是最容易提供明确修复建议的错误，却常被包装为内部码。

改进：

| 子场景                       |           推荐错误码 |
| ---------------------------- | -------------------: |
| 单输入 dtype                 |        EZ0019/EZ0020 |
| 多输入 dtype 关系            |               EZ0021 |
| format/layout                | EZ0017/EZ0018/EZ0035 |
| 单属性或值域                 |        EZ0024/EZ0026 |
| 多属性/输入组合              |               EZ0027 |
| 真正不支持的 SoC/kernel 组合 |               EZ3002 |

不要因为校验发生在 Tiling 函数中，就把用户输入错误定义为 Tiling 内部错误。

### 4.3 Null 指针和输入获取失败

这是规模最大的单类风险之一，18,524 个调用点使用 null/context 检查族宏。必须先判断“谁拥有这个对象”：

| Null 对象                                           | 性质                     | 推荐处理                                                     |
| --------------------------------------------------- | ------------------------ | ------------------------------------------------------------ |
| API 必选输入、必选输出、条件必选 optional 输入      | 用户可修复               | EZ0037；语义确为 required-but-empty 时使用 EZ0004            |
| 输入 desc/shape 不存在，原因是调用者未传必选 Tensor | 用户可修复               | EZ0037/EZ0004，并指出参数名                                  |
| `TilingContext`、输出 shape 容器、raw tiling buffer | 框架不变量               | InferShape 阶段用 EZ1014，Tiling 阶段用 EZ1008；记录框架对象名 |
| compile info/platform info 未加载                   | 安装、加载或平台信息问题 | EZ1008，并提示核对 OPP、SoC、安装路径和加载日志              |
| executor/Host 临时 Tensor 分配失败                  | 资源问题                 | 由 ACL/Runtime 使用 EH0010/EE1013 等资源正式码，记录申请字节数和接口 |

禁止继续使用同一个 `OP_CHECK_NULL_WITH_CONTEXT` 同时处理上述五类对象。建议增加语义化检查宏，例如 `CHECK_REQUIRED_INPUT`、`CHECK_TILING_CONTEXT`、`CHECK_COMPILE_INFO`，让错误码由对象类型决定。

### 4.4 InferShape / InferDataType 失败

典型文本：`InferShape failed`、`infer dtype failed`、`promote type failed`。

改进原则：

1. 如果失败原因是具体输入 shape/dtype/format，发现点使用 `EZ00xx` 精确首报。
2. 如果输入合法但 InferShape 注册缺失或函数执行异常，使用已注册的 `EZ1014`。
3. dtype promote 因输入组合不兼容时使用 `EZ0021`，不要只返回 `ACLNN_ERR_PARAM_INVALID` 和一条泛化 `EZ1001`。
4. 外层看到 InferShape 返回失败时只补普通日志和关联 ID，不再追加 `EZ9999/EZ1001` 覆盖首错。

### 4.5 Tiling、模板匹配和平台资源计算失败

典型文本：

- `DoTiling/CalcTilingData failed`
- `MatmulApiTiling set failed`
- `GetHardwareInfo/Get core num failed`
- `no tiling template matched`
- `workspace size overflow`
- `failed to serialize tiling data`
- `memcpy_s/memset_s failed`

建议分流：

| 根因                                   | 推荐处理                                         |
| -------------------------------------- | ------------------------------------------------ |
| 用户 shape/dtype/value 超出可支持范围  | 对应 EZ00xx，并给出范围；不要报 E89999           |
| 当前 SoC/kernel 没有实现该合法组合     | EZ3002，列出当前组合和支持矩阵                   |
| Tiling 注册缺失或合法输入下算法失败    | EZ1008                                           |
| workspace 计算溢出/用户容量不足        | EZ0026，包含 required/actual bytes               |
| Host 内存不足                          | ACL/Runtime 资源正式码 EH0010/EE1013             |
| tiling data 缓冲区不足或序列化失败     | 过渡期 EZ1008；建议申请精确的 TilingData 正式码  |
| `memcpy_s/memset_s` 参数由算子计算错误 | EZ1008，并记录 dest size/count/ret；提交算子缺陷 |

`coreNum/ubSize == 0` 不能统一提示用户“修改输入”：需要先检查平台信息是否获取失败。若是平台/安装问题，消息必须指向 OPP、SoC 和平台查询阶段。

### 4.6 API 构造、executor 和 Kernel launch 失败

典型文本：

- `ADD_TO_LAUNCHER_LIST_AICORE failed`
- `alloc out tensor failed`
- `create executor failed`
- `launch kernel failed`

改进：

- 临时 Tensor/executor 资源不足：使用 ACL/Runtime 资源码，消息包含申请大小、资源类型和阶段。
- L0/InferShape 已有首错：API 层不重复报告。
- Tiling 或 kernel 选择失败：分别沿用 `EZ1008/EZ3002`。
- 设备任务下发或执行失败：保留 Runtime/Driver 首错，ACLNN 使用 `EZ9903` 摘要并附关联 ID。
- `ACLNN_ERR_INNER_NULLPTR` 只能表示内部返回对象意外为空，不能用于用户传入指针为空。

### 4.7 Kernel、MTE、Vector/Cube 和 Runtime 故障

这类场景是 `E*9***` 可能合理出现的区域，但不能只有一句“联系内部人员”。

| 场景                                               | 推荐上报                                                     |
| -------------------------------------------------- | ------------------------------------------------------------ |
| 用户 shape/workspace 可推导出越界                  | Host 下发前使用 EZ00xx 拦截                                  |
| 合法输入下 Kernel offset/循环边界错误导致 MTE 越界 | Runtime/Driver 原始码 + EZ9903；Fault Capsule 保存地址、长度、PC、core、tiling key |
| Vector/Cube 指令异常                               | 原始设备码 + EZ9903；记录指令、dtype、repeat/stride 和模板   |
| stream/task 超时、同步死锁                         | Runtime/Driver 正式码 + EZ9903；记录 stream/task、阈值和 kernel |
| HBM/ECC、设备复位、链路异常                        | 直接保留 Driver/RTS 正式码，算子层只补 op/kernel 上下文      |

长期建议新增正式语义：`Operator_Tiling_Data_Invalid`、`Operator_Kernel_Memory_Access_Out_Of_Bounds`、`Operator_Kernel_Instruction_Exception`。正式编号应由错误码治理流程分配，不能由算子仓自行编造。

### 4.8 Parser、GE/FE 和公共框架

`canndev` 中 6,208 个调用点归属公共框架，包含 `ONNX_PLUGIN_LOGE`、`REPORT_INNER_ERR_MSG`、`GE_OP_LOGE_WITH_REPORT` 和注册包装宏。

改进：

- parser 未注册使用现有 `EZ9010`；算子/kernel 不支持使用 `EZ3002/EZ3003`。
- 图节点、输入数量、轴推导、属性解析错误使用对应 graph/argument/config 正式码。
- 只有真正的 GE/FE 状态机、缓存或内部对象一致性破坏才保留内部错误语义。
- 公共注册宏不得在子函数已经首报后再次生成 `E19999/E79999/E89999`；包装层只记录返回路径和 correlation id。

### 5.2 示例索引：从调用入口到根因整改

| 示例 | 真实入口/触发场景                          | 原上报或传播风险              | 整改方向                                |
| ---- | ------------------------------------------ | ----------------------------- | --------------------------------------- |
| S01  | errno型OP_LOGE：x1/x2 shape不一致          | 561002→EZ9999                 | EZ0010，参数关系                        |
| S02  | errno型OP_LOGE：gamma rank非1              | 561002→EZ9999                 | EZ0011，rank约束                        |
| S03  | FAS dtype校验                              | 已有EZ0020                    | 保留精确码，完善actual/支持范围         |
| S04  | FAS layout与rank不匹配                     | 已有EZ0035                    | 保留精确码，补充layout/rank关系         |
| S05  | FAS keepProb值域校验                       | 已有EZ0026                    | 保留精确码；外层不再追加内部码          |
| S06  | API输出指针workspaceSize/executor为空      | 561103→EZ9999                 | EZ0037或兼容EZ1001，参数空指针          |
| S07  | FAS context检查中的多种空对象              | 空指针宏→EZ9999               | 用户输入、框架容器、元数据分流          |
| S08  | FAS平台信息和compileInfo均缺失             | opName型OP_LOGE→EZ9999        | 条件性EZ1008；已确认配置根因则配置码    |
| S09  | CeluV2 AllocTensor返回null                 | 561103→EZ9999                 | 追踪分配失败来源；不能直接等同HBM不足   |
| S10  | Contiguous返回null                         | 561103→EZ9999                 | 透传下层首错，外层仅日志                |
| S11  | CeluV2 launcher加入失败                    | 561103→EZ9999                 | 记录真实ret；按构建/选Kernel/Tiling分流 |
| S12  | CREATE_EXECUTOR失败                        | 561101/561000→EZ9999          | 创建点区分bad_alloc和初始化故障         |
| S13  | Conv2D InferShape失败                      | 561001→EZ9999                 | 参数首错优先；真正阶段失败EZ1014        |
| S14  | Conv2D launcher失败被写为FindKernel        | 561003→EZ9999                 | 返回值根因分流，不认定“找Kernel失败”    |
| S15  | WeightQuantBatchMatmulV2 launcher失败      | 561118→EZ9999                 | 非静态workspace校验，去除错误分类       |
| S16  | BlockAttnResUpdate不支持当前SoC            | 361001→EZ9903                 | EZ3002，不支持场景                      |
| S17  | DSATask aclrtMemcpyAsync失败               | 361001→EZ9903                 | Runtime首错优先；EZ9903摘要去重         |
| S18  | Unsqueeze输入不连续/推导失败               | 500001→EZ9999                 | 参数/内部调用契约/阶段失败分别治理      |
| S19  | Vector包装：MatmulApiTiling失败/mLimit非正 | E89999                        | 阶段失败与输入边界分开                  |
| S20  | Cube包装：workspace列表容器为空            | E69999                        | 框架Tiling契约，不是用户workspace不足   |
| S21  | ONNX Unsqueeze缺少axes                     | E79999                        | 模型属性错误；保留opset区分             |
| S22  | GE LoopCond rank/dtype不合法               | E19999                        | EZ0011/EZ0019或本模块等价正式码         |
| S23  | InferAxis宏：NonZeroWithValue desc为空     | EZ9999                        | 输入缺失与框架对象异常分流              |
| S24  | Caffe BatchMatMul动态转换失败              | E59999                        | 调用契约错误；不误报Cube执行错误        |
| S25  | Tiling注册包装：op_info_void为空           | E89999                        | 解析根因首报；注册层只传播              |
| S26  | FE融合：AIPP JSON字符串解析失败            | E29999                        | 配置错误；不能伪造文件路径              |
| S27  | OPP环境/JSON加载/静态元数据错误            | 部分561xxx→EZ9999，部分仅返回 | 按准确配置语义分支首报                  |
| S28  | GLU的SplitV结果数量违背内部契约            | 561000→EZ9999                 | 允许白名单内部码，补充定位现场          |

S03～S05和S27中的环境变量分支是**已有较合理实现的正向样例**，不应为了“整改E*9***”而重复替换；主要整改传播层和信息完整性。

### 5.3 参数场景：发现点精确首报

#### S01/S02：shape、rank校验不能使用Tiling内部errno

源码：
[AddRmsNormDynamicQuant::CheckShapeValid]
ops-nn/norm/add_rms_norm_dynamic_quant/op_host/op_api/aclnn_add_rms_norm_dynamic_quant.cpp:97

发生于API参数检查
原代码：

```cpp
if (x1Shape != x2Shape) {
    OP_LOGE(ACLNN_ERR_INNER_TILING_ERROR, "x1 and x2 shape mismatch.");
    return false;
}
if (gammaShape.GetDimNum() != 1) {
    OP_LOGE(ACLNN_ERR_INNER_TILING_ERROR, "gamma shape dim num should be 1.");
    return false;
}
```

整改示例（使用真实存在的参数宏，保留bool返回协议）：

```cpp
if (x1Shape != x2Shape) {
    const std::string actual = std::string(op::ToString(x1Shape).GetString()) +
                               ", " + op::ToString(x2Shape).GetString();
    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
        "aclnnAddRmsNormDynamicQuant", "x1,x2", actual,
        "x1 and x2 must have identical shapes; provide tensors with the same shape."); // EZ0010
    return false;
}
if (gammaShape.GetDimNum() != 1) {
    OP_LOGE_FOR_INVALID_SHAPEDIM(
        "aclnnAddRmsNormDynamicQuant", "gamma",
        std::to_string(gammaShape.GetDimNum()), "1"); // EZ0011
    return false;
}
```

同函数中gamma与x1最后一维不一致、smoothScale与gamma不一致也按EZ0010处理，输出两侧实际shape。访问`x1DimNum-1`之前先验证rank，防止校验逻辑本身越界。

用户下一步：调整x1/x2为同shape，gamma为一维并匹配最后一维。验收：构造shape不一致、gamma二维、gamma长度不匹配分别测试；只出现参数首错，不出现EZ9999。原`CheckParams`返回路径也需核对，不能在外层重新上报561002。

#### S03～S05：FAS已有精确dtype/layout/属性码，改进消息和传播

源码：[AnalyzeDtype]
ops-transformer/attention/flash_attention_score/op_host/arch22/flash_attention_score_tiling_general.cpp:1132、
[AnalyzeAttrs]
ops-transformer/attention/flash_attention_score/op_host/arch22/flash_attention_score_tiling_general.cpp:1163、
[AnalyzeLayout]
ops-transformer/attention/flash_attention_score/op_host/arch22/flash_attention_score_tiling_general.cpp:1228。

真实实现已经使用：

```cpp
OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName, "input",
    ge::TypeUtils::DataTypeToSerialString(inputDtype).c_str(),
    "not support input dtype for now");
OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "keepProb", std::to_string(keepProb),
    "should be in range of (0, 1]");
OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(opName, "input_layout", inputLayout,
    "shape dim num does not match input_layout");
```

整改示例：保留EZ0020/EZ0026/EZ0035，dtype的reason改为当前arch22分支实际列出的`FLOAT16/FLOAT/BF16`，参数名尽可能从`input`细化为真实输入；layout的reason增加query/key实际rank与layout长度。不同SoC/模板支持范围不同，不能全仓复用固定列表。

```cpp
OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName, "input",
    ge::TypeUtils::DataTypeToSerialString(inputDtype).c_str(),
    "This arch22 branch accepts FLOAT16, FLOAT or BF16; convert the input dtype accordingly.");
```

用户下一步：按当前SoC支持表选择dtype/layout，keepProb设为`(0,1]`。验收：精确码与实际约束一致；外层`GetShapeAttrsInfo`不再追加“fail to analyze context info”的EZ9999（见S25中的传播原则）。

#### S06：用户传入输出指针为空，不是内部对象为空

源码：
[aclnnSparseLightningIndexerKLLossGradMetadataGetWorkspaceSize]
ops-transformer/attention/sparse_lightning_indexer_kl_loss_grad_metadata/op_host/op_api/aclnn_sparse_lightning_indexer_kl_loss_grad_metadata.cpp:33。

原代码：

```cpp
if (workspaceSize == nullptr) {
    OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "workspaceSize is nullptr");
    return ACLNN_ERR_INNER_NULLPTR;
}
```

整改示例（errno型入口的最小兼容头依赖版本）：

```cpp
if (workspaceSize == nullptr) {
    OP_LOGE(ACLNN_ERR_PARAM_NULLPTR,
        "aclnnSparseLightningIndexerKLLossGradMetadataGetWorkspaceSize: "
        "workspaceSize is null. Pass the address of a writable uint64_t variable."); // EZ1001
    return ACLNN_ERR_PARAM_NULLPTR; // 公开返回状态变更需评审
}
```

目标精确方案可改用已有`OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(api,"workspaceSize",reason)`上报EZ0037；该宏不能与上述OP_LOGE同时首报。若必须保持原返回值，仍可上报EZ0037后返回原561103。`executor == nullptr`同理：传入可写`aclOpExecutor*`变量的地址，而不是要求用户事先构造executor。

验收：分别传null的workspaceSize与executor，消息能指出具体参数和正确传参形式。不能误将`workspaceSize`输出地址为空解释为执行阶段workspace内存未分配。

### 5.4 空对象、资源和下层传播：先判断对象来源

#### S07/S08：FAS上下文中不同来源的null不能共用内部码

源码：[CheckContext]
ops-transformer/attention/flash_attention_score/op_host/arch22/flash_attention_score_tiling_general.cpp:663、
[GetPlatformInfo]
ops-transformer/attention/flash_attention_score/op_host/arch22/flash_attention_score_tiling_general.cpp:636。

原代码分别包含：

```cpp
OP_CHECK_NULL_WITH_CONTEXT(context_, queryShape);
OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(opName, "compileInfoPtr is null."), return ge::GRAPH_FAILED);
```

整改设计示意：

```text
queryShape缺失
  ├─ 必选query未传/图输入缺失 → EZ0037或EZ0004，指出query和必选条件
  └─ 合法输入已传但框架shape未构建 → 阶段/框架契约错误，不能归罪于用户
workspaces / rawTilingData为空
  → TilingContext输出容器或buffer契约问题，不是用户执行workspace容量不足
platformInfo为空且compileInfo为空
  → 确认已知配置根因则精确配置码；否则EZ1008阶段摘要，记录两个来源均不可用
```

正式阶段首报示例（仅用于确认无更精确首错的Tiling失败分支）：

```cpp
const std::vector<const char*> keys = {"opName", "reason"};
const std::vector<const char*> values = {
    opName,
    "GetPlatformInfo failed: both platformInfo and compileInfo are unavailable. "
    "Check the SoC-specific OPP package and its loading logs."};
REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, values);
return ge::GRAPH_FAILED;
```

上述`opName`沿用所选FAS函数的字符串类型；其他文件若使用std::string需传`.c_str()`并保证生命周期。框架context本身为null时不能先调用context的成员获取名称，需采用安全的已知op名。

用户下一步：输入缺失补参数；平台/元数据缺失核对SoC、OPP路径和加载过程；框架容器缺失则保留版本、调用阶段和现场供算子/框架开发者修复。验收：三类故障提示不同，且不把rawTilingData容器当成HBM。

#### S09：AllocTensor返回null，只能证明构造失败，不能证明内存类别

源码：[l0op::CeluV2]
ops-nn/activation/celu_v2/op_api/celu_v2.cpp:34

原代码：

```cpp
auto out = executor->AllocTensor(self->GetViewShape(), self->GetDataType(), Format::FORMAT_ND);
if (out == nullptr) {
    OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "alloc out tensor failed.");
    return nullptr;
}
```

整改设计：追到`AllocTensor`实际失败点，分别识别Tensor描述对象、Host对象、设备内存、大小溢出和已有下层故障。只拿到null的当前层不应直接上报`EH0010/EE1013`。

```cpp
// 外层传播示例：前提是分配实现已保证失败分支有首错。
if (out == nullptr) {
    OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR,
        "CeluV2: AllocTensor(out) failed during executor construction; "
        "shape=%s, dtype=%s. See the allocation failure reported at its source.",
        op::ToString(self->GetViewShape()).GetString(),
        op::ToString(self->GetDataType()).GetString());
    return nullptr;
}
```

若分配层尚无首报，先改分配层；不能仅删除外层上报造成“有失败无答案”。Host内存不足的真实正向样例：[Runtime Context::TryAllocFastCq](runtime/src/runtime/core/src/context/context.cc:555)，其中明确按`sizeof(Stream), "new"`上报`EE1013`。`EH0010/EE1013`只适用于注册语义中的Host内存，设备HBM不足应保留对应Runtime/Driver资源码。

用户下一步取决于根因：Host资源不足释放Host资源；HBM不足降低设备内存压力；非法大小修正shape/计算；不能统一建议调用`aclrtMalloc`解决Tensor描述对象失败。

#### S10/S11：Contiguous和launcher失败，外层不改写首错

源码：
[Metadata API的Contiguous失败分支]
ops-transformer/attention/sparse_lightning_indexer_kl_loss_grad_metadata/op_host/op_api/aclnn_sparse_lightning_indexer_kl_loss_grad_metadata.cpp:67、
[CeluV2 launcher]
ops-nn/activation/celu_v2/op_api/celu_v2.cpp:47

前者输入已确认非null，内部转换结果却被写成“cu_seqlens_q contiguous is null”；后者真实检查的是`ret`而非指针。

launcher整改示例：

```cpp
auto ret = ADD_TO_LAUNCHER_LIST_AICORE(CeluV2, OP_INPUT(self), OP_OUTPUT(out), OP_ATTR(alpha));
if (ret != ACLNN_SUCCESS) {
    OP_LOGE_WITHOUT_REPORT(ret,
        "CeluV2: ADD_TO_LAUNCHER_LIST_AICORE failed during task-list construction, ret=%d.", ret);
    return nullptr;
}
```

适用前提：下层已在根因点首报，或同步补齐其无首报分支。Contiguous也改为普通传播日志，保留转换阶段与输入名。短期保留nullptr返回；长期内部结果增加“value+status+诊断关联”的能力，避免上层丢失ret。**ADD_TO_LAUNCHER_LIST_AICORE是任务列表构建入口，不能仅凭其名称认定设备Kernel已经执行。**

验收：注入下层参数、Tiling、配置和资源失败；外层不新增EZ9999，真实ret能够关联到首错。没有首错的分支必须补齐后再迁移。

#### S12：CREATE_EXECUTOR失败，要在实际创建点处理异常

源码:
[aclnnGerGetWorkspaceSize]
ops-math/math/ger/op_api/aclnn_ger.cpp:149
[UniqueExecutor构造]
opbase/src/nnopbase/composite_op/aclnn_engine/op_executor.cpp:895

真实创建点为：

```cpp
UniqueExecutor::UniqueExecutor(const char* funcName) : funcName_(funcName), uniqueExecutor_(new aclOpExecutor())
```

因此外层`uniqueExecutor.get()!=nullptr`检查并不能覆盖所有分配失败：普通`new`可以抛出`std::bad_alloc`，`aclOpExecutor`构造内部也可能失败。

整改设计示意：在框架创建边界统一捕获/转换异常，保持资源清理和C接口异常边界安全；只有确认Host对象分配失败时上报相应Host资源正式语义及真实申请接口/大小。初始化失败则保留初始化根因，不谎报内存不足。Ger层只传播原561101或经兼容评审后的返回状态，不再生成第二条EZ9999。

验收：对象分配失败、构造内部初始化失败分别注入；无C++异常逃出公开C API，无资源泄漏，两类原因可区分。不能只把Ger的一行日志换成资源码就视为完成整改。

### 5.5 561xxx/361xxx/500001：保留状态，纠正上报语义

#### S13：InferShape已有明确阶段，外层不补泛化内部码

源码：[Conv2D]
ops-nn/conv/convolution_forward/op_host/op_api/convolution.cpp:634。

原分支：

```cpp
if (ret != ACLNN_SUCCESS) {
    OP_LOGE(ACLNN_ERR_INNER_INFERSHAPE_ERROR, "InferShape failed.");
    output = nullptr;
    return ACLNN_ERR_INNER_INFERSHAPE_ERROR;
}
```

整改示例：该传播层改为`OP_LOGE_WITHOUT_REPORT(ret, "Conv2D INFER_SHAPE failed, ret=%d.", ret)`，维持output清理和兼容返回状态。在InferShape发现点：shape/dtype不合法先报精确参数码；输入合法但注册/执行失败，按`{"opName","reason"}`首报EZ1014。此处仅凭ret失败不能区分两者。

用户下一步：参数首错修改输入；“InferShape function does not exist”核对注册/加载；合法输入推导失败交给算子开发者排查实现。验收：两种失败产生不同结论，公开返回状态和上报语义分别校验。

#### S14/S15：FindKernel/StaticWorkspace errno与实际失败点不符

源码：[Conv2D launchRet分支]
ops-nn/conv/convolution_forward/op_host/op_api/convolution.cpp:641
[WeightQuantBatchMatmulV2]
ops-nn/matmul/weight_quant_batch_matmul_v2/op_host/op_api/weight_quant_batch_matmul_v2.cpp:51

原代码分别上报：

```cpp
OP_LOGE(ACLNN_ERR_INNER_FIND_KERNEL_ERROR, "Conv2D ADD_TO_LAUNCHER_LIST_AICORE failed.");
OP_LOGE(ACLNN_ERR_INNER_STATIC_WORKSPACE_INVALID, "ADD_TO_LAUNCHER_LIST_AICORE failed.");
```

整改示例：与S11相同，日志改用`OP_LOGE_WITHOUT_REPORT(launchRet/ret, ..., launchRet/ret)`，根因由构建流程首报。确实无支持Kernel时使用EZ3002/EZ3003；动态JSON不存在才用EZ1013；Tiling失败用EZ1008；Runtime调用失败保留下层首错。**这里并没有直接检查静态workspace JSON，也没有直接证明Kernel不存在。**

兼容期原返回561003/561118可以暂留，但应标明为历史摘要；若内部函数允许透传launchRet，评审后再调整返回协议。验收：不要把所有launcher失败一对一映射成“缺Kernel”或“workspace容量不足”。

#### S16：SoC不支持不应报Runtime错误

源码：[BlockAttnResUpdate::CheckAiCoreSupport]
ops-transformer/attention/block_attn_res_update/op_api/aclnn_block_attn_res_update.cpp:84

原代码：

```cpp
if (GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_3510) {
    OP_LOGE(ACLNN_ERR_RUNTIME_ERROR, "BlockAttnResUpdate only supports Ascend 950.");
    return ACLNN_ERR_RUNTIME_ERROR;
}
```

整改示例（明确模板字段）：

```cpp
const std::string actualSoc = GetCurrentPlatformInfo().GetSocLongVersion();
const std::string reason = "Current SoC=" + actualSoc +
    "; this implementation requires Ascend 950 (DAV_3510). Use a supported SoC or another implementation.";
const std::vector<const char*> keys = {"optype", "opskernel", "reason"};
const std::vector<const char*> values = {"BlockAttnResUpdate", "AiCore", reason.c_str()};
REPORT_PREDEFINED_ERR_MSG("EZ3002", keys, values);
return ACLNN_ERR_RUNTIME_ERROR; // 兼容期保留；新的返回语义另行评审
```

用户下一步：切换支持SoC或实现，不是排查stream/task。若平台查询本身失败，应先报平台获取问题，不能直接判定SoC不支持。验收：unsupported测试中无EZ9903，actualSoC和支持范围完整。

#### S17：真实Runtime调用失败可以保留EZ9903，但不能丢失原始rc

源码：[DSATask::ParamMemCpy]
opbase/src/nnopbase/composite_op/aclnn_engine/dsa_task.cpp:16

原代码：

```cpp
const auto rc = aclrtMemcpyAsync(workspaceBaseAddr_, destMax, workspaceHolder_, sizeof(workspaceHolder_),
    ACL_MEMCPY_HOST_TO_BUF_TO_DEVICE, stream);
if (rc != ACLNN_SUCCESS) {
    OP_LOGE(ACLNN_ERR_RUNTIME_ERROR, "aclrtMemcpyAsync workspace input failed: %d", rc);
    return ACLNN_ERR_RUNTIME_ERROR;
}
```

整改传播日志示例：

```cpp
OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_RUNTIME_ERROR,
    "DSATask::ParamMemCpy: aclrtMemcpyAsync failed, rc=%d, destMax=%zu, "
    "count=%zu, stream=%p; retain the Runtime first error.",
    rc, destMax, sizeof(workspaceHolder_), static_cast<void*>(stream));
```

前提：本次故障已有Runtime具体首错。若确无首错，可用普通errno型OP_LOGE形成一次EZ9903摘要，但记录API、rc、阶段和关联现场，不添加EZ9999。还应审查`sizeof(workspaceHolder_)`对应的数据类型，不能未经核对改成猜测的workspace长度。

此处证明的是异步拷贝API立即返回失败；API返回成功后的设备故障可能在执行/同步阶段另行报告。验收要分别覆盖立即失败与后续异步失败，不把二者归为同一时刻。

#### S18：500001通用失败也会生成EZ9999，不能遗漏

源码：
[UnsqueezeNd]
ops-math/conversion/unsqueeze/op_host/op_api/unsqueeze.cpp:55

原代码：

```cpp
OP_LOGE(ACL_ERROR_FAILURE, "Input tensor must be contiguous.");
OP_LOGE(ACL_ERROR_FAILURE, "InferShape failed for squeeze operation.");
```

整改设计：如果公开契约要求连续输入，在API校验点用EZ0037并说明如何创建连续Tensor；若公开API承诺支持非连续输入，则补Contiguous转换，L0收到不连续输入属于内部调用契约错误，不能要求用户绕过API承诺。推导失败需要定位`UnsqueezeNdInferShape`中的axis/rank根因，参数问题精确首报；合法输入下推导异常才使用EZ1014。第二条消息中的`squeeze`应改为真实`UnsqueezeNd`。

验收：非连续合法公开输入按承诺处理；非法axis给出actual、允许区间；不再将两类问题统一上报500001→EZ9999。

### 5.6 Vector/Cube/插件/GE/注册入口的实际整改

#### S19：Vector宏中的Tiling执行失败与派生mLimit异常分开

源码：[GroupedMatmulSwigluQuant Tiling]
ops-transformer/gmm/grouped_matmul_swiglu_quant/op_host/grouped_matmul_swiglu_quant_tiling.cpp:189

原代码：

```cpp
OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "grouped_matmul_swiglu_quant_tiling, get tiling failed");
OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "mLimit is %ld, must be greater than 0.", mLimit);
```

整改示例：对`tiling.GetTiling(...)==-1`保存返回值、M/N/K、固定分块参数和当前SoC；输入已校验且合法时首报EZ1008，或者透传MatmulApiTiling已有首错。`mLimit`是由固定workspace策略和k/n等派生计算得到，不是用户直接传入属性；不能机械改为“mLimit参数非法”。先验证n/k和分母合法、防止除零/溢出；输入超出明确范围用EZ00xx或不支持语义，合法输入下策略失败用EZ1008。用户提示应指向真实可改参数，而不是内部mLimit。

GetTiling阶段整改代码示例（输入已合法校验、下层没有具体首错的分支）：

```cpp
const auto tilingRet = tiling.GetTiling(tilingData.mmTilingData);
if (tilingRet == -1) {
    const std::string reason = "MatmulApiTiling::GetTiling failed, ret=" + std::to_string(tilingRet) +
        ", M=" + std::to_string(m) + ", N=" + std::to_string(n) + ", K=" + std::to_string(k) +
        "; inspect the fixed-split configuration and platform resource constraints.";
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {context->GetNodeName(), reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, values);
    return GRAPH_FAILED;
}
```

验收：GetTiling失败与输入边界分别触发；消息包含M/N/K与workspace策略，不能只报“get tiling failed”。

#### S20：Cube宏报告workspace容器为空，并非设备workspace容量不足

源码：[GroupedMatmulSwigluQuantV2BaseTiling::PostTiling]
ops-transformer/gmm/grouped_matmul_swiglu_quant_v2/op_host/op_tiling/grouped_matmul_swiglu_quant_v2_base_tiling.cpp:491

原代码：

```cpp
size_t *workspaces = context_->GetWorkspaceSizes(1);
OP_CHECK_IF(workspaces == nullptr, OPS_REPORT_CUBE_INNER_ERR(context_->GetNodeName(), "workspaces is null"),
    return ge::GRAPH_FAILED);
workspaces[0] = workspaceSize_;
```

整改示例：确认没有更精确首错后，按`opName,reason`首报EZ1008，reason为`PostTiling: GetWorkspaceSizes(1) returned null; required output-slot count=1`。这是Host/Tiling输出容器契约，不能提示用户使用aclrtMalloc补齐。真正执行阶段用户workspace容量不足，才报告required/actual bytes和具体分配接口。

整改代码示例（确认没有更精确下层首错时替换原检查）：

```cpp
size_t *workspaces = context_->GetWorkspaceSizes(1);
if (workspaces == nullptr) {
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {context_->GetNodeName(),
        "PostTiling: GetWorkspaceSizes(1) returned null; required output-slot count=1. "
        "Check the TilingContext construction, not the user device allocation."};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, values);
    return ge::GRAPH_FAILED;
}
workspaces[0] = workspaceSize_;
```

同函数还应在`SaveToBuffer`前校验rawTilingData的数据地址与capacity，不能只检查容器对象。验收分别覆盖容器为空和buffer容量不足。

#### S21：ONNX缺axes是模型属性问题，不是Parser内部崩溃

源码：[ParseParamsUnsqueeze]
canndevops/built-in/framework/onnx_plugin/unsqueeze_plugin.cc:28

原代码：

```cpp
if (axes.size() == 0) {
    ONNX_PLUGIN_LOGE(op_dest.GetName().c_str(), "axes is a required argument, please check it!");
    return PARAM_INVALID;
}
```

整改示例（完成opbase公共语义入口依赖后）：

```cpp
OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(op_dest.GetName(), "axes",
    "This Unsqueeze parser variant requires a non-empty INTS axes attribute. "
    "Check the model opset and supply axes in the representation required by that parser variant."); // EZ0037
return PARAM_INVALID;
```

不能把这一规则推广到所有ONNX Unsqueeze版本：同文件存在`ParseParamsUnsqueezeV3`，必须按实际注册/opset判断属性形式与输入形式。插件原有返回PARAM_INVALID可以保留。验收：缺属性、类型不符、不同parser变体分别测试，不再报E79999。

#### S22：GE的LoopCond rank/dtype校验应上报输入语义

源码：[LoopCondInferImpl]
canndevops/built-in/op_proto/control_flow_ops.cc:47

原rank非标量和dtype非BOOL分支均使用`REPORT_INNER_ERR_MSG("E19999",...)`。
整改示例（完成公共入口依赖与模块归属评审后）：

```cpp
// 原分支保留UNKNOWN_RANK放行规则，不改变动态shape语义。
OP_LOGE_FOR_INVALID_SHAPEDIM(TbeGetName(op), "x", std::to_string(input_dims.size()), "0"); // EZ0011
// 在原dtype != DT_BOOL分支中：
OP_LOGE_FOR_INVALID_DTYPE(TbeGetName(op), "x", DataTypeToStringDesc(input_type), "BOOL"); // EZ0019
```

两条示例属于不同分支，不能连续执行；保留GRAPH_FAILED返回，不再额外上报E19999。若GE要求本模块正式码，按现有GE注册的等价Argument语义迁移，而不是自行编造E1编号。用户下一步：LoopCond输入x改为BOOL标量。验收：unknown-rank不误拒绝，rank和dtype错误分别输出精确约束。

#### S23：InferAxis宏的名字不能替代实际对象根因

源码：[NonZeroWithValueInfer]
canndevops/built-in/op_proto/array_ops.cc:1230

原代码：

```cpp
CHECK(op_desc == nullptr, INFER_AXIS_TYPE_ERR_REPORT(TbeGetName(op), "Failed to get op desc"), return GRAPH_FAILED);
CHECK(x_input == nullptr, INFER_AXIS_TYPE_ERR_REPORT(TbeGetName(op), "Failed to get x desc"), return GRAPH_FAILED);
```

整改设计：`x_input`缺失且确为图中未提供必选x，报正式参数/图输入缺失码并输出node、input index=0、param=x；已合法构建operator但取不到op_desc属于框架契约/生命周期异常，可以保留模块白名单内部码或准确阶段错误。输出desc容器缺失也不能当成用户axis越界。本例没有实际axis越界校验，不应硬映射为axis错误。

用户下一步按对象来源区分补模型输入与提交框架现场；验收同时覆盖缺输入和合法对象获取失败。

#### S24：Caffe动态转换失败，不应报Cube内部执行错误

源码：[ParseParamBatchMatMul]
canndevops/built-in/framework/caffe_plugin/caffe_batch_matmul_plugin.cc:29

原代码：

```cpp
auto layer = dynamic_cast<const caffe::LayerParameter*>(op_src);
CHECK(layer == nullptr,
    CUBE_INNER_ERR_REPORT_PLUGIN(op_name.GetString(), "failed to convert src op."),
    return FAILED);
```

整改设计：明确这是模型Parser的源protobuf类型检查，不涉及Cube Kernel执行。调用者传错framework/message类型时在Parser边界报模型/调用契约正式语义，包含expected=`caffe::LayerParameter`、实际message类型、node和framework；契约正确却转换失败则保留Parser内部白名单错误，不使用E59999假称Cube故障。

此分支不是“Parser未注册”，所以不能改成EZ9010。新增精准Parser消息类型码需走正式注册流程。验收：传错消息类型的故障能定位到转换边界，而非建议排查Cube指令。

#### S25：注册包装和FAS传播层，不重复上报泛化内部码

源码：[REGISTER_OP_TILING_V3_CUSTOM]
canndevops/common/ophost_comm/op_tiling/op_tiling_util.h:48
[FAS GetShapeAttrsInfo]
ops-transformer/attention/flash_attention_score/op_host/arch22/flash_attention_score_tiling_general.cpp:973

原注册宏在`op_info_void==nullptr`时上报E89999，随后直接`return opfunc(...)`。**该快照没有在opfunc失败后再补报的分支，不应将“重复报错风险”写成已经证实的这条宏行为。** 真正风险是解析函数返回nullptr后，注册层用E89999丢失原解析原因；解析代码还直接调用`nlohmann::json::parse`，需核对异常边界。

FAS真实传播层：

```cpp
OP_CHECK_IF(CheckContext() != ge::GRAPH_SUCCESS, OP_LOGE(opName, "invalid context."), return ge::GRAPH_FAILED);
OP_CHECK_IF(!AnalyzeAttrs() || !AnalyzeDtype() || !AnalyzeLayout() || !AnalyzeOptionalInput(),
    OP_LOGE(opName, "fail to analyze context info."), return ge::GRAPH_FAILED);
```

整改示例：在保证每个失败子分支首报后，将此处opName型OP_LOGE替换为项目已有`OP_LOGE_WITHOUT_REPORT`；注册parse函数分别捕获JSON解析错误、对象分配异常和字段校验错误，在最内层按准确配置/资源语义首报，注册层只返回。若目前有失败分支无首报，需先补齐，不能全局删除上报。

验收：keepProb非法只出现EZ0026首错；parse失败不再被注册层E89999替代；正常opfunc失败不新增本不存在的包装报错。

#### S26：FE AIPP字符串解析错误，应保留配置来源

源码：[AippQuantParamAdjust::UpdateAippJsonStr]
canndevops/built-in/fusion_pass/graph_fusion/ai_core/quant_pass/aipp_quant_param_adjust_fusion_pass.cc:42

原代码：

```cpp
aipp_cfg_json = nlohmann::json::parse(aipp_cfg_str);
// catch分支：
REPORT_INNER_ERR_MSG("E29999", "Failed to parse aipp_cfg_str, which [%s] is invalid, err:%s", aipp_cfg_str.c_str(),
    ex.what());
```

整改设计：根因是AIPP配置字符串解析失败，记录node、配置属性来源、JSON异常/位置和修复动作。这里解析的是字符串，不是已经定位的磁盘文件；不能套EZ1004的`file`字段并填一个伪造路径。优先使用本模块现有准确配置/属性码，若采用跨模块算子公共入口，可用EZ0037表达配置属性非法；字符串由框架自产生且输入合法时则归入内部配置生成缺陷。

采用公共参数入口时的整改代码示例（仅用于确认配置由用户提供的原catch分支）：

```cpp
const std::string reason = std::string("Invalid AIPP JSON configuration: ") + ex.what() +
    "; correct the JSON syntax of the AIPP configuration attached to this node.";
OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(aipp_node->GetName(), kAippConfigPath, reason); // EZ0037
return FAILED;
```

这是新增公共入口依赖后的建议，不表示原FE文件已经包含对应头。若配置来自框架生成，则改修配置生成链，不套用“用户配置非法”。验收：畸形JSON提示校正配置语法；框架生成非法JSON提示修复生成实现。敏感配置内容需脱敏，避免全量字符串泄漏和过长消息截断。

### 5.7 配置类561xxx的真实使用：逐分支迁移，不按首位统一映射

#### S27-A：OPP路径错误可以返回561107，但上报应是配置语义

源码：[GetOppKernelPath]
opbase/src/nnopbase/composite_op/aclnn_engine/kernel_utils.cpp:37

真实分支已使用：

```cpp
OP_LOGE_FOR_CONFIG_ERROR_INVALID_ENVIRONMENT_VARIABLE("Get opp kernel path", "ASCEND_OPP_PATH");
return ACLNN_ERR_INNER_OPP_PATH_NOT_FOUND;
```

这是“返回5开头状态，但并不必然上报EZ9999”的正向样例。需核对宏对应模板：**未设置环境变量**与**已设置但路径不存在/不可访问**要分开。后者不能继续声称“is not configured”，应记录实际路径及不存在/权限/解析失败原因，并使用准确环境值或文件访问正式语义。外层不得再普通OP_LOGE(561107)泛化。

用户下一步：设置正确OPP路径并检查目录、权限和对应SoC包。验收：unset、错误路径、权限失败三种消息不同；路径回退逻辑维持原有行为。

#### S27-B：561108 JSON加载失败分成路径、打开、解析三类

源码：[ReadJsonInfo]
opbase/src/nnopbase/common/op_info_record/op_info_serialize.cpp:61
真实代码中`mmRealPath`失败和`ifs.is_open()`失败返回561108，JSON异常则普通OP_LOGE(561108)上报EZ9999。

解析异常整改示例（沿用真实变量与异常对象）：

```cpp
const std::vector<const char*> keys = {"file", "reason"};
const std::vector<const char*> values = {opInfoPath, e.what()};
REPORT_PREDEFINED_ERR_MSG("EZ1004", keys, values);
ifs.close();
return ACLNN_ERR_INNER_LOAD_JSON_FAILED;
```

只适用于本例的真实JSON文件解析失败，部署前核对EZ1004与目标文件类型的注册适用范围。打开失败用EZ1003并包含真实文件与原因；路径定位失败先区分路径不存在与环境来源，不能伪造异常原因。动态shape找不到算子JSON且满足EZ1013注册语义时才用EZ1013。

源码：[KernelMgr传播分支]
opbase/src/nnopbase/composite_op/aclnn_engine/kernel_mgr.cpp:262
还在`AppendDynBin`失败后用561108再报一次泛化消息；下层首报补齐后改成`OP_LOGE_WITHOUT_REPORT(ret,...)`并保留原ret或兼容返回状态。

验收：缺文件、权限失败、畸形JSON分别注入；提示分别是安装/权限/语法问题，而不是统一“联系内部人员”。

#### S27-C：561118/561119真实静态元数据错误与S15不同

源码：[OpKernelBin::ParseStaticWorkSpace / ParseStaticBlockdim]
opbase/src/nnopbase/composite_op/aclnn_engine/op_kernel_bin.cpp:36

真实触发分别为：

```cpp
OP_LOGE(ACLNN_ERR_INNER_STATIC_WORKSPACE_INVALID, "Workspace does not contain [size].");
OP_LOGE(ACLNN_ERR_INNER_STATIC_BLOCK_DIM_INVALID, "Static json does not contain [blockDim].");
OP_LOGE(ACLNN_ERR_INNER_STATIC_BLOCK_DIM_INVALID, "BlockDim[%ld] is out of range [0, 65535].", staticBlockDim_);
```

整改设计：在持有JSON路径的调用层传入真实source path；首报文件字段缺失/类型不符/值域错误的准确配置语义（符合已注册文件解析码时用EZ1005等，并核对其文件类型），包括`workspace.size`或`blockDim`字段路径、actual与注册约束。当前函数只拿到json对象，不能凭空输出文件名。blockDim取值范围沿用该函数真实检查`[0,65535]`，不在日志整改中擅改执行校验规则。

这些是算子包生成/配置问题，不是用户执行时少分配workspace；优先在包生成CI阻断。用户下一步：重新生成/安装匹配的算子包，开发者检查JSON生成器。验收：缺字段、类型错误、越界分别能定位到真实文件和字段。

其他561xxx如JSON dtype/format、key冲突和属性数量错误也必须按实际发现点区分“用户输入”与“包元数据/框架生成缺陷”；本节不声称每一个状态都有一对一正式码。

### 5.8 保留内部码的边界与设备故障整改

#### S28：真实内部不变量可以保留EZ9999，而不是全部转参数码

源码：[aclnnGluGetWorkspaceSize的SplitV结果检查]
ops-nn/activation/glu/op_host/op_api/aclnn_glu.cpp:207

原代码：

```cpp
if (splitResult->Size() != static_cast<size_t>(SPLIT_NUM)) {
    OP_LOGE(ACLNN_ERR_INNER, "The result of SplitV should be equal 2, but get %zu.", splitResult->Size());
    return ACLNN_ERR_INNER;
}
```

整改示例（仅在输入已合法校验、SplitV确应产生两个结果时允许）：

```cpp
OP_LOGE(ACLNN_ERR_INNER,
    "aclnnGlu: internal SplitV result-count invariant failed, expected=%zu, actual=%zu, "
    "positiveDim=%ld, splitShape=%ld. Preserve input metadata and executor construction logs "
    "for the SplitV/operator implementation owner.",
    static_cast<size_t>(SPLIT_NUM), splitResult->Size(), positiveDim, splitShape);
return ACLNN_ERR_INNER;
```

仍可为EZ9999，但纳入内部白名单，补充shape、算子组合路径、版本及现场关联。若追溯发现此前未校验dim或split合法性，应先修参数检查，不能以内部不变量为由掩盖用户输入问题。

用户下一步：保存输入元数据和最早失败现场供实现责任人修复，不要求用户修改一个不存在的“结果数量参数”。验收：合法输入下故障注入保留内部语义；非法输入在更早参数层拦截。

