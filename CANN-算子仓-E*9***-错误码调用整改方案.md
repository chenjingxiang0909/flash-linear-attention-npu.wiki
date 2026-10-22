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