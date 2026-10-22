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

