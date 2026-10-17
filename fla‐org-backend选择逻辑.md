仓库链接：https://github.com/fla-org/flash-linear-attention

在fla-org上有一套register和dispatch机制，register按算子名/函数生成注册表（BackendRegistry），注册表中存储不同的backend（BaseBackend、TritonAscendBackend、TileLangBackend、GluonBackend），然后backend里面存储后端实现的优先级、具体实现函数、verify等。而dispatch从注册表返回包装函数wrapper，具体执行逻辑时wrapper会按照优先级遍历所有的backend，然后backend经过一系列的校验获取implement，校验通过则执行后端的具体函数。

BackendRegistry -> BaseBackend -> implement

```python
class BaseBackend:
    backend_type: ClassVar[str] = "base"
    package_name: ClassVar[str | None] = None
    env_var: str | None = None
    default_enable: ClassVar[bool] = True
    priority: ClassVar[int] = 5
    implementation: Callable | None = None
    verifier: Callable | None = None
```

# register
## register 用法
**用法1：@register传入算子名**
```python
@register('kda')
class TritonAscendKDABackend(BaseBackend):
    ...
```
最终效果：_operation_registries["kda"]._backends["triton_ascend"] = TritonAscendKDABackend实例

把kda的TritonAscendKDABackend实例注册到算子注册表中，后续通过入口函数名查找实例的同名方法

**用法2：@register传入外层函数**
```python
@register(chunk_kda)
class FlashKDABackend(BaseBackend):
    ...
```
最终效果：_function_registries[chunk_kda]._backends["flash_kda"] = FlashKDABackend实例

把flash kda的FlashKDABackend实例注册到函数注册表中，后续通过入口函数名查找实例方法

**用法3：@register传入函数名，指定后端**
```python
@register(swish_fwd, backend=TritonAscendBackend)
def swish_fwd_npu(x: torch.Tensor, output_contiguous: bool = False) -> torch.Tensor:
    ...
```
最终效果：_function_registries[swish_fwd]._backends["triton_ascend"] = TritonAscendBackend实例

TritonAscendBackend().implement = swish_fwd_npu

把swish_fwd的TritonAscendBackend实例注册到函数注册表中

## register逻辑


# dispatch
## dispatch 用法
用法 1：传入操作组名，使用共享注册表

```python
@dispatch('kda')
def chunk_kda_fwd_intra(...):
    ...
```

_operation_registries["kda"].dispatch得到包装函数，替换chunk_kda_fwd_intra

对应前面的注册用法 1：
```python
@register('kda')
class TritonAscendKDABackend(BaseBackend):
    def chunk_kda_fwd_intra(self, ...):
        ...
```

用法 2：不传参数，为入口函数创建独立注册表
```python
@dispatch
def chunk_kda(...):
    ...
```

_function_registries[chunk_kda].dispatch得到包装函数，替换chunk_kda

这种形式同时对应前面的注册用法 2 和用法 3：
```python
# 入口一：通过后端类提供实现
@dispatch
def chunk_kda(...):
    ...

@register(chunk_kda)
class FlashKDABackend(BaseBackend):
    ...

# 入口二：直接提供替代函数
@dispatch
def swish_fwd(...):
    ...

@register(swish_fwd, backend=TritonAscendBackend)
def swish_fwd_npu(...):
    ...
```

## dispatch逻辑
