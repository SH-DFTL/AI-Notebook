# 第5章 工作线程（Worker）架构与生命周期

## 5.1 Worker概述

Worker是vLLM推理引擎的核心执行单元，负责模型加载、内存管理、推理执行和健康检查。vllm-ascend的Worker实现在`vllm_ascend/worker/worker.py`中，继承自vLLM的`GPUWorker`。

Worker类层次结构：
```
vllm.v1.worker.gpu_worker.Worker (GPUWorker)
  └─> vllm_ascend.worker.worker.Worker (AscendWorker)
       └─> (可选) vllm_ascend.worker.v2.model_runner.NPUModelRunner
```

## 5.2 AscendWorker 核心职责

### 5.2.1 初始化流程

```python
class Worker(GPUWorker):
    def init_device(self, vllm_config: VllmConfig):
        # 1. 设置NPU设备
        self.init_device_npu(vllm_config)

        # 2. 初始化内存池
        self._init_memory_pool(vllm_config)

        # 3. 初始化分布式环境
        ensure_model_parallel_initialized(...)

        # 4. 注册ATB扩展
        _register_atb_extensions()

        # 5. 初始化静态内核运行时
        initialize_static_kernel_runtime()

        # 6. 初始化Batch不变性
        init_batch_invariance()

        # 7. 初始化aclgraph
        acl_graph = AclGraph(...)
```

### 5.2.2 关键初始化步骤详解

**1. 设备绑定与内存池初始化**：
```python
def init_device_npu(self, vllm_config):
    # 设置NPU设备
    torch.npu.set_device(gpu_id)

    # 初始化CaMem分配器（NPU内存管理）
    self.camem = CaMemAllocator(
        device=self.device,
        mem_pool_size=self._get_mem_pool_size()
    )

    # 启动内存睡眠唤醒管理器（用于低功耗场景）
    self.sleep_manager = SleepWakeupManager(self.device)
```

**2. CPU亲和性绑定**：
```python
from vllm_ascend.cpu_binding import bind_cpus
# 根据HardwareProfile的cpu_binding_mode决定绑定策略
# - TOPO_AFFINITY (A5): 基于拓扑的亲和性
# - SOCKET_AFFINITY (310P): 基于Socket
```

**3. aclgraph初始化**：
```python
from vllm_ascend.compilation.static_kernel import (
    initialize_static_kernel_runtime,
    release_static_kernels
)
# 初始化静态内核运行时，用于图编译
```

## 5.3 模型执行

### 5.3.1 execute_model 方法

```python
def execute_model(
    self,
    scheduler_output: SchedulerOutput
) -> ModelRunnerOutput:
    # 1. 准备输入数据
    # 2. 调用模型Runner执行前向传播
    output = self.model_runner.execute_model(scheduler_output)
    # 3. 后处理（采样、解码）
    return output
```

### 5.3.2 推理细节

- **Prefill阶段**：处理输入Prompt的所有Token，生成KV Cache
- **Decode阶段**：逐Token生成，每次依赖之前的KV Cache
- **Chunked Prefill**：将长Prompt分块处理，与Decode请求混合调度

## 5.4 KV Cache管理

Worker负责KV Cache的完整生命周期管理：

```python
def _init_kv_cache(self, kv_cache_config):
    # 1. 构建KV Cache配置
    kv_cache_config_builder = get_kv_cache_config_builder(
        self.vllm_config, ...)

    # 2. 分配NPU内存
    kv_caches = {}
    for layer_id, layer_spec in enumerate(layer_specs):
        kv_caches[layer_id] = self.camem.allocate(layer_spec.cache_size)

    return kv_caches
```

## 5.5 健康检查

AscendWorker实现了基于`npu-smi`的健康检查机制：

```python
def check_health(self):
    card_id, _ = resolve_card_id_for_health(self.device.index)
    result = subprocess.run(
        ["npu-smi", "info", "-i", str(card_id), "-t", "health"],
        capture_output=True, text=True, timeout=5
    )
    # 解析输出，检查Health状态是否为OK
```

## 5.6 模型Runner

`vllm_ascend/worker/worker.py`中通过`self.model_runner`调用模型执行。当前支持两种Runner：

1. **默认Runner**：从`GPUWorker`继承的标准模型Runner
2. **NPUModelRunner**：在`vllm_ascend/worker/v2/model_runner.py`中实现的昇腾优化Runner

NPUModelRunner的优化包括：
- 昇腾特定的算子选择
- aclgraph支持
- 自定义注意力后端

## 5.7 生命周期管理

```
[初始化阶段]
init_device()
  ├─> 设备绑定
  ├─> 内存池初始化
  ├─> 分布式初始化
  ├─> ATB扩展注册
  └─> aclgraph初始化
      │
[加载阶段]
load_model()
  ├─> 权重加载
  ├─> KV Cache分配
  └─> 图编译（aclgraph）
      │
[运行阶段]
execute_model() * N
  ├─> Prefill/Decode
  └─> 采样
      │
[清理阶段]
  ├─> release_static_kernels()
  ├─> 内存释放
  └─> 设备重置
```

## 5.8 小结

Worker是vllm-ascend执行推理任务的核心组件，负责从设备初始化到模型执行的全生命周期管理。它通过组合硬件抽象层、编译优化层、注意力实现层等多个模块，完成高效的LLM推理。
