# NeMo-RL MoE Refit 权重同步优化源码分析

本文针对 GitHub discussion
[https://github.com/NVIDIA-NeMo/RL/discussions/1189](https://github.com/NVIDIA-NeMo/RL/discussions/1189) 中描述的
"Journey of Optimizing Weight Transfer in Large MoE Models by 10x" 做源码对照分析。

结论先行：discussion 里的优化主线对应的是 **colocated vLLM refit**：
policy worker 和 vLLM executor 在同一批 GPU 上分时运行，训练后把 policy 权重
同步到 generation engine。当前仓库里的实现已经比 discussion 描述的早期形态
更进一步：大对象不再通过 Ray RPC 参数传递，而是使用 ZMQ 控制面 + CUDA IPC
数据面，Ray/vLLM `collective_rpc` 主要只负责触发 vLLM executor 进入接收逻辑。

## 背景：refit 为什么是瓶颈

在 RLHF / GRPO 等在线训练中，一个 step 通常包含：

1. rollout engine 用当前 policy 生成样本；
2. trainer 根据样本更新 policy；
3. 把更新后的 policy 权重同步回 rollout engine。

第 3 步在 NeMo-RL 里通常叫 `refit`。对于大 MoE 模型，training 和 generation
往往采用不同并行策略。例如训练侧可能是 EP/PP/TP 混合，generation 侧可能是
大 TP。refit 不只是拷贝权重，还涉及从训练并行布局导出/gather，再按 generation
后端可接受的形式加载。

discussion 给出的 DeepSeek V3 例子显示，未优化时 refit 约 692.5 秒，其中
IPC handle transfer 约 558.1 秒，是绝对主瓶颈。优化后总 refit 时间约 47.2 秒，
累计约 14.7x。

## 当前源码的 refit 入口

主要入口仍是 legacy trainer 复用的函数：

- `nemo_rl/algorithms/grpo.py::refit_policy_generation`

关键流程：

```python
if colocated_inference or isinstance(policy_generation, MegatronGeneration):
    policy.offload_before_refit()

if colocated_inference or isinstance(policy_generation, MegatronGeneration):
    policy_generation.prepare_for_generation(tags=["weights"])

if colocated_inference:
    futures_train = policy.stream_weights_via_ipc_zmq(...)
    futures_inference = policy_generation.update_weights_via_ipc_zmq()
else:
    futures_train = policy.broadcast_weights_for_collective(...)
    futures_inference = policy_generation.update_weights_from_collective()

if colocated_inference:
    policy.offload_after_refit()

policy_generation.prepare_for_generation(tags=["kv_cache"])
```

代码位置：

- `nemo_rl/algorithms/grpo.py:2003`：`refit_policy_generation`
- `nemo_rl/algorithms/grpo.py:2053`：计算 colocated refit buffer size
- `nemo_rl/algorithms/grpo.py:2074`：policy 侧 `stream_weights_via_ipc_zmq`
- `nemo_rl/algorithms/grpo.py:2077`：generation 侧 `update_weights_via_ipc_zmq`

`grpo_sync.py` 的 TransferQueue 训练路径仍复用这个 refit 函数。也就是说，
`data_plane.enabled=true` 优化的是 rollout/logprob/train 的数据面，不是这篇
discussion 讨论的权重同步数据面。

## discussion 的三阶段 refit 与源码映射



### 1. Policy parameter gather

discussion 里的第一步是 policy worker 从训练并行布局中 gather/export 参数，
让每个需要发送权重的 policy worker 能拿到 generation 侧可加载的权重。

当前源码中，不同 policy backend 的实现不同。

DTensor V1：

- `nemo_rl/models/policy/workers/dtensor_policy_worker.py:1819`
`prepare_refit_info`
- `nemo_rl/models/policy/workers/dtensor_policy_worker.py:1843`
`stream_weights_via_ipc_zmq`

DTensor V2：

- `nemo_rl/models/policy/workers/dtensor_policy_worker_v2.py:1064`
`prepare_refit_info`
- `nemo_rl/models/policy/workers/dtensor_policy_worker_v2.py:1097`
`stream_weights_via_ipc_zmq`

Megatron：

- `nemo_rl/models/policy/workers/megatron_policy_worker.py:1716`
`prepare_refit_info`
- `nemo_rl/models/policy/workers/megatron_policy_worker.py:1826`
`_iter_params_with_optional_kv_scales`
- `nemo_rl/models/policy/workers/megatron_policy_worker.py:1885`
`stream_weights_via_ipc_zmq`

DTensor 路径会把 `DTensor` 转成 full tensor，并 cast 到 policy dtype。Megatron
路径通过 Megatron-Bridge 导出 HF 权重：

```python
base_iter = self.megatron_bridge.export_hf_weights(
    [self.model],
    show_progress=False,
    conversion_tasks=self.refit_conversion_tasks,
)
```

这一步对应 discussion 中仍待继续优化的 policy parameter gather。discussion 结尾
也提到未来会用 Megatron-Bridge 继续优化这一阶段；当前源码里已经可以看到
Megatron 路径大量依赖 `megatron_bridge` 做导出和 conversion task 缓存。

### 2. IPC handle transfer

这是 discussion 里的最大瓶颈，也是当前实现最有工程细节的部分。

当前 colocated vLLM 路径的核心实现：

- policy 侧：`nemo_rl/models/policy/utils.py::stream_weights_via_ipc_zmq_impl`
- vLLM 侧：`nemo_rl/models/generation/vllm/vllm_backend.py::update_weights_via_ipc_zmq`



#### 2.1 原始瓶颈：每个 parameter 一个 IPC handle

discussion 说，早期实现对每个 parameter 都调用一次 CUDA IPC wrap / rebuild。
大 MoE 模型参数项很多，DeepSeek V3 有 9 万多个参数；如果每个参数都触发一次
`rebuild_cuda_tensor`，固定开销会线性放大。

当前源码已经避免了这个问题：policy 侧把多个参数 flatten/pack 到一个大的
`torch.uint8` CUDA buffer 里，每个 bucket 只生成一个 CUDA IPC handle。

关键代码：

```python
buffer[used_bytes : used_bytes + tensor_bytes].data.copy_(
    tensor.data.reshape(-1).view(dtype=torch.uint8),
    non_blocking=True,
)
```

源码位置：

- `nemo_rl/models/policy/utils.py:348`：`calculate_aligned_size`
- `nemo_rl/models/policy/utils.py:361`：`stream_weights_via_ipc_zmq_impl`
- `nemo_rl/models/policy/utils.py:407`：把 tensor bytes copy 到 packed buffer
- `nemo_rl/models/policy/utils.py:452`：发送 `(cuda_ipc_handle, param_names, used_bytes)`



#### 2.2 bucket 化和显存控制

整模型可能大于单卡空闲显存，所以实现按 bucket 传输。

buffer size 来源：

1. 如果配置了 `policy.refit_buffer_size_gb`，直接使用固定 GiB；
2. 否则读取 `NRL_REFIT_BUFFER_MEMORY_RATIO`，默认 `0.3`；
3. 用所有 policy worker 当前 free memory 的最小值乘以 ratio。

相关代码：

- `nemo_rl/algorithms/grpo.py:2053`
- `nemo_rl/models/policy/lm_policy.py:1012`：`get_free_memory_bytes`
- `nemo_rl/models/policy/workers/base_policy_worker.py:70`：worker 侧查询 GPU free memory

`stream_weights_via_ipc_zmq_impl` 里实际把总 buffer size 除以 2，因为它使用
ping-pong double buffering：

```python
buffer_size_bytes = buffer_size_bytes // 2
```

这样做的目的不是减少传输量，而是让发送端可以在等待 receiver ACK 的同时准备
另一个 buffer，降低重复 allocation 和同步等待带来的开销。

#### 2.3 ACK 协议和 buffer 复用安全

当前实现用 ZMQ 做简单的 request/reply 同步。

policy worker：

- 准备一个 packed buffer；
- `torch.cuda.current_stream().synchronize()` 确保 copy 完成；
- 取 CUDA IPC handle；
- 如上一轮还没 ACK，则先 `recv()`；
- 发送 payload；
- 最后发送 `IPCProtocol.COMPLETE`，等待最终 ACK。

vLLM executor：

- `recv_pyobj()` 等待 payload；
- 如果是 `COMPLETE`，执行 post-load processing，然后 ACK；
- 否则 rebuild CUDA tensor；
- 按 `param_names` 和缓存的 `state_dict_info` 解包；
- 调 `self._load_weights(weights)`；
- 删除 view，再 ACK。

vLLM 端有一段注释很关键：`weights` 是指向 IPC shared memory 的 view，虽然
`load_weights()` 通常已经 copy 了数据，但 Python 对 view 的释放不一定立刻发生。
所以代码在 ACK 前显式 `del weight, weights, buffer`，避免 sender 复用 buffer 后
旧 view 读到损坏数据。

源码位置：

- `nemo_rl/models/generation/vllm/vllm_backend.py:387`：`rebuild_cuda_tensor_from_ipc`
- `nemo_rl/models/generation/vllm/vllm_backend.py:392`：用 `state_dict_info[key]` 查 shape/dtype
- `nemo_rl/models/generation/vllm/vllm_backend.py:407`：按 aligned size 推进 offset
- `nemo_rl/models/generation/vllm/vllm_backend.py:413`：`self._load_weights(weights)`
- `nemo_rl/models/generation/vllm/vllm_backend.py:422`：ACK 前删除 IPC views

#### 2.4 metadata 一次性交换与 bucket 内 offset 协议

IPC handle 本身只描述一块 CUDA memory，不能自动表达"这块 memory 里有哪些
原始参数、每个参数是什么 shape/dtype"。NeMo-RL 这里实际上定义了一层很薄的
packed binary protocol。

setup/refit 初始化阶段，policy 侧生成 `state_dict_info`：

```python
{
    param_name: (shape, dtype),
    ...
}
```

driver 调用：

```python
state_dict_info = policy.prepare_refit_info()
policy_generation.prepare_refit_info(state_dict_info)
```

vLLM internal worker 把它缓存为 `self.state_dict_info`。这一步就是训推之间对
参数 metadata 的一次性互通。

每个 bucket 发送时，policy 侧只发送：

```python
(cuda_ipc_handle, param_names, used_bytes)
```

其中 `param_names` 是当前 bucket 内参数的写入顺序，`used_bytes` 是这个 bucket
实际占用的 aligned byte 数。

receiver 收到后先 rebuild 出 packed `uint8` buffer view，然后从 `offset = 0`
开始按 `param_names` 顺序切片：

```python
offset = 0
for key in list_keys:
    shape, dtype = self.state_dict_info[key]
    size_in_bytes = dtype.itemsize * shape.numel()
    weight = (
        buffer[offset : offset + size_in_bytes]
        .view(dtype=dtype)
        .view(shape)
    )
    weights.append((key, weight))
    offset += calculate_aligned_size(size_in_bytes)

assert offset == used_bytes
```

这里的 `offset` **只在单个 bucket 内有效**。每收到一个新的 payload，receiver
都会重新从 `offset = 0` 开始计算。跨 bucket 的全局顺序不靠 offset 延续，而是
靠每个 payload 自带的 `param_names` 表达。

因此这个协议要求三件事严格一致：

- sender 写入 buffer 的参数顺序必须和 payload 里的 `param_names` 顺序一致；
- receiver 缓存的 `state_dict_info[key]` 必须和 sender 实际发送的 tensor
  shape/dtype 一致；
- sender 和 receiver 使用同一个 alignment 规则，目前是 512-byte alignment。

`assert offset == used_bytes` 可以抓住很多 shape/dtype/alignment 不一致的问题。
但它不是完整语义校验：如果两个参数 shape/dtype 完全相同但名字被交换，offset
仍可能对得上，最终却把 A 的值加载到 B 的参数名下。因此 `params_generator`、
`param_names` 和 `state_dict_info` 必须来自同一套稳定的导出逻辑。

#### 2.5 ping-pong buffer 复用

policy 侧不是每个 bucket 都重新分配 CUDA buffer，而是使用两个 staging buffer
交替复用：

```python
buffer_a = allocate_buffer(...)
buffer_b = allocate_buffer(...)
current_buffer = buffer_a
```

当当前 bucket 装不下下一个 tensor 时：

1. sender 发送当前 `current_buffer` 的 IPC handle 和 `param_names`；
2. 切换到另一个 buffer；
3. `used_bytes = 0`，`param_names = []`；
4. 继续 pack 后续参数。

伪代码：

```python
if used_bytes + aligned_size > buffer_size_bytes:
    await_recv = send_buffer_group_overlap(
        current_buffer, param_names, used_bytes, await_recv
    )
    current_buffer = buffer_b if current_buffer is buffer_a else buffer_a
    used_bytes, param_names = 0, []
```

复用安全由 ACK 保证。sender 在发送新 bucket 前，如果上一轮有 pending receive，
会先 `zmq_socket.recv()` 等待 receiver ACK。receiver 只有在 `_load_weights`
完成、CUDA stream 同步、并显式删除指向 IPC buffer 的 tensor views 后才 ACK。

因此 buffer 复用顺序大致是：

1. bucket 1 用 `buffer_a`；
2. bucket 2 用 `buffer_b`；
3. 在 bucket 3 复用 `buffer_a` 之前，必须等 bucket 1 的 ACK；
4. 在 bucket 4 复用 `buffer_b` 之前，必须等 bucket 2 的 ACK。

这也是为什么函数开头会把总 `buffer_size_bytes` 除以 2：配置/计算出来的是两个
ping-pong buffer 的总预算，实际单个 bucket buffer 大小是它的一半。

#### 2.6 单个参数过大时不会自动拆分

当前实现只做 **bucket 级拆分**：多个参数累积到一个 bucket，放不下就 flush
当前 bucket，再用下一个 bucket。它不会把单个 tensor 拆成多个片段传输。

发送侧有显式检查：

```python
aligned_size = calculate_aligned_size(tensor.nbytes)
assert aligned_size <= buffer_size_bytes, (
    f"Parameter {name} too large for buffer: {aligned_size} > {buffer_size_bytes}"
)
```

注意这里的 `buffer_size_bytes` 是已经除以 2 之后的单个 ping-pong buffer 大小。
所以实际约束是：

```text
single_tensor_aligned_size <= effective_refit_buffer_size / 2
```

例如配置：

```yaml
policy:
  refit_buffer_size_gb: 4
```

单个 bucket buffer 实际约 2 GiB。任何一个参数 aligned 后超过 2 GiB，就会触发
assert，而不是被自动拆分。

如果没有显式配置，默认大致是：

```text
single_bucket_size ~= min(policy_worker_free_memory) * NRL_REFIT_BUFFER_MEMORY_RATIO / 2
```

`NRL_REFIT_BUFFER_MEMORY_RATIO` 默认是 `0.3`，因此单个 bucket 约为最小空闲显存
的 15%。这对超大 embedding、lm_head 或某些 MoE 参数布局有潜在风险。若要支持
单 tensor 超过 bucket 的情况，需要扩展协议：sender 端做 tensor 内部分片，
receiver 端按参数名和 chunk offset 写入/加载，这在当前实现中不存在。



### 3. Generation parameter update

discussion 里第三步是 vLLM executor 用 `model.load_weights` 更新本地 shard。
这一步在表格里占比很小，但仍有几个 NeMo-RL 侧适配点。

vLLM backend 的 `_load_weights` 做了三件事：

1. 修正特殊模型的权重名，例如 Gemma3 vision tower；
2. 拆分 policy weights 和 `draft.` 前缀的 draft weights；
3. 如果是 FP8 模型，走 NeMo-RL 的 FP8 load path，否则调用 vLLM model runner
  的 `model.load_weights`。

源码位置：

- `nemo_rl/models/generation/vllm/vllm_backend.py:327`：`_load_weights`
- `nemo_rl/models/generation/vllm/vllm_backend.py:263`：`_load_draft_weights`
- `nemo_rl/models/generation/vllm/vllm_backend.py:168`：FP8 KV cache 后处理

每个 bucket 加载后，完成时还会调用 vLLM 的 `process_weights_after_loading`。
这部分具体行为取决于 vLLM 版本和模型实现，当前仓库只展示了调用点，不包含
vLLM 内部 `model.load_weights` 的实现。

## 三项优化逐项对照



### 优化一：tensor packing 减少 CUDA IPC 固定开销

discussion 中的问题：

- 每个 parameter 都 wrap/rebuild 一次；
- `rebuild_cuda_tensor` 固定开销随 parameter 数线性增长；
- 大 MoE 参数项很多，固定开销被放大。

当前代码实现：

- 用单个 `torch.uint8` CUDA buffer 承载多个参数；
- 每个 bucket 只传一个 IPC handle；
- receiver 端按 `param_names` + cached shape/dtype 切 view；
- 512-byte alignment，避免 offset 和 view 计算错位；
- 支持非 contiguous tensor，用 `reshape(-1)` 而不是 `view(-1)`。

关键文件：

- `nemo_rl/models/policy/utils.py`
- `tests/unit/models/policy/test_utils.py`

测试覆盖点包括：

- CPU tensor 会先放到 CUDA buffer；
- 参数组按 aligned size 计算；
- 非 contiguous tensor 可以被 stream；
- payload 最终以 `IPCProtocol.COMPLETE` 收尾。



### 优化二：绕开 vLLM collective_rpc 的大参数广播

discussion 中的问题：

- vLLM `collective_rpc` 对 TP executor fan-out；
- 每个 executor 调用都带上所有 executor 的 metadata；
- TP 增大时，executor 数量线性增大，单次序列化 metadata 也线性增大，总开销近似二次。

当前代码状态：

```python
result_or_coro = self.llm.collective_rpc(
    "update_weights_via_ipc_zmq",
    args=tuple(),
)
```

源码位置：

- `nemo_rl/models/generation/vllm/vllm_worker.py:928`
- `nemo_rl/models/generation/vllm/vllm_worker_async.py:1400`

注意这里的 `args=tuple()`：大权重和 per-bucket metadata 不再走 Ray RPC 参数。
真正传输发生在每个 vLLM internal worker 的 ZMQ socket 上：

- policy worker 通过 GPU UUID 绑定 `ipc:///tmp/<gpu-uuid>.sock`
- vLLM internal worker 连接同一个 socket
- `collective_rpc` 只触发每个 executor 调用 `update_weights_via_ipc_zmq`

相关代码：

- `nemo_rl/models/policy/workers/base_policy_worker.py:62`：policy worker socket 地址
- `nemo_rl/models/generation/vllm/vllm_backend.py:139`：vLLM worker socket 地址

这就是 discussion 里"每个 executor 只拿自己需要的 metadata/handle"思想在当前
源码中的更彻底实现：大对象直接通过点对点 ZMQ + CUDA IPC 到达目标 executor。

### 优化三：ahead-of-time metadata preparation

discussion 中的问题：

- 原 metadata 包含 dtype、shape、size、offset 等大量对象；
- `torch.Size`、`torch.dtype` 这类非 native Python 类型 cloudpickle 成本高；
- `rebuild_cuda_tensor` 函数对象也不应反复序列化。

当前代码实现：

setup/refit 初始化阶段：

```python
state_dict_info = policy.prepare_refit_info()
policy_generation.prepare_refit_info(state_dict_info)
```

源码位置：

- `nemo_rl/algorithms/grpo.py:1266`
- `nemo_rl/models/policy/lm_policy.py:932`
- `nemo_rl/models/generation/vllm/vllm_generation.py:912`
- `nemo_rl/models/generation/vllm/vllm_backend.py:160`

每次 bucket 传输时只传：

```python
payload = (cuda_ipc_handle, param_names, used_bytes)
```

receiver 用本地缓存的 `state_dict_info` 解包：

```python
shape, dtype = self.state_dict_info[key]
size_in_bytes = dtype.itemsize * shape.numel()
weight = buffer[offset : offset + size_in_bytes].view(dtype=dtype).view(shape)
offset += calculate_aligned_size(size_in_bytes)
```

也就是说，offset 不传输，而是 receiver 本地按顺序重新计算；shape/dtype 不随
每个 bucket 重复传输，而是在 setup 阶段一次性缓存。

## 与 non-colocated / NCCL 路径的区别

discussion 主要讲 colocated vLLM CUDA IPC。当前仓库还有另一套 non-colocated
路径，用 NCCL collective broadcast：

- policy 侧：`broadcast_weights_for_collective`
- vLLM 侧：`update_weights_from_collective`
- 打包工具：`nemo_rl/utils/packed_tensor.py`
- process group：`nemo_rl/distributed/stateless_process_group.py`

这条路径不是 ZMQ/CUDA IPC，而是训练集群和推理集群之间的 NCCL broadcast。

关键实现：

- `nemo_rl/utils/packed_tensor.py:39`：`packed_broadcast_producer`
- `nemo_rl/utils/packed_tensor.py:105`：`packed_broadcast_consumer`
- `nemo_rl/models/generation/vllm/vllm_backend.py:446`：`update_weights_from_collective`

它同样使用 packing 和 metadata cache，但 transport 从 CUDA IPC/ZMQ 换成了 NCCL。

## 新 WeightSynchronizer 抽象

仓库里已经有独立的 `nemo_rl/weight_sync` 包：

- `ipc_weight_synchronizer.py`：colocated vLLM，ZMQ + CUDA IPC
- `http_weight_synchronizer.py`：colocated SGLang，HTTP streaming
- `collective_weight_synchronizer.py`：non-colocated，NCCL collective
- `factory.py`：按 backend 和 colocated 拓扑选择 synchronizer

这个抽象把 refit 生命周期封装得更清楚：

```python
policy.offload_before_refit()
generation.prepare_for_generation(tags=["weights"])
policy.stream_weights_via_ipc_zmq(...)
generation.update_weights_via_ipc_zmq()
policy.offload_after_refit()
generation.prepare_for_generation(tags=["kv_cache"])
```

但从当前 `grpo.py` / `ppo.py` / `distillation.py` 看，主训练路径仍在直接调用
`refit_policy_generation`，还没有完全切到 `WeightSynchronizer`。

## 当前源码相对 discussion 的演进

discussion 描述的是一次优化过程，当前代码体现了这些优化，并在工程上进一步
收敛成以下形态：

1. **数据面从 Ray RPC 参数迁出**
  - 大 tensor 和 IPC handle metadata 不通过 `collective_rpc` 参数传递；
  - `collective_rpc` 只触发 executor 本地执行接收循环。
2. **传输协议更显式**
  - ZMQ payload 为 `(ipc_handle, param_names, used_bytes)`；
  - `COMPLETE` / `ACK` 协议保证 buffer 复用安全。
3. **metadata 生命周期更清楚**
  - `prepare_refit_info` 在 setup 阶段缓存 shape/dtype；
  - 每次 refit 只传 param name list；
  - offset 本地计算。
4. **显存压力可配置**
  - `policy.refit_buffer_size_gb` 固定 bucket；
  - `NRL_REFIT_BUFFER_MEMORY_RATIO` 动态按 free memory 选 bucket；
  - ping-pong double buffer 降低 allocation 和等待成本。
5. **后端适配更多**
  - DTensor V1/V2；
  - Megatron-Bridge export；
  - FP8 KV cache scales；
  - draft / Eagle weights；
  - SGLang HTTP refit；
  - non-colocated NCCL refit；
  - Megatron generation reshard / NVSHMEM path。



## 还需要 vLLM 源码才能继续确认的点

当前仓库能完整分析 NeMo-RL 侧如何触发 vLLM、如何传输 handle、如何调用
`model.load_weights`。但以下细节属于 vLLM 内部，当前本地仓库没有对应源码：

1. `RayDistributedExecutor.collective_rpc` 的具体 fan-out 和参数序列化路径；
2. 各模型 `model.load_weights` 如何筛选当前 TP shard 所需权重；
3. `process_weights_after_loading` 对不同模型、MoE、FP8 的具体开销；
4. vLLM executor worker 对 Ray actor / internal worker 的进程拓扑实现。

如果要把这份文档扩展成"NeMo-RL + vLLM 双侧源码级分析"，需要提供本地 vLLM
源码路径，重点看：

- `vllm/executor/ray_distributed_executor.py`
- `vllm/model_executor/model_loader/`
- `vllm/model_executor/models/*`
- `vllm/model_executor/model_loader/utils.py`



## 源码索引

NeMo-RL refit orchestration：

- `nemo_rl/algorithms/grpo.py::refit_policy_generation`
- `nemo_rl/algorithms/grpo_sync.py::grpo_train_sync`
- `nemo_rl/weight_sync/*`

Policy side：

- `nemo_rl/models/policy/lm_policy.py`
- `nemo_rl/models/policy/utils.py`
- `nemo_rl/models/policy/workers/base_policy_worker.py`
- `nemo_rl/models/policy/workers/dtensor_policy_worker.py`
- `nemo_rl/models/policy/workers/dtensor_policy_worker_v2.py`
- `nemo_rl/models/policy/workers/megatron_policy_worker.py`

vLLM generation side：

- `nemo_rl/models/generation/vllm/vllm_generation.py`
- `nemo_rl/models/generation/vllm/vllm_worker.py`
- `nemo_rl/models/generation/vllm/vllm_worker_async.py`
- `nemo_rl/models/generation/vllm/vllm_backend.py`

Non-colocated collective path：

- `nemo_rl/utils/packed_tensor.py`
- `nemo_rl/distributed/stateless_process_group.py`

Tests：

- `tests/unit/models/policy/test_utils.py`
- `tests/unit/models/generation/test_vllm_generation.py`
- `tests/unit/models/generation/test_vllm_backend.py`
- `tests/unit/weight_sync/test_weight_synchronizer.py`
