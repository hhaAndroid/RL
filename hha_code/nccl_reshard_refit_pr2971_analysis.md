# PR #2971 NCCL Reshard Refit 原理分析

本文记录对 NVIDIA-NeMo/RL PR #2971 的阅读结论：
<https://github.com/NVIDIA-NeMo/RL/pull/2971>

PR 标题是 `feat: NCCL-Reshard refit merge PR (final)`。它引入实验功能
`policy.nccl_reshard_refit=true`，目标是优化 **non-colocated Megatron training
backend -> vLLM generation backend** 的权重同步。

本文刻意忽略 PP 场景，只分析 **无 PP** 下的核心原理。PP 只是把同样逻辑按
pipeline stage 拆成多个 communicator 和多个 stream，并不改变核心问题。

## 1. 这个 PR 解决什么问题

旧的 non-colocated vLLM refit 路径大致是：

1. 训练侧 policy worker 从 Megatron 并行布局导出 HF 风格权重；
2. 某些训练 rank 会 materialize 或构造完整参数；
3. 通过 packed broadcast / NCCL broadcast 把 full parameter payload 发到推理侧；
4. vLLM generation rank 收到 full 或接近 full 的 tensor 后，用 `load_weights`
   取自己需要的 shard。

问题不是简单的"网络慢"，而是通信模式浪费：

- 训练 rank 可能要 all-gather / materialize full tensor；
- 推理 rank 可能收到远超自己 shard 所需的 bytes；
- 即使用 RDMA / IB / NVLink，发送不需要的 bytes 仍然浪费带宽；
- full tensor staging 还增加峰值显存。

PR #2971 的目标是把 bulk 权重从：

```text
full tensor broadcast
```

改成：

```text
source shard -> destination shard
```

也就是训练侧每个 rank 只发送自己的 local shard，推理侧每个 rank 只接收自己
vLLM 参数布局所需的 local shard。

## 2. 当前支持范围

根据 PR 文档 `docs/design-docs/nccl-reshard-refit.md`，当前限制是：

- 只支持 non-colocated；
- 只支持 Megatron training backend；
- 只支持 vLLM generation backend；
- DTensor training backend 不支持；
- SGLang / TRTLLM 不支持；
- Megatron ETP 要求为 1；
- 不支持一些复杂 PP layout / virtual PP；
- train / generation precision 必须匹配：
  - BF16 train -> BF16 generation；
  - FP8 train -> FP8 generation；
  - BF16 train -> FP8 generation 不支持；
- 支持 vLLM expert parallel，但按 NeMo-RL 约定
  `expert_parallel_size == tensor_parallel_size`。

启用方式：

```bash
uv run ./examples/run_grpo.py \
  --config <your_config>.yaml \
  policy.generation.colocated.enabled=false \
  +policy.nccl_reshard_refit=true
```

注意：这是 PR 上的新功能，本地当前 checkout 不一定已经包含这些文件。

## 3. 双路径设计：bulk path + misc path

PR 没有把所有参数都做 reshard，而是分成两类。

### 3.1 Bulk path

bulk path 包括 FFN projection weights：

- `gate_proj.weight`
- `up_proj.weight`
- `down_proj.weight`

覆盖 dense MLP 和 MoE experts。

原因是这些权重是大模型 refit payload 的主体。PR 文档里说，MoE FFN 层通常占
模型权重的 97%-98%。所以先优化这部分能拿到大部分收益，同时避免把所有模型
参数映射逻辑一次性做得过复杂。

bulk path 走：

```text
xferdtensor + NCCL communicator
```

也就是真正的 shard-to-shard reshard。

### 3.2 Misc path

misc path 包括其他参数，例如：

- embedding；
- attention projections；
- layernorm；
- MoE router；
- `lm_head`；
- FP8 `_scale_inv`；
- FP8 KV-cache scales。

这些仍然走传统 packed broadcast，也就是复用 `packed_tensor.py` 的逻辑。

所以这个 PR 不是 100% 消除 broadcast，而是把最大头的 FFN bulk 参数改成 reshard。

## 4. 无 PP 场景下的 setup 流程

无 PP 时，可以认为只有一个 bulk communicator：

```text
group = all training ranks + all generation ranks
```

setup 阶段由新的 `NcclReshardWeightSynchronizer.init_communicator()` 负责，核心分
三步。

### 4.1 初始化 conventional collective

仍然创建原有的 `model_update_group`。

这个 group 不用于 bulk path，而是用于 misc path 的 packed broadcast。

### 4.2 初始化 NCCL reshard communicator

创建 bulk path 专用 NCCL communicator。

无 PP 时就是一个 communicator：

```text
[train rank 0, train rank 1, ..., gen rank 0, gen rank 1, ...]
```

这个 communicator 用来让训练侧和推理侧同时调用 `xferdtensor`。

### 4.3 交换 reshard metadata

训练侧构造 `nccl_reshard_refit_info`，发送给推理侧。

metadata 以 **HF parameter name** 为统一命名空间。这样可以把 Megatron 本地参数
布局和 vLLM 本地参数布局解耦。

每个 bulk 参数的 metadata 大致包含：

```python
{
    "name": hf_param_name,
    "global_shape": full_tensor_shape,
    "dtype": dtype,
    "src_mesh_info": training_mesh,
    "src_placements": training_placements,
    "dst_mesh_info": generation_mesh,
    "dst_placements": generation_placements,
}
```

对于 MoE expert 参数，metadata 会把 per-expert 权重按 HF 约定 group 成一个
形如：

```text
...experts.gate_proj.weight
...experts.up_proj.weight
...experts.down_proj.weight
```

的 grouped entry，global shape 类似：

```text
[num_experts, out_dim, in_dim]
```

## 5. Mesh / placements 表达了什么

这个 PR 的关键是把训练侧和推理侧的布局都抽象成：

```text
global tensor + mesh + placements
```

可以类比 PyTorch DTensor 的语义：

```python
DTensor(global_shape, device_mesh, placements)
```

但实现里不一定真的持有 PyTorch DTensor；它会用 `DTensorRef` 表示：

```text
我本地只有 local shard，但我知道它属于哪个 global tensor。
```

例如一个 dense FFN `up_proj.weight`，global shape 是：

```text
[intermediate_size, hidden_size]
```

训练侧可能按 Megatron TP 切了 dim 0：

```text
src_placements = [Shard(0)]
```

推理侧 vLLM TP 也可能按 dim 0 切，但 TP size 不同：

```text
dst_placements = [Shard(0)]
```

如果 source TP=2，destination TP=4，那么每个 destination shard 可能只需要某个
source shard 的一部分。

`xferdtensor` 的工作就是根据：

```text
global_shape
src mesh + src placement
dst mesh + dst placement
```

计算 source shard 和 destination shard 的 overlap，然后只移动 overlap bytes。

## 6. 无 PP 场景下的 refit 流程

每次训练后需要同步权重时，新的 synchronizer 会让训练侧和推理侧同时进入
`nccl_reshard_refit()`。

### 6.1 训练侧发送

训练侧按照 metadata 顺序遍历 bulk 参数。

对每个 HF 参数名：

1. 用 `hf_to_local_param_map` 找到这个参数在 Megatron 本地模型里的 tensor；
2. 如果是 grouped MoE expert，先通过 `pre` hook 把本 rank 的 expert views stack
   成一个本地 tensor；
3. 用 `DTensorRef(local_tensor, global_shape)` 包起来；
4. 调用：

```python
xferdtensor(
    src_tensor,
    src_mesh_info,
    src_placements,
    None,
    dst_mesh_info,
    dst_placements,
    group,
    stream,
)
```

训练侧传 `src_tensor`，destination 传 `None`。

### 6.2 推理侧接收

推理侧也按照同一 metadata 顺序遍历 bulk 参数。

对每个 HF 参数名：

1. 用 `hf_to_local_param_map` 找到这个参数应该写入 vLLM 哪个本地参数；
2. 如果是 vLLM fused tensor 的一部分，例如：
   - dense `gate_proj` / `up_proj` fused 成 `gate_up_proj`；
   - MoE `gate_proj` / `up_proj` fused 成 `w13_weight`；
   则 `pre` hook 先申请一个临时 receive buffer；
3. 用 `DTensorRef(recv_buffer_or_param, global_shape)` 作为 destination；
4. 调用：

```python
xferdtensor(
    None,
    src_mesh_info,
    src_placements,
    dst_tensor,
    dst_mesh_info,
    dst_placements,
    group,
    stream,
)
```

推理侧 source 传 `None`，destination 传目标 tensor。

5. 如果用了临时 receive buffer，`post` hook 把收到的 shard copy 回 vLLM fused
   parameter 的正确 slice。

### 6.3 双方顺序必须一致

所有 rank 必须以相同顺序调用 `xferdtensor`。这是 collective / p2p 调度的基本
要求。PR 文档也强调，训练侧和 generation 侧都 walk 同一份 metadata。

无 PP 场景下可以理解为：

```text
for param in ordered_bulk_params:
    train ranks: call xferdtensor(send)
    gen ranks:   call xferdtensor(recv)
```

如果顺序不一致，就可能发生 communicator mismatch、deadlock 或错误写入。

## 7. 两端如何通过 xferdtensor 协同通信

可以把 bulk path 理解成：训练侧和推理侧都按照同一份 metadata 进入同一个
layout transform 协议。两端不是完全运行相同参数的函数调用，但它们运行的是
同一个调用序列。

训练侧对每个参数调用：

```python
xferdtensor(
    src_tensor,
    src_mesh_info,
    src_placements,
    None,
    dst_mesh_info,
    dst_placements,
    group,
    stream,
)
```

推理侧对同一个参数调用：

```python
xferdtensor(
    None,
    src_mesh_info,
    src_placements,
    dst_tensor,
    dst_mesh_info,
    dst_placements,
    group,
    stream,
)
```

也就是说：

- source 侧提供 `src_tensor`，destination 侧传 `None`；
- destination 侧提供 `dst_tensor`，source 侧传 `None`；
- 两边使用相同的 `src_mesh_info`、`src_placements`、`dst_mesh_info`、
  `dst_placements`；
- 两边必须以相同参数顺序调用；
- 通信所需的 send/recv、p2p、broadcast、reshard 都由 `xferdtensor` 内部完成。

外层代码只描述：

```text
把这个 global tensor 从 source layout 转成 destination layout
```

内部实际做的是：

```text
global layout analysis
-> source local shard range 计算
-> destination local shard range 计算
-> source/destination overlap 计算
-> send/recv routing
-> device-to-device transfer
-> destination local slice 写入
```

所以它不是：

```text
xferdtensor 先做预处理，然后再 broadcast
```

而是：

```text
xferdtensor 本身就是 bulk 参数的数据传输动作
```

PR 中保留的 packed broadcast 只用于 misc 参数。一次 refit 更准确地表示为：

```text
bulk FFN params:
  train local shard --xferdtensor/NCCL reshard--> vLLM local shard

misc params:
  train packed misc tensor --packed_broadcast--> vLLM load_weights
```

这也是它和旧 `packed_broadcast` 的区别：

- `packed_broadcast`：外层已经决定"全量广播这一大块 bytes"；
- `xferdtensor`：外层只描述 source/destination tensor layout，内部自动决定
  哪些 bytes 应该从哪个 source rank 传到哪个 destination rank。

可以把它理解成一个 **DTensor layout transform runtime**：两端同时进入同一个
transform，库内部完成必要通信。

## 8. xferdtensor 做了什么

PR 文档里把 `xferdtensor()` 定义成统一入口：

```python
xferdtensor(
    src_tensor,
    src_mesh,
    src_placement,
    dst_tensor,
    dst_mesh,
    dst_placement,
    process_group,
    stream=None,
)
```

它有两个主要实现：

### 8.1 Core NCCL reshard

如果环境里有 `nccl.m2n.reshard`，就走底层 NCCL / nccl4py wrapper 的 native
reshard。

它把 local shard、mesh rank grid、placements 交给 NCCL 库，由库执行跨 mesh
redistribution。

### 8.2 Python fallback

如果 `nccl.m2n` 不可用，就走 `xferdtensor_python_impl`。

文档说 fallback 会：

1. 计算 source shard 和 destination shard 的精确 overlap；
2. 对每个 destination region 只移动一次；
3. 用 batched point-to-point 传输；
4. 对 replica groups 用 cached split communicator broadcast。

这仍然比 full broadcast 更合理，因为它按 overlap 传目标 shard，而不是广播 full
tensor 后让每个 rank 丢掉大部分数据。

### 8.3 golden implementation

还有 `xferdtensor_golden`，用于调试。它会 broadcast full tensor，然后 destination
丢弃不用部分。它保证功能正确，但不是性能路径。

## 9. vLLM fused 参数怎么处理

这个 PR 的难点之一是 vLLM 参数布局不一定和 HF 名一一对应。

例如 dense gated MLP：

HF 里可能是：

```text
...mlp.gate_proj.weight
...mlp.up_proj.weight
```

vLLM 里可能 fused 成：

```text
...mlp.gate_up_proj.weight
```

MoE 里也类似：

```text
gate_proj + up_proj -> w13_weight
down_proj           -> w2_weight
```

PR 在 vLLM backend 里构建 `hf_to_local_param_map`：

```text
HF param name -> LocalParamSpec(base, pre, post)
```

其中：

- `base` 是 vLLM 本地参数；
- `pre` 可以申请临时 receive buffer；
- `post` 可以把 receive buffer copy 回 fused tensor 的某个 slice。

这意味着 reshard 本身只关心"HF global tensor 的目标 shard"，不需要知道 vLLM
内部是否 fused。fused layout 由 generation backend 的 mapping 层处理。

## 10. 为什么仍保留 misc packed broadcast

因为 bulk FFN 已经覆盖绝大多数 bytes，剩下参数收益相对小，但 backend-specific
mapping 很多。

如果强行把 attention、embedding、lm_head、router、scale 全部做 reshard，需要
处理更多模型结构和命名差异。PR 选择先只把最大流量路径做好。

这不是理论限制，而是工程范围选择。

## 11. 通用性边界：通用 reshard 内核 + backend-specific mapping

这个 PR 的方案不是完全通用的"任意训练引擎到任意推理引擎自动 reshard"。更准确
地说，它分成三层：

```text
通用的 reshard 传输内核
+ 半通用的 mesh / metadata 描述
+ backend-specific 的 HF name -> local tensor mapping
```

### 11.1 比较通用的部分：xferdtensor

`xferdtensor` 这一层相对通用。只要调用方能把一个 tensor 描述成：

```text
global_shape
src_mesh + src_placements
dst_mesh + dst_placements
src local shard / dst local shard
```

它就可以计算 source/destination overlap，并完成 shard-to-shard transfer。

因此这类布局变化理论上都属于传输内核可处理的问题：

```text
TP2 -> TP4
TP4 -> TP2
EP4 -> EP8
Shard(0) -> Shard(1)
Replicate -> Shard
Shard -> Replicate
```

这一层可以理解为一个 DTensor layout transform runtime。

### 11.2 半通用部分：metadata / mesh / placements

`nccl_reshard_utils.py` 中的 metadata 构建是半通用的。它试图用 backend-agnostic
的字段描述参数：

```python
{
    "name": hf_param_name,
    "global_shape": full_tensor_shape,
    "dtype": dtype,
    "src_mesh_info": training_mesh,
    "src_placements": training_placements,
    "dst_mesh_info": generation_mesh,
    "dst_placements": generation_placements,
}
```

统一使用 HF parameter name 是这个设计的 glue：训练 backend 和推理 backend 都
围绕同一个 HF 名称空间建立本地 tensor 映射。

但它当前只把 FFN bulk 参数纳入 reshard：

```text
gate_proj.weight
up_proj.weight
down_proj.weight
```

attention、embedding、lm_head、router、norm、scale 等仍归入 misc path，走 packed
broadcast。因此"哪些参数进入 bulk path"本身仍是策略性 hardcode。

### 11.3 backend-specific 部分：HF name 到本地参数的映射

真正不通用的是 `build_hf_to_local_param_map` 这一层。它必须知道 backend 的本地
参数布局。

以 vLLM generation side 为例，HF 参数名和 vLLM 参数存储经常不是一一对应：

```text
HF gate_proj + up_proj       -> vLLM gate_up_proj
HF MoE gate_proj + up_proj   -> vLLM w13_weight
HF MoE down_proj             -> vLLM w2_weight
```

所以 mapping 需要处理：

- grouped MoE expert params；
- dense MLP 和 MoE MLP；
- `gate_proj` / `up_proj` / `down_proj`；
- vLLM fused `gate_up_proj`；
- vLLM grouped expert `w13_weight` / `w2_weight`；
- gate/up 在 `w13` 里的存储顺序；
- FlashInfer CUTLASS backend 的 `[up; gate]` 和标准 `[gate; up]` 差异；
- 对 `FLASHINFER_TRTLLM` 这类当前无法复现 layout 的 backend 报不支持；
- HF prefix 和 vLLM prefix 不一致时，用 layer-relative suffix 做匹配。

这些逻辑不是 tensor reshard 内核能自动推断的，必须由 backend adapter 明确编码。

### 11.4 扩展新 backend 需要做什么

PR 文档也基本把扩展点收敛到：

```text
build_hf_to_local_param_map
```

对于新的 generation backend，要告诉框架：

```text
这个 HF 参数名对应 backend 里的哪个 local tensor？
如果 backend 使用 fused tensor，它应该写入哪个 slice？
是否需要 pre hook 分配临时 receive buffer？
是否需要 post hook copy 回 fused storage？
```

对于新的 training backend，还要额外能生成 HF 命名的 metadata：

```text
HF name
global shape
dtype
training mesh
training placements
```

也就是说，通信核心可以复用，但每个 backend 的参数布局仍需要显式适配。

### 11.5 对通用性的判断

这个 PR 的通用性边界可以总结为：

```text
xferdtensor: 通用
mesh/placement metadata: 较通用
哪些参数走 bulk: 当前 hardcode 到 FFN gate/up/down
HF name -> Megatron local param: backend-specific
HF name -> vLLM local/fused param slice: backend-specific，且包含不少 layout hardcode
```

因此它是一个有扩展性的架构，但当前实现不是"任意模型/任意 backend 自动 reshard"。
它当前主要覆盖：

```text
Megatron training -> vLLM generation
FFN / MoE bulk weights
```

新增 backend、支持更多参数类型、支持更多 fused layout，仍然需要写明确的
mapping 和 layout 处理逻辑。

## 12. 关于 colocated 的疑问

用户提出的疑问：

> 为什么只能用于非共卡？共卡也有这个问题。非共卡的传输瓶颈可以通过 RDMA
> 缓解，广播慢只是实现方式问题。

这个疑问是合理的。

更准确的理解应该是：

```text
reshard 的价值不是只解决跨节点传输慢，
而是解决 layout mismatch 导致的 full materialization 和冗余 bytes。
```

这个问题 colocated 也存在：

- training side 仍可能需要从 Megatron/DTensor layout 导出 full/HF tensor；
- vLLM 只需要自己的 TP/EP shard；
- 中间 full tensor / staging buffer 会带来额外显存和 copy；
- 对大 MoE，单机 NVLink 或 CUDA IPC 并不能消除"传了不需要 bytes"的问题。

所以，"non-colocated 才需要 reshard"并不严谨。更合理的说法是：

```text
PR #2971 的实现先覆盖 non-colocated，因为它天然有两套同时驻留的 train/gen
rank，可以直接建立跨组 NCCL communicator。
```

colocated 当前路径是另一种生命周期：

```text
policy/vLLM 共用 GPU
policy offload optimizer
vLLM wake/sleep
policy pack CUDA IPC buffer
vLLM rebuild IPC view + load_weights
```

要让 colocated 也支持 reshard，可能需要两种路线之一。

### 12.1 路线 A：IPC xferdtensor

保留 colocated 的 CUDA IPC transport，但不再 pack full tensor。

思路：

1. 根据 src/dst mesh 和 placements 计算 overlap；
2. policy 侧只把目标 vLLM rank 需要的 overlap slice pack 到 IPC buffer；
3. payload 携带 HF name、目标 slice 或 chunk metadata；
4. vLLM 侧用 `hf_to_local_param_map` 的 pre/post hook 写入 fused param slice。

这相当于把 `xferdtensor` 的 transport 从 NCCL 换成 IPC。

优点：

- 更贴合 colocated 现有 ZMQ + CUDA IPC 生命周期；
- 不一定要求 train/gen ranks 同时建立 NCCL group；
- 可以避免 full tensor staging。

难点：

- 需要新增 overlap slicing 协议；
- payload metadata 更复杂；
- 要保证 vLLM fused param slice 写入安全；
- 要处理同 GPU actor 的 stream / event / lifetime。

### 12.2 路线 B：colocated 也建 NCCL group

让 policy actor 和 vLLM actor 即使共卡也同时进入 NCCL group，直接复用
PR #2971 的 `xferdtensor`。

优点：

- 可以最大化复用 PR #2971 的 mesh/placement/metadata 逻辑；
- 原理上清楚。

难点：

- colocated 原本是分时复用显存，source policy shard 和 destination vLLM param
  同时活跃会增加峰值显存；
- vLLM sleep/wake、KV cache、CUDA graph、memory occupation 生命周期需要重新协调；
- 同一物理 GPU 上两个 actor / CUDA context 参与 collective 的稳定性和收益需要验证；
- 如果 source/destination 在同 GPU，NCCL 未必比直接 device copy / IPC copy 更合适。

因此 PR 不支持 colocated 更像是工程 scope 和生命周期复杂度选择，而不是原理上
colocated 不需要。

## 13. 我对 PR #2971 的一句话理解

PR #2971 把 non-colocated Megatron -> vLLM 的 FFN bulk 权重同步，从：

```text
导出 full/HF tensor -> packed broadcast -> vLLM load shard
```

改成：

```text
用 HF name 统一描述 global tensor
训练侧 local shard + src mesh/placement
推理侧 local param/slice + dst mesh/placement
xferdtensor 只传 source/destination shard overlap
```

这就是它的核心。

## 14. 如果安装了 NCCL nccl4py / m2n 后，同步流程如何变化

这里容易混淆三层东西：

```text
PyTorch NCCL backend
  torch.distributed / ProcessGroupNCCL 使用的 NCCL。

NCCL shared library
  底层 libnccl.so.2。

NCCL Python binding / nccl4py
  Python 里 import nccl，PR 需要的是 from nccl.m2n import reshard。
```

PR #2971 的 `xferdtensor.py` 检查的是：

```python
try:
    from nccl.m2n import reshard as _reshard
except ImportError:
    _reshard = None
```

所以，"装了 NCCL"不等于一定能走 native reshard。必须能成功：

```bash
python -c "from nccl.m2n import reshard; print(reshard)"
```

如果这个 import 失败，`xferdtensor()` 会继续走 Python fallback：

```text
xferdtensor_python_impl
  Python 计算 source/destination overlap
  nccl.core send/recv/allgather/broadcast 执行通信
```

如果这个 import 成功，权重同步主流程不变，但 `xferdtensor()` 内部会切到 native
路径：

```text
Megatron train rank
  本地持有 Megatron TP/EP local shard
  构造 DTensorRef(local_shard, global_shape)

vLLM generation rank
  本地持有 vLLM 目标 param 或临时 buffer
  构造 DTensorRef(local_dst_buffer, global_shape)

双方所有相关 rank
  按完全一致的参数顺序进入 xferdtensor()
  传入 src_mesh / src_placement / dst_mesh / dst_placement
  传入同一个跨训练-推理组的 nccl communicator

xferdtensor()
  如果 nccl.m2n.reshard 可用，调用 native _reshard
  否则调用 xferdtensor_python_impl
```

native 路径实际调用形态是：

```python
_reshard(
    src_local,
    dst_local,
    process_group.nccl_communicator,
    src_mesh=src_mesh.mesh.tolist(),
    src_placements=src_placement,
    dst_mesh=dst_mesh.mesh.tolist(),
    dst_placements=dst_placement,
    stream=int(stream.cuda_stream),
)
```

其中：

- 训练侧 rank 传 `src_local`，通常 `dst_local=None`；
- 推理侧 rank 传 `dst_local`，通常 `src_local=None`；
- 如果某个 rank 同时属于 source/destination，理论上可以两边都有；
- 所有 rank 都必须以相同顺序调用，因为底层是 collective / P2P 调度；
- `stream` 来自 PyTorch CUDA stream，说明它和 torch tensor / torch stream 是同进程协作的。

换句话说，安装 `nccl.m2n.reshard` 后，不是上层同步代码改成另一个流程，而是同一个
`xferdtensor()` 入口从 Python 计划器切换成 native 计划器：

```text
未安装 nccl.m2n.reshard:

  NeMo metadata
    -> xferdtensor()
    -> Python overlap planner
    -> nccl.core P2P / allgather / broadcast
    -> vLLM local param

安装 nccl.m2n.reshard:

  NeMo metadata
    -> xferdtensor()
    -> nccl.m2n.reshard native op
    -> vLLM local param
```

这也解释了它为什么必须和 PyTorch 一起工作：

- source tensor / destination tensor 都是 torch CUDA tensor；
- stream 是 torch CUDA stream；
- 显存生命周期仍由 PyTorch caching allocator 管；
- `nccl4py` / `nccl.m2n` 只是拿这些 tensor 的 device buffer 做 NCCL 通信。

真正需要注意的不是 Python 包名冲突，而是同一进程里底层 `libnccl.so.2` 的一致性。
`nccl4py` 可以和 torch 同时 import，也应该和 torch 同时使用；风险在于 PyTorch
加载了一套 NCCL，而 `nccl4py` 编译或运行时绑定了另一套不兼容的 NCCL。

建议安装后在同一个 Python 进程里检查：

```bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("torch nccl:", torch.cuda.nccl.version())

import nccl
print("nccl package:", nccl)

try:
    from nccl.core.communicator import Communicator
    print("nccl.core ok")
except Exception as e:
    print("nccl.core failed:", repr(e))

try:
    from nccl.m2n import reshard
    print("nccl.m2n.reshard ok:", reshard)
except Exception as e:
    print("nccl.m2n.reshard failed:", repr(e))

print("loaded libnccl:")
for line in open("/proc/self/maps"):
    if "libnccl" in line:
        print(line.strip())
PY
```

判断标准：

- `torch` import 成功；
- `nccl.core` import 成功；
- `nccl.m2n.reshard` import 成功；
- `/proc/self/maps` 里加载的 `libnccl.so.2` 路径合理，不出现明显多套版本混用；
- 跑 NeMo 时日志里应看到 `xferdtensor` 选择 `real nccl.m2n.reshard`，而不是
  `xferdtensor_python (exact-transfer)`。

因此安装路径可以这样理解：

```text
安装 nccl4py / nccl.m2n
  不是替代 torch
  不是让 torch 不用 NCCL
  而是给 NeMo 的 xferdtensor 增加一个 native reshard backend
```

上层 Megatron -> vLLM 的 reshard refit 协议、metadata、参数顺序、vLLM fused
param mapping 都不变；变化的是 bulk FFN 参数进入 `xferdtensor()` 后，由谁来完成
overlap 计算和 NCCL 调度。

## 15. 没有 native nccl.m2n.reshard 时，Python fallback 如何实现

这里的"没有安装 NCCL"需要更精确一点：

```text
没有 nccl.m2n.reshard
  可以走 xferdtensor_python_impl。

完全没有 nccl Python binding / nccl.core
  fallback 也跑不了，因为它仍然要用 nccl.core communicator 做通信。
```

也就是说，fallback 的含义是：

```text
没有 native reshard op
  Python 自己计算 reshard plan
  但实际传输仍然通过 nccl.core 的 send/recv/allgather/broadcast 完成
```

入口在 `xferdtensor.py`：

```python
if not use_golden and (use_python or _reshard is None):
    return xferdtensor_python_impl(...)
```

### 15.1 fallback 的核心目标

它要完成的事情和 native `nccl.m2n.reshard` 一样：

```text
source layout:
  global tensor 被 src_mesh + src_placement 切成若干 source local shard

destination layout:
  同一个 global tensor 要按 dst_mesh + dst_placement 写入 destination local shard

fallback:
  只传 source shard 和 destination shard 的 overlap
  不 materialize global full tensor
```

所以它不是退回到 full broadcast。它仍然是 exact-transfer reshard，只是计划和调度由
Python 完成。

### 15.2 第一步：把每个 rank 映射成 global tensor region

fallback 先从 `DTensorRef` 拿到：

```text
global_shape
device
dtype
```

然后分别对 source 和 destination 计算：

```text
rank -> global region
```

例如一个二维矩阵按列切分，TP=2 时可能是：

```text
src rank 0 -> columns [0, 4096)
src rank 1 -> columns [4096, 8192)
```

如果 destination TP=4，则是：

```text
dst rank 0 -> columns [0, 2048)
dst rank 1 -> columns [2048, 4096)
dst rank 2 -> columns [4096, 6144)
dst rank 3 -> columns [6144, 8192)
```

源码里对应的是：

```text
_rank_regions()
  -> _compute_shard_slices()
```

这里实现的是 DTensor 的 `Shard` / `Replicate` 语义。对于不整除的维度，它按
`torch.chunk` 风格计算 chunk，而不是简单平均切分；如果多个 mesh 维度 shard
同一个 tensor 维度，则按 placement 顺序做 sequential sharding。

这一步之后，fallback 已经知道每个 rank 拥有或者需要 global tensor 的哪一块。

### 15.3 第二步：destination replica group 去重

如果 destination 有 `Replicate` 维度，多个 destination rank 可能需要完全相同的
local shard。fallback 不会让 source 给每个 replica 都发一遍。

它会先按 destination region 分组：

```text
dst region A -> [dst rank 0, dst rank 4, dst rank 8]
dst region B -> [dst rank 1, dst rank 5, dst rank 9]
```

然后每组挑一个 representative：

```text
dst region A -> representative rank 0
dst region B -> representative rank 1
```

对应源码是：

```text
_destination_groups()
```

之后 source 只需要把数据发给 representative。representative 拿到完整 destination
local shard 后，再在 replica group 内部 broadcast / allgather 给其他 replica。

### 15.4 第三步：计算 source / destination overlap 传输计划

fallback 会遍历：

```text
每个 destination region
每个 source region
```

计算它们的交集：

```text
overlap = intersect(src_region, dst_region)
```

只要 overlap 非空，就生成一条传输：

```text
(source_rank, destination_representative_rank, overlap_region)
```

如果 source 侧也有 replicate，多个 source rank 持有同一块 region，fallback 会去重。
如果 destination representative 自己也持有这个 source region，就优先本地 copy；
否则选 source replica group 里的一个 holder 发送。

对应源码是：

```text
_build_exact_plan()
```

计划生成后会排序：

```text
transfers.sort(key=(source, destination, overlap))
```

这个排序很重要。所有 rank 都运行同一份 Python 计划，必须得到同样的通信顺序，
否则同一对 peer 之间多条 send/recv 的匹配顺序可能错。

### 15.5 第四步：每个 rank staging 自己要做的 send / recv / local copy

每个 rank 根据全局 `transfers` 计划，只挑出和自己有关的动作：

```text
如果 rank 是 source:
  从 src_local 里切出 overlap 对应的 local view
  如果 view 不连续，就 contiguous() 成临时 send buffer
  加入 sends

如果 rank 是 destination representative:
  从 dst_local 里切出 overlap 对应的 local view
  如果 view 连续，直接 recv 到目标 view
  如果 view 不连续，先 recv 到 staging buffer，再 copy 回目标 view
  加入 receives

如果 source == destination representative:
  不走通信，直接 local copy
```

对应源码是：

```text
_stage_rank_operations()
_local_slices()
```

这里可以看到 fallback 的显存策略：

- 不分配 global full tensor；
- 只在 source view 不连续时分配 send staging；
- 只在 destination view 不连续时分配 receive staging；
- staging 大小是 overlap 或 local shard 级别，不是 global tensor 级别。

### 15.6 第五步：用 nccl.core 执行 P2P

实际通信由 `nccl.core` 完成，不是 PyTorch `dist.send/recv`。

fallback 会把本 rank 的所有 send/recv 放进一个 NCCL group：

```text
nccl_core.group_start()
  communicator.send(...)
  communicator.recv(...)
nccl_core.group_end()
```

对应源码是：

```text
_exchange_exact_overlaps()
```

这些通信都挂在传入的 CUDA stream 上：

```text
stream=int(stream.cuda_stream)
```

并且在发送/接收 buffer 上调用 `record_stream()`，避免 PyTorch caching allocator
过早复用还在被 nccl4py 使用的显存。

### 15.7 第六步：destination replica 内部 fan-out

P2P 完成后，每个 destination region 的 representative 已经拥有完整 local shard。
如果这个 destination region 有多个 replica，fallback 会在 replica group 内部同步。

generic v1 路径是：

```text
representative -> replica group broadcast
```

对应源码是：

```text
_get_replica_subcommunicator()
_broadcast_destination()
```

`_get_replica_subcommunicator()` 会基于 parent NCCL communicator 做 split，并缓存
subcommunicator。源码里还专门在首次 split 前做了 `torch.cuda.synchronize()`，
因为 NCCL 要求 parent communicator 上的 work quiescent 后再安全 split。

### 15.8 striped replica 优化

fallback 还有一个比 generic v1 更优化的路径。`xferdtensor_python_impl()` 会先尝试
`_striped_geometry()`，如果条件满足，就走 striped receive。

它解决的问题是：如果 destination 有 replica，generic v1 会先让一个 representative
收完整 local shard，再 broadcast 给其他 replica。这样 representative 会成为热点。

striped 路径改成：

```text
把 destination local shard 沿 dim0 切成多个等长 stripe
每个 replica rank 负责接收其中一条 stripe
接收完成后，replica group 内部做一次 allgather
每个 replica 都重建完整 local shard
```

示意：

```text
dst replica group: [rank 0, rank 4, rank 8, rank 12]

rank 0  接收 shard stripe 0
rank 4  接收 shard stripe 1
rank 8  接收 shard stripe 2
rank 12 接收 shard stripe 3

然后 allgather:
每个 rank 都拿到完整 destination local shard
```

它只有在条件合适时启用：

- destination replica group 的 dim0 可以被 replica 数整除；
- allgather 的 send / receive buffer 连续；
- remote transfer 不会同时需要 source packing 和 destination staging；
- shape / layout 不满足时直接回退到 generic v1。

对应源码是：

```text
_build_striped_targets()
_build_striped_transfers()
_stage_striped_operations()
_allgather_destination()
```

所以 Python fallback 也不是很朴素的广播实现。它已经包含：

- exact overlap transfer；
- source / destination replica 去重；
- deterministic transfer ordering；
- local copy shortcut；
- contiguous staging；
- subcommunicator cache；
- destination replica striped receive + allgather 优化。

### 15.9 fallback 和 golden path 的区别

不要把 Python fallback 和 `xferdtensor_golden` 混在一起。

`xferdtensor_golden` 是调试参考实现：

```text
source shards -> reconstruct full global tensor
full tensor broadcast
destination rank 再切自己的 shard
```

而 `xferdtensor_python_impl` 是性能 fallback：

```text
source shard overlap -> destination shard overlap
不构造 full global tensor
```

所以即使没有 native `nccl.m2n.reshard`，这个 fallback 仍然保留了 reshard 的核心价值：

```text
避免 full tensor materialization
避免把 destination 不需要的 bytes 全部广播过去
```

只是它的计划计算和通信调度在 Python 层完成，性能、调度开销和 native op 可能有差距。

## 16. nccl.core 和 nccl.m2n 的可获得性差异

这里还有一个容易忽略的部署问题：`nccl.core` 和 `nccl.m2n` 虽然看起来都在
`nccl` Python namespace 下，但它们不一定来自同一个公开可编译源码集合。

截至我查看公开源码时，NVIDIA/nccl master 的 `bindings/nccl4py/nccl/` 目录下能看到：

```text
nccl.bindings
nccl.core
nccl.ep
```

但没有看到：

```text
nccl.m2n
```

而 PR #2971 的 native 快路径明确依赖：

```python
from nccl.m2n import reshard
```

这说明：

```text
公开 nccl4py
  可以提供基础 Python NCCL binding，例如 nccl.core。

native reshard 快路径
  需要额外的 nccl.m2n.reshard 模块。
```

如果用户手上只有公开的 `NVIDIA/nccl/bindings/nccl4py`，那么即使自己成功编译安装，
也很可能只能得到：

```text
import nccl
from nccl.core.communicator import Communicator
```

但得不到：

```text
from nccl.m2n import reshard
```

因此，`nccl.m2n` 目前更像是以下几种情况之一：

- NVIDIA 特定容器里预装好的 extension；
- NVIDIA 内部或尚未公开的 wheel；
- 某个未公开 / 未合入 master 的 nccl4py 分支；
- 另一个单独的 Python extension，安装后往同一个 `nccl` namespace 下增加
  `m2n` 子模块。

这点对实际使用很关键。不能简单理解为：

```text
我编译了公开 nccl4py
  -> 我就有 nccl.m2n.reshard
  -> NeMo 一定走 native xferdtensor
```

更准确的是：

```text
我编译了公开 nccl4py
  -> 大概率有 nccl.core
  -> Python fallback 有机会运行
  -> 但 native nccl.m2n.reshard 不一定存在
```

如果要确认当前环境是否真的支持 native path，最直接的检查是：

```bash
python - <<'PY'
try:
    from nccl.core.communicator import Communicator
    print("nccl.core ok")
except Exception as e:
    print("nccl.core failed:", repr(e))

try:
    from nccl.m2n import reshard
    print("nccl.m2n.reshard ok:", reshard)
except Exception as e:
    print("nccl.m2n.reshard failed:", repr(e))
PY
```

如果在特定 NVIDIA 镜像里 `nccl.m2n.reshard` 成功 import，可以进一步看它来自哪里：

```bash
python - <<'PY'
import nccl.m2n
print(nccl.m2n.__file__)
PY
```

这个路径能说明它到底是镜像里的 wheel、`.so` extension，还是某个源码安装目录。

所以部署层面的结论是：

```text
没有 nccl.m2n.reshard:
  NeMo 仍可通过 xferdtensor_python_impl 跑 fallback exact-transfer。

有 nccl.m2n.reshard:
  xferdtensor 才会走 real nccl.m2n.reshard native 快路径。

只有公开 nccl4py 源码:
  目前看不足以自行编译出 nccl.m2n。
```

因此，如果要研究或复现 PR #2971 的最高性能路径，需要优先确认 NVIDIA 是否提供了
包含 `nccl.m2n` 的容器、wheel 或源码分支；否则只能评估 Python fallback 路径的正确性
和性能。
