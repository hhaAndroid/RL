# Megatron Inference 在 NeMo-RL 中的定位和实现分析

本文记录一次关于 NeMo-RL 中 **Megatron Inference / Megatron generation
backend** 的源码阅读结论。

核心问题是：

```text
Megatron 怎么做 inference？
它是不是一个类似 vLLM 的推理引擎？
这个 backend 的真实初衷是什么？
实际是否有人会这么用？
```

本文基于当前仓库中的实现和文档，不讨论外部未公开代码。

## 1. 一句话结论

NeMo-RL 里的 Megatron Inference 不是简单的 `model.generate()` 包装。

它接入的是 Megatron-Core 的原生推理 runtime：

```text
DynamicInferenceContext
DynamicInferenceEngine
GPTInferenceWrapper
TextGenerationController
InferenceClient
```

在 NeMo-RL 里，它被包装成一个 `GenerationInterface` backend：

```text
policy.generation.backend: megatron
```

所以它可以作为 RL rollout / generation backend 使用。

但它的定位不是完全替代 vLLM 这种通用推理服务引擎。更准确地说：

```text
Megatron Inference 是 Megatron-native rollout backend。
```

它的最大价值是：

```text
Megatron 训练模型可以不经过 vLLM / HF layout 转换，直接用 Megatron-Core
原生推理 runtime 做 rollout。
```

## 2. 官方文档给出的定位

`docs/about/backends.md` 把 generation backend 分成 vLLM 和 Megatron：

```text
vLLM
  A high-throughput and memory-efficient popular inference and serving engine.

Megatron
  A high-performance Megatron-native inference backend which eliminates
  weight conversion between training and inference.
```

`docs/about/features.md` 里也有一句很关键：

```text
Megatron Inference
  Megatron Inference for fast day-0 support for new Megatron models
  without weight conversion.
```

这基本说明了它的初衷：

```text
不是先追求最强 serving 生态，
而是让 Megatron 新模型可以最快接入 RL rollout。
```

## 3. 它和 vLLM 的关系

可以这样理解：

```text
vLLM:
  通用推理服务引擎
  生态更强
  serving / async / prefix cache / speculative decoding / metrics 等能力成熟
  但 Megatron training weights 需要转换或映射到 vLLM layout

Megatron Inference:
  Megatron-Core 原生推理 runtime
  和 Megatron training layout 更一致
  新 Megatron 模型更容易 day-0 跑通
  但更绑定 Megatron/MCore，不是通用推理生态
```

所以它不是简单的"等 vLLM 稳定后就必然删除"。

更像是：

```text
新 Megatron 模型 / 新 MoE / 新 hybrid 架构:
  先用 Megatron Inference 跑通 RL。

vLLM 支持成熟后:
  如果需要更强吞吐、spec decode、HTTP serving 生态，再迁到 vLLM。

某些 Megatron-heavy 模型:
  如果转换成本和 mismatch 风险一直很高，可以长期留在 Megatron Inference。
```

## 4. NeMo-RL 里的入口

主入口是：

```text
nemo_rl/models/generation/megatron/megatron_generation.py
```

类名是：

```python
class MegatronGeneration(GenerationInterface):
    """Generation interface backed by Megatron (colocated or non-colocated)."""
```

它实现了通用 generation backend 接口：

```text
generate()
generate_async()
prepare_for_generation()
finish_generation()
update_weights_from_collective()
suspend_for_refit()
resume_after_refit()
```

因此上层 GRPO / rollout 逻辑可以像使用 vLLM 一样，通过统一接口调用它。

## 5. 两种部署模式

`MegatronGeneration` 支持两种模式。

### 5.1 colocated

colocated 时，`MegatronGeneration` 复用已经存在的训练 `Policy`：

```text
training Policy
  同一批 workers
  分时进入 training / generation mode
```

构造时传入的是：

```python
MegatronGeneration(
    policy=policy,
    config=policy_config,
    tokenizer=tokenizer,
)
```

这时它不拥有独立 inference policy：

```python
self._policy = policy
self._owns_policy = False
```

这个模式的好处是省资源，不需要另一套 inference workers。代价是训练和推理要分时切换，
需要处理 offload、CUDA graph、KV cache、显存生命周期。

### 5.2 non-colocated

non-colocated 时，`MegatronGeneration` 在 inference cluster 上新建一个 inference-only
Megatron `Policy`：

```python
Policy(
    cluster=cluster,
    config=self._policy_config,
    tokenizer=tokenizer,
    init_optimizer=False,
    init_reference_model=False,
    weights_path=weights_path,
)
```

这里虽然名字还是 `Policy`，但它不初始化 optimizer 和 reference model，本质上是一个
用于 generation 的 Megatron model replica。

它还会把 generation-specific 配置合入 Megatron 配置：

```python
self._policy_config["megatron_cfg"].update(
    self.cfg["mcore_generation_config"]
)
```

并关闭 activation checkpointing：

```python
self._policy_config["megatron_cfg"]["activation_checkpointing"] = False
```

这个模式更像传统的 train cluster + inference cluster 分离。

## 6. Megatron-Core inference runtime 如何启动

真正的推理 runtime 在：

```text
nemo_rl/models/generation/megatron/megatron_worker.py
```

核心初始化函数是：

```python
_initialize_inference_engine()
```

大致流程：

```text
1. 从 Megatron model 拿 pg_collection
2. 构造 InferenceConfig
3. 构造 DynamicInferenceContext
4. 用 GPTInferenceWrapper 包装 Megatron model
5. 构造 TextGenerationController
6. 构造 DynamicInferenceEngine
```

对应结构：

```text
Megatron model
  -> GPTInferenceWrapper
  -> TextGenerationController
  -> DynamicInferenceEngine
  -> InferenceClient
```

`InferenceConfig` 里包含很多推理 runtime 相关能力：

```text
block_size_tokens
buffer_size_gb
num_cuda_graphs
max_tokens
max_sequence_length
kv_cache_management_mode
static_kv_memory_pointers
use_cuda_graphs_for_non_decode_steps
use_flashinfer_fused_rope
sampling_backend="flashinfer"
materialize_only_last_token_logits
enable_chunked_prefill
enable_prefix_caching
num_speculative_tokens
max_requests
```

这说明它不是裸 forward loop，而是 Megatron-Core 自己的一套 dynamic inference engine。

## 7. 请求如何进入引擎

worker 会启动一个后台 event loop：

```text
_start_inference_loop_thread()
```

然后启动 coordinator：

```text
dynamic_inference_engine.start_listening_to_data_parallel_coordinator(...)
```

rank 0 创建：

```text
InferenceClient
```

同步 generation 时，`MegatronGeneration.generate()` 只把请求发到 worker 0：

```python
worker_group.run_single_worker_single_data(
    method_name="generate",
    worker_idx=0,
)
```

原因是源码注释写得很清楚：

```text
mcore's data-parallel coordinator only accepts requests from DP rank 0.
```

worker 0 内部会把每条 prompt 变成：

```text
DynamicInferenceRequest
```

并通过：

```text
inference_client.add_request(...)
```

提交给 coordinator。

引擎完成后返回：

```text
generated_tokens
generated_log_probs
```

NeMo-RL 再整理成统一的 `GenerationOutputSpec`：

```text
output_ids
logprobs
generation_lengths
unpadded_sequence_lengths
```

## 8. HTTP / NeMo-Gym 支持

Megatron generation 也可以暴露 OpenAI-compatible HTTP server。

代码在：

```text
_setup_openai_api_server()
```

它调用 Megatron-Core 的：

```text
start_text_gen_server(...)
```

然后返回：

```text
http://<ip>:<port>/v1
```

`MegatronGeneration.__init__()` 在 non-colocated 模式下启动 inference engine 后，会收集：

```text
dp_openai_server_base_urls
```

这使得 NeMo-Gym / multi-turn RL 可以通过 HTTP 调用 Megatron generation backend。

这点说明它不只是内部同步函数，也在尝试接入更完整的 RL environment workflow。

## 9. 权重同步 / refit 如何做

Megatron generation 和 vLLM refit 很不同。

vLLM 路线通常需要：

```text
Megatron/HF 参数名映射
vLLM fused param mapping
load_weights / update weights
```

Megatron generation 路线则走 Megatron-Core 自己的 reshard/refit：

```text
prepare_swap_model_weights()
swap_model_weights()
```

源码入口在 `MegatronGenerationRefitMixin`。

初始化 collective：

```python
init_collective_mcore_generation(...)
```

这里手动构造跨 training workers 和 inference workers 的 `ProcessGroup`，因为两边本来
属于不同的 torch distributed world。

然后选择 copy service：

```text
GlooCopyService
NVSHMEMCopyService
```

并调用：

```python
prepare_swap_model_weights(
    src_model=self.model if is_source else None,
    target_model=None if is_source else self.model,
    group=self.refit_pg,
    src_rank_offset=0,
    dst_rank_offset=self.refit_dst_rank_offset,
)
```

每次 refit 时调用：

```python
swap_model_weights(
    src_model,
    dst_model,
    refit_method=self.refit_copy_service,
    group=self.refit_pg,
    src_rank_offset=0,
    dst_rank_offset=self.refit_dst_rank_offset,
)
```

GRPO 的 refit 流程里，对 MegatronGeneration 有专门处理：

```text
1. policy_generation.suspend_for_refit()
2. policy.offload_before_refit()
3. policy_generation.prepare_for_generation(tags=["weights"])
4. training side: swap_weights_via_reshard(is_source=True)
5. inference side: update_weights_from_collective()
6. policy_generation.prepare_for_generation(tags=["kv_cache"])
7. policy_generation.resume_after_refit()
```

这说明 Megatron generation 的权重同步路径是 Megatron-native 的，不经过 vLLM 的
HF-name/fused-param refit 机制。

## 10. 它的初衷是什么

从文档和实现看，初衷不是"做一个新的通用 vLLM"。

更像是下面几件事。

### 10.1 day-0 支持新 Megatron 模型

很多模型先在 Megatron 训练路径里支持，而 vLLM 支持可能滞后：

- 新 MoE layout；
- Mamba / hybrid 架构；
- Megatron 特有 parallelism；
- FP8 / MXFP8 / TransformerEngine 相关权重格式；
- router / expert dispatch 行为；
- 新模型的 tokenizer / config / module 命名差异。

如果等待 vLLM 支持，RL 训练会被 inference backend 阻塞。

Megatron Inference 的价值是：

```text
只要 Megatron training model 能跑，就有机会用同一套 Megatron-Core model
先做 rollout。
```

### 10.2 避免权重转换和 refit mapping

Megatron -> vLLM 的 refit 需要跨框架权重映射：

```text
Megatron internal param
  -> HF-style name
  -> vLLM local param / fused slice
```

这个过程对 MoE、FP8、fused QKV、fused gate/up、router、scale、KV scale 都很容易出错。

Megatron Inference 则尽量保持：

```text
Megatron model -> Megatron model
```

用 Megatron-Core 的 reshard/refit 来同步权重，减少跨框架 mapping。

### 10.3 降低 train/inference mismatch

RL 里 rollout 分布来自 inference backend，但 loss/logprob 常由 training backend 计算。

如果 inference backend 和 training backend 的数值行为不一致，就会产生：

```text
train/inference mismatch
```

NeMo-RL 文档里也多次强调 token probability error / gen KL error 这类指标。

Megatron Inference 复用 Megatron-Core 模型、kernel 和并行布局，理论上更容易降低
这种 mismatch。

## 11. 它真的有人用吗

从仓库证据看，它不是 dead path。

有多套 functional tests：

```text
tests/functional/grpo_megatron_generation.sh
tests/functional/grpo_megatron_generation_non_colocated.sh
tests/functional/grpo_megatron_generation_async.sh
tests/functional/grpo_megatron_generation_colocated_async.sh
tests/functional/grpo_megatron_generation_async_gym.sh
tests/functional/grpo_megatron_generation_multiturn.sh
```

`tests/functional/L1_Functional_Tests_Megatron_4.sh` 会在环境支持时运行这些测试。

也有多个 recipe：

```text
examples/configs/recipes/llm/grpo-llama3.2-1b-instruct-1n8g-megatron_generation.yaml
examples/configs/recipes/llm/grpo-llama3.2-1b-instruct-2n8g-megatron_generation-noncolocated.yaml
examples/configs/recipes/llm/grpo-nanov3-30BA3B-2n8g-megatron_generation.yaml
examples/configs/recipes/llm/grpo-nanov3-30BA3B-2n8g-megatron_generation-async-gym.yaml
```

这说明它至少是 NeMo-RL 官方测试和示例覆盖的路径。

但这不等于它会成为所有场景的首选。

## 12. 为什么它不一定替代 vLLM

用户提到的点很关键：现代推理引擎越来越复杂。

长期高吞吐 rollout 需要的不只是 forward：

- continuous batching；
- prefix cache；
- KV cache 生命周期；
- speculative decoding；
- chunked prefill；
- OpenAI-compatible server；
- metrics / tracing；
- 多模型 / LoRA / draft model；
- 各种模型结构和量化格式；
- serving 稳定性和错误处理。

这些能力都需要大量工程投入。

仓库里 speculative decoding 是一个很好的例子：

```text
docs/guides/eagle3-speculative-decoding.md
```

这条成熟路径主要围绕 vLLM：

```text
vLLM uses a fixed Eagle3 checkpoint for speculative decoding
policy.generation.vllm_kwargs.speculative_config
```

Megatron generation config 虽然也有：

```text
num_speculative_tokens
```

但从 NeMo-RL 的 Eagle3 文档和测试路径看，复杂 speculative decoding rollout
目前明显更偏 vLLM。

所以更现实的判断是：

```text
Megatron Inference:
  负责 Megatron-native、day-0、低转换成本、低 mismatch 风险。

vLLM / SGLang / TRT-LLM:
  负责更通用、更成熟、更高吞吐的 inference engine 生态。
```

## 13. 我对它的最终判断

Megatron Inference 值得研究，但不要把它理解成 vLLM 的正面替代品。

它更像：

```text
Megatron 体系内的原生 rollout 后端
```

适合：

- 新 Megatron 模型刚出现，vLLM 尚未支持；
- Megatron 权重 layout / MoE / hybrid 架构转换成本高；
- 训练-推理数值一致性比最高吞吐更重要；
- 需要快速验证 RL 是否能在某个 Megatron 模型上跑通；
- Megatron-native 并行策略是核心需求。

不一定适合：

- 已经被 vLLM 稳定支持的主流 dense model；
- 强依赖 speculative decoding、serving metrics、多租户、复杂 HTTP serving 的场景；
- 目标是最大化在线 serving 吞吐；
- 希望复用 vLLM/SGLang 生态能力的场景。

因此它的价值不是"重新造一个 vLLM"，而是：

```text
让 Megatron 训练路径不被 inference backend 支持进度卡住。
```

在工程路线里，它很可能承担：

```text
day-0 bridge + fallback + Megatron-native 长期专用 backend
```

而不是：

```text
所有模型最终统一替换 vLLM。
```
