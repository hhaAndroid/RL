# OPD / MOPD / Cross-Tokenizer Distillation 在 NeMo-RL 中的实现对照

本文记录对以下问题的阅读结论：

```text
1. OPD 是什么？
2. MOPD 是什么？
3. NeMo-RL 里普通 on-policy distillation、MOPD、x-token multi-teacher
   cross-tokenizer distillation 分别对应哪条实现？
4. 共卡情况下 multi-teacher 是不是一个 teacher onload，其它 offload，然后循环？
5. cross-tokenizer 蒸馏到底是什么意思？
```

外部概念基线参考 verl OPD 文档：
[https://verl.readthedocs.io/en/latest/algo/opd.html](https://verl.readthedocs.io/en/latest/algo/opd.html)

本地源码/文档重点参考：

- `docs/about/algorithms/on-policy-distillation.md`
- `docs/about/algorithms/mopd.md`
- `docs/guides/xtoken-off-policy-distillation.md`
- `nemo_rl/algorithms/distillation.py`
- `nemo_rl/algorithms/xtoken_off_policy_distillation.py`
- `nemo_rl/data/cross_tokenizer_collate.py`
- `nemo_rl/algorithms/loss/loss_functions.py`
- `nemo_rl/algorithms/x_token/loss_utils.py`



## 1. 先区分三个相近概念

这个话题容易混，因为 "distillation" 在仓库里有几条不同路径。

可以先分成三类：

```text
普通 KD / SFT-style distillation:
  数据通常来自 teacher 或离线数据。
  student 学 teacher 在这些固定状态上的分布。
  问题是可能有 exposure bias：训练时看到的是 teacher/数据分布状态，
  推理时却会进入 student 自己生成出来的状态。

OPD: On-Policy Distillation
  student 自己 rollout。
  teacher 在 student 实际走到的状态上给 token-level supervision。
  目标是同时获得 on-policy state alignment 和 dense teacher signal。

MOPD: Multi-Teacher On-Policy Distillation
  OPD 的多 teacher 版本。
  通常不同 teacher 对应不同 domain / task / agent。
  每个样本或 token 根据 routing key 选择对应 teacher。
```



## 2. OPD 的基础含义

verl 文档里对 OPD 的总结很清楚：

```text
student 从自己的 policy 采样 rollout；
teacher 在这些 student-induced states 上提供 next-token log-probabilities；
student 被训练去匹配 teacher 在这些状态下的分布。
```

形式上：

```text
x ~ data
y ~ π_student(. | x)
s_t = (x, y_<t)
teacher 给出 ν(. | s_t)
student 更新 π_student(. | s_t)
```

它和普通 KD 的关键区别：

```text
普通 KD:
  teacher 或离线数据决定训练状态。

OPD:
  student 自己 rollout，teacher 只负责在 student 的状态上打分。
```

它和 RLVR 的区别：

```text
RLVR:
  rollout 也是 student 采样，所以状态是 on-policy；
  但 reward 通常是 outcome-level / sequence-level，信号稀疏。

OPD:
  同样是 student rollout；
  但 teacher 给 token-level dense supervision。
```

所以 OPD 的动机是：

```text
on-policy state alignment + dense token-level teacher supervision
```



## 3. Loss 形态总览

这一节集中解释几种容易混淆的 loss。后面看 NeMo-RL 的三条实现路径时，先用这里的
分类对齐。

统一记号：

```text
s_t = prompt + student 已经生成的前缀 y_<t
p_T(v | s_t) = teacher 在状态 s_t 下的 next-token distribution
p_S(v | s_t) = student 在状态 s_t 下的 next-token distribution
y_t ~ p_S(. | s_t) = student 实际采样出来的 token
```



### 3.1 Exact forward KL / GKD

Forward KL 是：

```text
KL(teacher || student)
  = Σ_v p_T(v | s_t) * [log p_T(v | s_t) - log p_S(v | s_t)]
```

因为 teacher 固定，`Σ_v p_T log p_T` 对 student 没有梯度，所以训练 student 的部分
等价于 soft-label cross entropy：

```text
L_t ≈ - Σ_v p_T(v | s_t) * log p_S(v | s_t)
```

这类 loss 的核心是：

```text
teacher 在 student 走到的状态 s_t 上给出 next-token soft target distribution；
student 拟合这个 distribution。
```

它不是只看 student 采样出来的 token。

举例：

```text
student 实际采样 token: B

teacher distribution:
A: 0.7
B: 0.2
C: 0.1

student distribution:
A: 0.2
B: 0.7
C: 0.1
```

如果只有 sampled-token logprob，只能知道：

```text
teacher 不太喜欢 B；
student 很喜欢 B。
```

但不知道 teacher 希望 student 把概率转移到哪里。Forward KL 看到 teacher 分布，
因此可以给出更具体的监督：

```text
降低 student 对 B 的概率；
提高 student 对 A 的概率；
保持 C 差不多。
```

所以 exact forward KL 需要 teacher full-vocab distribution，或至少 teacher top-k
近似分布。

### 3.2 Exact reverse KL

Reverse KL 是：

```text
KL(student || teacher)
  = Σ_v p_S(v | s_t) * [log p_S(v | s_t) - log p_T(v | s_t)]
  = E_{v ~ p_S(. | s_t)} [log p_S(v | s_t) - log p_T(v | s_t)]
```

它的期望在 student 分布下，因此直觉上更接近：

```text
student 自己认为可能的 token 上，teacher 是否也认可。
```

但注意：如果要精确计算 reverse KL，公式里仍然有 `Σ_v`，仍然需要知道整个
student/teacher 分布，或者至少在某个 top-k 子集上近似。

所以：

```text
exact reverse KL:
  仍然是 distribution-level loss；
  精确算仍然需要 full vocab；
  工程上常用 top-k 子集近似。
```



### 3.3 Sampled reverse-KL / PG OPD

因为 reverse KL 可以写成 student 分布下的期望：

```text
E_{v ~ p_S} [log p_S(v) - log p_T(v)]
```

如果 student rollout 已经采样了：

```text
y_t ~ p_S(. | s_t)
```

就可以用 Monte Carlo 方式估计：

```text
log p_S(y_t | s_t) - log p_T(y_t | s_t)
```

这时 teacher 只需要给：

```text
log p_T(y_t | s_t)
```

也就是 sampled token 的 logprob，不需要 full vocab。

MOPD / PG OPD 常用的 advantage 形式是：

```text
Â_t = sg[ log p_T(y_t | s_t) - log p_S(y_t | s_t) ]
```

这可以理解成 sampled reverse-KL 的 policy-gradient estimator。它和 exact reverse
KL 的区别是：

```text
exact reverse KL:
  distribution-level loss；
  对 vocab 求和；
  需要 full/top-k distribution。

sampled reverse-KL / PG OPD:
  只用 student 已采样 token；
  teacher 只返回 sampled-token logprob；
  用 teacher-student logprob gap 做 advantage / reward。
```

它便宜很多，但信号也更稀疏，因为它不能告诉 student：

```text
除了当前 y_t 之外，teacher 更希望概率转移到哪个 token。
```

这个情况的理解就是：只能提供 teacher 告诉 student 模型说你采样的这个 token 我有多大概率认同，但是无法告诉 student 说其实我希望你应该采样哪个 token。也就是说提供的信号会非常稀疏。

### 3.4 Top-k 近似 KL

普通 distillation 里经常不用 full vocab，而用 teacher top-k：

```text
teacher_topk_logits
teacher_topk_indices
```

这是一种 distribution-level KL 的近似。它不是 sampled-token PG loss。

在 NeMo-RL `DistillationLossFn` 里，配置支持：

```yaml
loss_fn:
  kl_type: forward | reverse | mixed
  mixed_kl_weight: ...
  zero_outside_topk: ...
```

源码里对应：

```text
forward:
  teacher_probs * (teacher_logprobs - student_logprobs)

reverse:
  student_probs * (student_logprobs - teacher_logprobs)

mixed:
  mixed_kl_weight * forward + (1 - mixed_kl_weight) * reverse
```

这里的 `reverse` 是在 teacher top-k 子集上的 reverse-KL 近似，不是只用 sampled
token 的 PG estimator。

### 3.5 Cross-tokenizer distribution KL

cross-tokenizer 场景下，teacher 和 student 的 vocab 不同，而且 token id
没有可比性：

```text
student distribution over V_s
teacher distribution over V_t
```

例如 student 的 token id 123 和 teacher 的 token id 123 通常不是同一个字符串；
student 的一个 token 也可能对应 teacher 的多个 token，反过来也可能成立。因此不能直接做：

```text
KL(p_T(. over V_t) || p_S(. over V_s))
```

也不能只拿一个 sampled-token logprob 来做 distribution KL。因为如果 sample
出来的是 student token `s`，teacher 侧未必存在一个等价的单 token `t`；即使存在，
teacher tokenizer 的切分边界也可能不一样，`log p_T(s)` 这个量本身就没有定义。

NeMo-RL x-token 路径分两步处理这个问题。

第一步是 vocab 维度投影。对每一组 `(student tokenizer, teacher tokenizer)`，
离线构造一个稀疏投影矩阵：

```text
M: [V_s, V_t]
M[s, t] = student token s 的概率质量应该分到 teacher token t 的权重
```

直观例子：

```text
完全相同的 token:
  M["cat", "cat"] = 1

student 一个 token 被 teacher 切成多个 token:
  "reasoning" -> "reason" + "ing"
  M["reasoning", "reason"] = w1
  M["reasoning", "ing"]    = w2

数字、标点、空格前缀 token 也类似处理。
```

这里的 `w1/w2` 不是训练出来的语义相似度，而是 projection-matrix
预处理脚本里的启发式权重。`tools/x_token/minimal_projection_via_multitoken.py`
会把 source token decode 成字符串，再用 target tokenizer 重新 tokenize：

```text
source token:
  "reasoning"

target tokenizer result:
  ["reason", "ing"]
```

然后 `create_weight_distribution(num_tokens)` 给这些 target tokens 分配一个
指数衰减权重：

```python
raw_i = 0.9 * (0.1 ** i)
w_i = raw_i / sum(raw_j)
```

所以如果被切成 2 个 target tokens：

```text
raw weights: [0.9, 0.09]
normalized:  [0.9091, 0.0909]

M["reasoning", "reason"] ~= 0.9091
M["reasoning", "ing"]    ~= 0.0909
```

如果被切成 3 个：

```text
raw weights: [0.9, 0.09, 0.009]
normalized:  [0.9009, 0.0901, 0.0090]
```

也就是说当前实现强烈偏向 re-tokenize 后的第一个 target token。
这更像一个工程启发式：先让 student token 的主要概率质量落到 teacher
切分后的首 token 上，后续 token 只拿较小权重。它不是基于 corpus 统计，
也不是基于 embedding cosine similarity。

还有几类处理会改变最终落盘的权重：

```text
1. 如果启用了 reverse pass:
   teacher -> student 的 re-tokenize 结果也会反向累积到同一个
   (student_id, teacher_id) count 上。

2. special token mapping / exact-match remapping / top-k 裁剪也会改写候选项。

3. 生成 dense/top-k projection 后会调用 sinkhorn_one_dim(..., n_iters=1):
   这个函数实际是按 row sum 做一次归一化，让每个非空 student row 的
   projection weights 加起来接近 1。
```

因此最终矩阵里的 `M[s, t]` 可以理解为：

```text
multi-token 启发式 count
  + 可选 reverse-pass 累积
  + 可选 special-token similarity mapping
  + exact-match 覆盖
  + top-k 裁剪
  + row normalization
```

文档 `docs/guides/xtoken-off-policy-distillation.md` 里对应的生成流程是：

```text
minimal_projection_via_multitoken.py
  生成 multi-token projection 候选

reapply_exact_map.py
  把完全相同的 token 固定成 exact 1-to-1 mapping

sort_and_cut_projection_matrix.py
  按权重排序并裁剪每个 student token 保留的 teacher top-k 映射
```

运行时 `get_sparse_projection_matrix(...)` 会把这个文件读成 sparse COO tensor，
形状是 `[student_vocab_size, teacher_vocab_size]`。

有了矩阵后，student logits 先变成 student vocab 上的概率：

```text
student_logits: [B, T_s, V_s]
p_S = softmax(student_logits)
```

然后调用：

```python
project_student_to_teacher_vocab(student_probs, sparse_projection)
```

数学上就是：

```text
projected_p_S[..., t] = sum_s p_S[..., s] * M[s, t]
```

也就是把：

```text
[B, T_s, V_s] -> [B, T_s, V_t]
```

源码实现上，`project_student_to_teacher_vocab` 会把 `[B, T_s, V_s]` flatten
成 `[B*T_s, V_s]`，再做 sparse matmul。非 TP 时核心相当于：

```text
flat_student_probs @ sparse_projection
```

TP 场景下每个 rank 只持有一段 local student vocab，所以会先按 TP rank
切 projection matrix 的 row，做 local sparse matmul，再通过 all-reduce
把各 rank 的 partial projected distribution 加起来。因为 projection 是线性变换，
这种“局部 matmul + sum”正好等价于全量 vocab 上的一次 projection。

第二步是序列位置 alignment。vocab 投影只解决了“分布空间不同”的问题，
还没有解决“token 序列长度和边界不同”的问题。`CrossTokenizerCollator`
会对同一段原始文本分别用 student tokenizer 和 teacher tokenizer 编码，然后用
`TokenAligner.align(...)` 产生类似下面的 chunk 对齐信息：

```text
alignment_i_student_chunk_id
alignment_i_teacher_chunk_id
alignment_i_pair_valid
alignment_i_student_token_mask
alignment_i_teacher_token_mask
```

loss 侧再基于这些 chunk，把 projected student distribution 和 teacher
distribution 放到对齐的位置上比较。

完成 vocab projection 和 token alignment 后，才可以做 distribution KL：

```text
forward:
  KL(p_T(. over V_t) || projected_p_S(. over V_t))

reverse:
  KL(projected_p_S(. over V_t) || p_T(. over V_t))
```

所以这条路线必须有 teacher 在 `V_t` 上的分布信息。实现上可以是 full-vocab
logits/probs，也可以是某种 top-k 近似；但绝不只是一个 sampled token 的 logprob。
NeMo-RL 这条 x-token 路径当前是 teacher 通过 CUDA IPC 暴露 full-vocab logits，
student 侧重建后再在 loss 内部做 projection、alignment、top-k/normalization
等计算。

这里的 `reverse_kl=true` 仍然是 distribution-level reverse KL：

```text
KL(projected student distribution || teacher distribution)
```

它不是 MOPD/OPD 里的 sampled-token PG estimator。后者只需要 teacher
对实际 sampled token 的 logprob；cross-tokenizer distribution KL 则需要能比较
两个 vocab 空间上的概率分布。

### 3.6 对应到 NeMo-RL 三条实现


| 路径                                   | Loss 类型                                            | teacher 输出                     | 是否需要 full/top-k distribution             | 是否 sampled-token PG |
| ------------------------------------ | -------------------------------------------------- | ------------------------------ | ---------------------------------------- | ------------------- |
| `distillation.py` 普通 distillation    | top-k forward / reverse / mixed KL                 | teacher top-k logits           | 是，top-k 近似                               | 否                   |
| `docs/about/algorithms/mopd.md` MOPD | sampled reverse-KL / PG OPD advantage              | sampled-token logprob          | 否                                        | 是                   |
| `xtoken_off_policy_distillation.py`  | cross-tokenizer distribution KL，支持 forward/reverse | full-vocab logits via CUDA IPC | 是，full logits 后 loss 内部 top-k/projection | 否                   |


因此回答"这个框架支持哪种 loss"时要分路径：

```text
普通 distillation:
  支持 forward / reverse / mixed KL，但基于 teacher top-k logits。

MOPD:
  支持 sampled-token PG OPD，相当于 sampled reverse-KL estimator。

X-token multi-teacher:
  支持 cross-tokenizer distribution KL，reverse_kl 可开，但仍需要 teacher full logits。
```



## 4. MOPD 的基础含义

MOPD 是 Multi-Teacher OPD。

verl 文档里的语义是：

```text
多个 domain-specialized teachers；
每个样本根据 teacher_key 路由到某个 teacher；
student 在自己的 rollout states 上匹配被路由到的 teacher。
```

典型场景：

```text
math 样本      -> math teacher
coding 样本    -> coding teacher
general 样本   -> instruction teacher
```

这样可以把多个专长模型的行为压缩进一个 student。

verl 的资源模型是：

```text
单独 teacher resource pool
每个 teacher 可以有多个 replica
样本根据 teacher_key 路由
teacher pool GPU 数必须匹配所有 teacher replica footprint 总和
```

这和后面 NeMo-RL 的 x-token multi-teacher 不是同一种资源模型。

## 5. NeMo-RL 里实际有三条相关路径

当前 NeMo-RL 里至少有三条容易混在一起的路径。

```text
1. 普通 on-policy distillation
   文件: nemo_rl/algorithms/distillation.py
   文档: docs/about/algorithms/on-policy-distillation.md

2. MOPD
   文档: docs/about/algorithms/mopd.md
   接在 async GRPO / NeMo Gym / adv_estimator=opd 上

3. X-token off-policy distillation
   文件: nemo_rl/algorithms/xtoken_off_policy_distillation.py
   文档: docs/guides/xtoken-off-policy-distillation.md
   支持 multi-teacher + cross-tokenizer
```

它们不是同一套 loop。

## 6. 普通 on-policy distillation：单 teacher、同 tokenizer

普通 on-policy distillation 在：

```text
nemo_rl/algorithms/distillation.py
```

这条路径的特点：

```text
student 先 rollout；
teacher 在 student 生成出的序列上算 top-k logits；
student 用 teacher_topk_logits / teacher_topk_indices 做 KD loss。
```

训练 step 逻辑大致是：

```text
1. student_generation 生成 responses；
2. 把 responses 转成 train_data；
3. teacher.prepare_for_lp_inference()；
4. teacher.get_topk_logits(train_data, k=topk_logits_k)；
5. teacher.offload_after_refit()；
6. student.prepare_for_training()；
7. student.train(train_data, DistillationLossFn)。
```

这条路径有一个重要限制：

```python
check_vocab_equality(...)
```

它会检查：

```text
student tokenizer vocab == teacher tokenizer vocab
len(student_tokenizer) == len(teacher_tokenizer)
student config vocab_size == teacher config vocab_size
```

所以普通 on-policy distillation 不是 cross-tokenizer。

它也不是 multi-teacher。配置里是：

```yaml
teacher:
  ...
```

而不是：

```yaml
teachers:
  - ...
  - ...
```



## 7. NeMo-RL MOPD：接在 async GRPO 上的 teacher-logprob advantage

`docs/about/algorithms/mopd.md` 里描述的是另一条路径。

它不是普通 `run_distillation.py` 的 full/top-k logits KD，而是：

```text
async GRPO + NeMo Gym rollouts + adv_estimator: opd
```

核心 advantage 是：

```text
Â_t = sg[ log π_teacher(t) - log π_student(t) ]
```

这里的 teacher signal 是 sampled token 的 logprob，而不是 full-vocab logits。

这条 MOPD 的特点：

```text
1. 每个 rollout sample 带 agent_ref；
2. agent name 被解析成 teacher alias；
3. 每个样本只由一个 teacher 评分；
4. 多 teacher 是 routing，不是 ensemble averaging；
5. teacher worker groups 是 non-colocated dedicated resources。
```

文档里明确写：

```text
Non-colocated teachers each get their own Ray cluster on dedicated GPUs.
```

所以对于 MOPD 这条路径，答案不是"共卡循环 offload"。

更准确是：

```text
MOPD:
  teacher 是非共卡独立 worker group；
  每个样本路由到一个 teacher；
  teacher 频繁参与 async collection，所以如果和 policy time-share，
  会破坏 async overlap。
```



## 8. X-token off-policy distillation：multi-teacher + cross-tokenizer

真正支持 multi-teacher + cross-tokenizer 的源码在：

```text
nemo_rl/algorithms/xtoken_off_policy_distillation.py
```

文件头已经写明：

```text
Multi-teacher cross-tokenizer off-policy distillation.
```

注意这里叫 off-policy：

```text
没有 env；
没有 rollout；
没有 generation worker；
训练数据来自固定 dataset；
teacher 和 student 都在这个固定文本 batch 上 forward。
```

它和 OPD/MOPD 的 on-policy rollout 语义不同。

每 step 的高层流程是：

```text
1. DataLoader 拉一个 batch；
2. collator 对 student 和每个 cross-tokenizer teacher 分别 tokenize；
3. 逐个 teacher forward；
4. 每个 teacher 把 full-vocab logits 通过 CUDA IPC 暴露给 student；
5. student forward + loss + backward + optimizer step；
6. loss 里读取每个 teacher 的 logits，做 per-teacher KD，再聚合。
```



## 9. X-token multi-teacher 共卡如何部署

这条路径正好对应用户的问题：

```text
在共卡情况下，多 teacher 是不是跑一个，其它 offload，然后循环？
```

答案是：是的。

源码里创建一个共享 GPU pool：

```python
RayVirtualCluster(
    name="xtoken_off_policy_distillation_cluster",
    ...,
    max_colocated_worker_groups=len(teachers) + 1,
)
```

注释也写明：

```text
N teacher worker groups + 1 student, colocated and run serially.
```

初始化 teacher：

```python
for i, tc in enumerate(teacher_configs):
    teacher_policy = Policy(
        name_prefix=f"teacher_{i}",
        init_optimizer=False,
        init_reference_model=False,
    )
    teacher_policy.offload_after_refit()
```

也就是每个 teacher 初始化后立刻 offload。

每个 step 中逐个 teacher 做：

```python
teacher_policy.prepare_for_lp_inference()
handles = teacher_policy.get_full_logits_ipc(...)
train_data[f"teacher_{i}_full_logits_ipc"] = handles
teacher_policy.offload_after_refit()
```

然后 student 再训练：

```python
student_policy.prepare_for_training()
student_policy.train(train_data, loss_fn, ...)
```

所以实际显存时间线是：

```text
teacher_0 params on GPU
  -> teacher_0 forward
  -> teacher_0 logits 写入 IPC buffer
  -> teacher_0 params offload

teacher_1 params on GPU
  -> teacher_1 forward
  -> teacher_1 logits 写入 IPC buffer
  -> teacher_1 params offload

...

student params + optimizer on GPU
  -> student forward/backward/update
  -> loss 读取所有 teacher IPC logits
```

文档里对此也有一句总结：

```text
At any instant: exactly ONE teacher's params OR the student's resident,
plus the teachers' IPC logit buffers.
```

所以需要注意：

```text
teacher 参数不会同时驻留；
但多个 teacher 的 full-vocab logits IPC buffers 会在 student 训练前保留。
```

这也是显存压力来源之一。

## 10. Teacher full logits 为什么用 CUDA IPC

普通 distillation 只取 teacher top-k logits。

X-token cross-tokenizer 路径则需要 teacher full-vocab logits，因为 loss 需要：

```text
teacher distribution over V_t
student distribution projected into V_t
```

teacher 侧用：

```python
Policy.get_full_logits_ipc(...)
```

内部每个 worker 会调用：

```text
dtensor_policy_worker_v2.get_full_logits_ipc()
FullLogitsPostProcessor
```

`FullLogitsPostProcessor` 做的事是：

```text
导出本 rank 的 raw teacher logits；
TP 下导出本 rank 的 vocab shard；
CP 下把 load-balanced seq 恢复成 contiguous seq slice；
转成 fp32；
不在 worker 上做 top-k reduction。
```

worker 把 logits 写入持久 IPC storage：

```text
self._teacher_ipc_storage
self._teacher_ipc_handle
```

返回给 driver / student 的不是 tensor 本体，而是：

```text
payload_ipc
buf_idx
sample_index_in_buf
tp_rank / cp_rank / shard metadata
vocab_start_index / vocab_end_index
global_seq_start
```

student loss 侧根据这些 handles 重建：

```text
teacher_full_logits_by_idx[i]
```

这样 teacher logits 不需要经过 CPU，也不需要跨网络传输。

限制也很明确：

```text
Teacher logits travel via CUDA IPC,
so student and teacher policies must be colocated on the same node.
```

### 10.1 这更多是实现组织方式导致的复杂度

这里的 teacher 不是 SGLang/vLLM 那种独立推理服务，而是 NeMo-RL
里的一个 `Policy` worker group，本质上是普通 PyTorch/DTensor 模型 forward：

```text
teacher tokens
  -> teacher Policy forward
  -> full-vocab logits
  -> student loss 消费
```

所以从算法角度看，并不天然要求 CUDA IPC。如果把 teacher 和 student
放进同一个 Python 进程 / 同一个 worker，并且在同一个训练 step 里顺序执行：

```text
teacher_logits = teacher_model(teacher_input_ids)
student_logits = student_model(student_input_ids)
loss = KD(student_logits, teacher_logits)
```

那么 `teacher_logits` 就是普通 CUDA tensor，可以直接作为 loss 输入，不需要
导出 IPC handle。

但 NeMo-RL 当前不是这样组织的。它把 teacher 和 student 做成不同的 Ray
worker group / actor：

```text
teacher worker process:
  持有 teacher model，forward 得到 logits

student worker process:
  持有 student model，train step 里计算 loss/backward/update
```

即使它们部署在同一个 RayVirtualCluster、共用同一批 GPU、分时 onload/offload，
它们仍然是不同进程。一个进程里的 CUDA tensor 不能直接被另一个进程当作
Python tensor 引用。普通 Ray object 传递又会把 full-vocab logits 走序列化 /
CPU object store / copy 路径，代价太大。

因此 CUDA IPC 在这里解决的是：

```text
跨进程传递 GPU tensor 的访问权，
而不是把 teacher 当成远端推理服务。
```

可以理解为一个工程折中：

```text
好处:
  复用 NeMo-RL 现有 Policy / WorkerGroup / onload-offload 机制；
  teacher 和 student 生命周期独立；
  支持 multi-teacher 串行 forward；
  full-vocab logits 不走 CPU / 网络。

代价:
  必须处理 IPC buffer 生命周期；
  必须传 handle + TP/CP shard metadata；
  student loss 侧要重建 / 拼接 teacher logits；
  调度上要求 node-local / colocated。
```

所以这确实很大程度是实现架构带来的复杂度。如果目标只是一个更简单的单进程
teacher-student distillation demo，可以完全不需要 CUDA IPC；但在 Ray actor
拆分、teacher/student 独立 worker group、还要复用 onload/offload 和分布式
并行布局的系统里，CUDA IPC 是他们选的跨进程 GPU logits 传递方案。



## 11. Cross-tokenizer 到底是什么意思

cross-tokenizer 的基本问题是：

```text
student tokenizer != teacher tokenizer
student vocab V_s
teacher vocab V_t
同一段文本被切成不同 token 序列
```

例如：

```text
student: Llama tokenizer
teacher: Qwen tokenizer
```

这时不能直接做：

```text
KL(teacher_logits[token_id] || student_logits[token_id])
```

因为 token id 的含义不同，甚至 token 边界也不同。

NeMo-RL 的 x-token 方案分两层解决。

### 11.1 文本 token alignment

`CrossTokenizerCollator` 对同一段文本做：

```text
student tokenizer -> student_input_ids
teacher tokenizer -> teacher_i_input_ids
```

对于 cross-tokenizer teacher，它还调用：

```python
TokenAligner.align(...)
```

生成 alignment payload：

```text
alignment_i_pair_valid
alignment_i_pair_is_correct
alignment_i_student_chunk_id
alignment_i_teacher_chunk_id
alignment_i_student_exact_partition_mask
alignment_i_teacher_exact_partition_mask
alignment_i_num_chunks
```

这个 alignment 的目标是描述：

```text
student token span <-> teacher token span
```

也就是同一段文本在两个 tokenizer 下的 token chunk 对齐关系。

### 11.2 vocab projection matrix

仅有 span alignment 还不够，因为 student logits 是 over `V_s`，
teacher logits 是 over `V_t`。

因此每个 cross-tokenizer teacher 需要一个：

```text
projection_matrix_path
```

对应一个 sparse projection matrix：

```text
M: V_student -> V_teacher
```

loss 里会做：

```python
project_student_to_teacher_vocab(student_probs, sparse_projection)
```

也就是：

```text
student_probs [B, T, V_s]
  -> projected_student_probs [B, T, V_t]
```

然后才能和 teacher logits/probs 比较。

所以 cross-tokenizer distillation 的一句话定义是：

```text
对同一段文本分别用 student/teacher tokenizer 编码；
通过 token span alignment 对齐序列；
通过 student->teacher vocab projection 把 student 分布变到 teacher vocab 空间；
最后在 teacher vocab 空间里做 KD。
```



## 12. same-tokenizer teacher 在 x-token 框架里怎么处理

`projection_matrix_path: null` 表示 same-tokenizer teacher。

代码会检查：

```text
len(teacher_tokenizer) == len(student_tokenizer)
```

并且 same-tokenizer teacher：

```text
不重新 tokenize；
不生成 alignment；
不做 projection；
teacher forward 复用 student input_ids；
loss 里直接做 shared-vocab KL。
```

multi-teacher recipe 中有一个例子：

```yaml
teachers:
  - model_name: Qwen/Qwen3-4B
    projection_matrix_path: <path>  # cross-tokenizer

  - model_name: meta-llama/Llama-3.2-3B
    projection_matrix_path: null    # same tokenizer as Llama student
```

这表示一个 cross-tokenizer teacher 和一个 same-tokenizer teacher 同时监督 student。

## 13. Multi-teacher loss 如何聚合

`CrossTokenizerDistillationLossFn` 支持：

```yaml
loss_fn:
  kd_loss_mode: "sum" | "averaged_logits" | "select_teacher"
```



### 13.1 sum

默认模式：

```text
total_kd = Σ_i weight_i * KD_i
```

每个 teacher 有自己的：

```yaml
weight
gold_loss
xtoken_loss
```



### 13.2 averaged_logits

这个模式会先对 teacher logits 做加权平均，再算一次 KL。

它更适合同 vocab teacher。因为如果 vocab/tokenizer 不同，直接平均 logits 本身就没有共同坐标系。

### 13.3 select_teacher

这个模式选择一个 teacher 的 KD 信号，例如根据最低 CE teacher。

可以理解成：

```text
每个样本/位置从多个 teacher 中选择更合适的 supervision。
```



## 14. 和 verl MOPD 的关键区别

verl MOPD 的重点是：

```text
多个 domain teacher；
每个样本根据 teacher_key 路由到一个 teacher；
teacher pool 是独立资源；
teacher 通常作为 inference server 存在。
```

NeMo-RL x-token multi-teacher 的重点是：

```text
每个 batch 可以同时用多个 teacher；
每个 teacher 都 forward；
loss 把多个 teacher 的 KD 聚合；
teacher/student colocated；
teacher full logits 通过 CUDA IPC 给 student。
```

所以二者不是同一个东西：

```text
verl / NeMo MOPD:
  routing 多 teacher，on-policy rollout，teacher 给 sampled-token logprob。

NeMo x-token multi-teacher:
  ensemble/aggregation 多 teacher，off-policy dataset，teacher 给 full-vocab logits。
```

用户问题中的"共卡多 teacher 循环 offload"对应的是：

```text
NeMo x-token off-policy distillation
```

不是：

```text
NeMo MOPD / verl MOPD
```



## 15. 用一张表总结


| 路径                                  | 是否 on-policy | teacher 数量 | tokenizer 要求        | teacher 输出                     | 资源模型                                                    |
| ----------------------------------- | ------------ | ---------- | ------------------- | ------------------------------ | ------------------------------------------------------- |
| `distillation.py` 普通 OPD            | 是            | 单 teacher  | 必须同 vocab           | top-k logits                   | student/teacher 可 colocated，teacher 用完 offload          |
| NeMo MOPD                           | 是            | 多 teacher  | 未体现 cross-tokenizer | sampled-token logprob          | non-colocated teacher worker groups                     |
| `xtoken_off_policy_distillation.py` | 否            | 多 teacher  | 支持 cross-tokenizer  | full-vocab logits via CUDA IPC | student + teachers 共卡，逐个 teacher onload/forward/offload |




## 16. 最终理解

如果只问：

```text
在共卡情况下，多 teacher 是咋部署的？
```

答案是：

```text
在 x-token multi-teacher off-policy distillation 中：
  是的，一个共享 GPU pool；
  teacher 逐个 onload/forward/offload；
  其它 teacher 参数 offload；
  teacher logits IPC buffer 保留到 student loss 消费；
  最后 student onload 训练。
```

如果问：

```text
cross tokenizer 蒸馏是啥？
```

答案是：

```text
teacher 和 student tokenizer/vocab 不同；
同一文本分别 tokenized；
用 TokenAligner 对齐 token spans；
用 projection matrix 把 student vocab distribution 映射到 teacher vocab；
再在 teacher vocab 空间里做 distillation loss。
```

如果问：

```text
这是不是 MOPD？
```

需要小心：

```text
MOPD 通常指 on-policy rollout + 多 teacher routing；
x-token multi-teacher 是 off-policy dataset + 多 teacher aggregation。
```

两者都涉及多 teacher，但训练语义、资源布局、teacher 输出和 loss 结构都不一样。



## 17. 后续澄清：RL 语境下 OPD / top-k / full-vocab 到底怎么区分

这轮讨论里最容易混的是：

```text
NeMo-RL 里有不止一个东西被叫成 OPD / on-policy distillation。
它们共同点是状态可以来自 student rollout，
但是否算 RL，核心要看 loss / gradient 形式，而不是只看 response 是否在线生成。
```

可以按 loss 重新分成三类。

### 17.1 RL 场合：MOPD / `adv_estimator=opd`

如果只关心 RL 场合，重点是：

```text
docs/about/algorithms/mopd.md
nemo_rl/algorithms/opd.py
nemo_rl/algorithms/advantage_estimator.py
nemo_rl/algorithms/async_utils/trajectory_collector.py
```

这条路径接在 async GRPO / NeMo Gym 上。student rollout 之后，每个 token
只需要 teacher 对 student 实际采样 token 的 logprob：

```text
teacher_logprobs: [B, S]
prev_logprobs:    [B, S]

A_t = sg[ log p_teacher(y_t | s_t) - log p_student(y_t | s_t) ]
```

然后用这个 advantage 进入 policy-gradient / GRPO 风格的训练。

所以这条 RL OPD / MOPD：

```text
不是 full-vocab；
不是 teacher top-k distribution；
只需要 sampled-token logprob；
多 teacher 是按 agent/sample routing，每个样本选一个 teacher；
teacher worker groups 是 non-colocated dedicated resources。
```

单条 32k response 的 teacher signal 量大约是：

```text
32,768 tokens * 4 bytes(fp32) = 131,072 bytes ~= 128 KiB
```

这个量级很小，因为它只传每个位置一个标量。

### 17.2 普通 `run_distillation.py`：on-policy KD，不是 RL trainer

`nemo_rl/algorithms/distillation.py` 这条也常被叫 on-policy distillation，
因为 response 确实是 student 在线 rollout 生成的：

```text
prompt -> student rollout response
teacher 在 prompt + response prefix 上算 logits
student 在这些 on-policy states 上做 KD
```

但它的训练目标不是 RL advantage / policy gradient，而是 top-k KL / KD：

```text
teacher_policy.get_topk_logits(...)
  -> teacher_topk_logits:  [B, S, K]
  -> teacher_topk_indices: [B, S, K]

DistillationLossFn:
  forward / reverse / mixed KL over teacher top-k subset
```

也就是说，这条更准确叫：

```text
online / on-policy logit distillation；
on-policy KD；
不是 reward-based RL；
不是 GRPO/PPO-style RL。
```

关键区别不是 response 是否在线生成，而是梯度形式不同。

普通 top-k KD 的梯度接近：

```text
- sum_v p_teacher(v | s_t) * grad log p_student(v | s_t)
```

而 RL / MOPD 的 sampled-token policy-gradient 形式是：

```text
- A_t * grad log p_student(y_t | s_t)
```

所以 response 在线生成只能说明 state distribution 是 on-policy，
不能单独说明训练算法就是 RL。

这条普通 distillation 不是 full vocab，而是 top-k。仓库示例里常见：

```text
examples/configs/distillation_math.yaml:
  topk_logits_k: 64

examples/nemo_gym/distillation_qwen3_0_6b.yaml:
  topk_logits_k: 16
```

单条 32k 时，如果按 fp32 logits + int64 indices 估算：

```text
K=64:
  32,768 * 64 * (4 + 8) bytes
  = 25,165,824 bytes ~= 24 MiB

K=16:
  32,768 * 16 * (4 + 8) bytes
  = 6,291,456 bytes ~= 6 MiB
```

如果 logits 是 bf16/fp16，则每个 top-k entry 从 12 bytes 降到约 10 bytes，
但数量级不变。

### 17.3 X-token off-policy：full-vocab CUDA IPC，然后 loss 内部 top-k

`nemo_rl/algorithms/xtoken_off_policy_distillation.py` 这条不是 OPD / RL。
它是：

```text
off-policy fixed dataset；
multi-teacher；
支持 cross-tokenizer；
teacher 给 full-vocab logits via CUDA IPC；
student loss 里做 projection / alignment / KL。
```

为什么它当前需要 full-vocab teacher logits？

cross-tokenizer 下：

```text
student vocab V_s != teacher vocab V_t
student token id 和 teacher token id 没有共同含义
student 一个 token 可能对应 teacher 多个 token，反过来也可能
```

因此不能直接拿：

```text
log p_teacher(student_token | prefix)
```

当作 teacher signal。这个量通常没有清晰定义。

当前 x-token loss 要先把 student distribution 投影到 teacher vocab：

```text
p_student over V_s
  -- projection matrix M[V_s, V_t] -->
projected p_student over V_t
```

然后再和 teacher distribution over `V_t` 做 KL。因此它至少需要 teacher 在
teacher vocab 空间上的分布信息。

NeMo-RL 当前实现选择是：

```text
teacher_policy.get_full_logits_ipc(...)
  -> teacher worker forward full-vocab logits
  -> FullLogitsPostProcessor 转 fp32
  -> 写入 persistent CUDA IPC buffer
  -> 返回 IPC handle + buf_idx + TP/CP/vocab shard metadata
  -> student loss 侧 rebuild full logits
  -> loss 内部再选 vocab_topk，比如 8192
  -> projection / alignment / KL
```

这里要注意两点：

```text
1. CUDA IPC 不是把 full tensor 走 CPU / Ray object store / 网络传输。
   大 tensor 保留在同节点 GPU IPC buffer 里，传给 consumer 的主要是 handle
   和 metadata。

2. loss_fn.vocab_topk=8192 是 student loss 侧从 full logits 中再选的
   microbatch-global top-k。它不降低 teacher -> student IPC buffer 的 full-vocab
   显存占用。
```

所以单条 32k full-vocab teacher logits 的 buffer 量是：

```text
S * V * 4 bytes(fp32)
```

例子：

```text
Qwen vocab 151,936:
  32,768 * 151,936 * 4
  = 19,914,260,480 bytes ~= 18.55 GiB / teacher

Llama vocab 128,256:
  32,768 * 128,256 * 4
  = 16,810,524,672 bytes ~= 15.65 GiB / teacher
```

多 teacher 共卡时，teacher 参数会逐个 onload / forward / offload，但各 teacher
的 full-logits IPC buffer 需要保留到 student loss 消费，所以显存压力主要来自：

```text
student training memory
  + sum_i teacher_i full-logits IPC buffer
```

### 17.4 “不 full vocab 就做不了 x-token OPD 吗？”

更准确地说：

```text
不 full vocab，做不了当前实现里的 cross-tokenizer distribution KL。
```

理论上可以设计更便宜的 teacher-side top-k 近似：

```text
teacher 只导出 teacher vocab top-k logits/indices；
student 只投影/比较这些 teacher vocab columns；
loss 变成 top-k 近似 KL。
```

但这会丢掉 teacher tail distribution，loss 语义也不再是当前实现中的
full-vocab teacher distribution 后再内部 top-k/projection/alignment。NeMo-RL 当前
x-token 路径没有先 teacher-side top-k transport，而是 full-vocab CUDA IPC。

### 17.5 最终记忆版

如果只记一张表：

| 场合 | 是否 RL | teacher 输出 | 是否 full vocab | 32k 单条量级 |
| --- | --- | --- | --- | --- |
| MOPD / `adv_estimator=opd` | 是 | sampled-token logprob `[S]` | 否 | `~128 KiB` |
| `run_distillation.py` OPD/KD | 否，on-policy KD | top-k logits + indices `[S,K]` | 否 | `K=64 ~= 24 MiB` |
| x-token off-policy | 否，cross-tokenizer KD | full-vocab logits IPC `[S,V]` | 是 | `~15-19 GiB / teacher` |

所以后续讨论 “OPD 是否支持 full vocab loss” 时要先限定语境：

```text
RL OPD / MOPD:
  sampled-token logprob，不支持/不需要 full vocab。

普通 on-policy distillation:
  top-k KD，不是 full vocab。

x-token off-policy:
  full-vocab CUDA IPC，但它不是 RL OPD。
```
