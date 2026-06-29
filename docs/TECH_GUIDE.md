# 🧑‍💻 Training & Fine-Tuning Technology Glossary
# 🧑‍💻 训练与微调技术术语表

> **Target audience / 目标读者**: Complete newcomers to model training and fine-tuning.
> This guide explains every core technology concept used in the MiniMind-O project.
>
> **目标读者**: 模型训练与微调的完全初学者。
> 本指南解释 MiniMind-O 项目中用到的每一个核心技术概念。

---

## Table of Contents / 目录

- [1. Neural Network Basics / 神经网络基础](#1-neural-network-basics--神经网络基础)
- [2. Transformer Architecture / Transformer 架构](#2-transformer-architecture--transformer-架构)
- [3. Attention Mechanisms / 注意力机制](#3-attention-mechanisms--注意力机制)
- [4. Training Fundamentals / 训练基础](#4-training-fundamentals--训练基础)
- [5. Advanced Optimization / 高级优化](#5-advanced-optimization--高级优化)
- [6. Model Architecture Components / 模型架构组件](#6-model-architecture-components--模型架构组件)
- [7. Multi-Modal Technologies / 多模态技术](#7-multi-modal-technologies--多模态技术)
- [8. Audio Processing / 音频处理](#8-audio-processing--音频处理)
- [9. Distributed Training / 分布式训练](#9-distributed-training--分布式训练)
- [10. Key Concepts in MiniMind-O / MiniMind-O 核心概念](#10-key-concepts-in-minimind-o--minimind-o-核心概念)

---

## 1. Neural Network Basics / 神经网络基础

### 1.1 What is a Neural Network? / 什么是神经网络？

A neural network is a mathematical function inspired by the human brain. It learns patterns from data by adjusting "weights" (numbers).

神经网络是一种受人脑启发的数学函数。它通过调整"权重"（数字）从数据中学习模式。

```
Input → [Neuron 1, Neuron 2, ...] → Output
         ↑ Weights & Biases ↑
         (learned from data)
```

### 1.2 MLP (Multi-Layer Perceptron) / 多层感知机

**The most fundamental neural network architecture.** An MLP is a stack of fully-connected layers where every neuron in one layer connects to every neuron in the next layer.

**最基本的神经网络架构。** MLP 是全连接层的堆叠，其中一层的每个神经元都与下一层的每个神经元相连。

```
Input (dim=512) → Linear(512→2048) → GELU → Linear(2048→512) → Output
                   ↑                 ↑       ↑
                   gate_proj      activation down_proj
```

**Where MLP is used in MiniMind-O / MLP 在 MiniMind-O 中的使用位置:**
- `FeedForward` in `model/model_minimind.py:200` — The core computation in each Transformer block
- `MMAudioProjector` in `model/model_omni.py:95` — Projects audio features into LLM space
- `MMVisionProjector` in `model/model_omni.py:114` — Projects image features into LLM space

```python
# Example: Simple MLP (from model/model_minimind.py)
class FeedForward(nn.Module):
    def __init__(self, config, intermediate_size):
        self.gate_proj = nn.Linear(hidden_size, intermediate_size)  # 768 → 2048
        self.up_proj    = nn.Linear(hidden_size, intermediate_size)  # 768 → 2048
        self.down_proj  = nn.Linear(intermediate_size, hidden_size)  # 2048 → 768
        self.act_fn = ACT2FN['silu']  # SiLU activation

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        #       ↓                    ↓                    ↓
        #   2048 → 768         gate: 768→2048→silu     up: 768→2048
```

### 1.3 Embedding / 嵌入

**Converts discrete tokens (words, IDs) into continuous vectors** that neural networks can process.

**将离散的 token（词、ID）转换为连续向量**，供神经网络处理。

```python
# Token ID 42 → 768-dimensional vector
embedding = nn.Embedding(vocab_size=6400, hidden_size=768)
# "hello" (id=42) → [0.12, -0.34, 0.56, ..., 0.78]  (768 numbers)
```

### 1.4 Linear Layer (Fully Connected) / 线性层（全连接）

A linear transformation: `output = weight @ input + bias`. It's the building block of MLPs.

线性变换：`output = weight @ input + bias`。是 MLP 的基本构建块。

```python
nn.Linear(in_features=768, out_features=2048)
# This has 768 × 2048 = 1,572,864 learnable parameters (weights)
```

---

## 2. Transformer Architecture / Transformer 架构

### 2.1 What is a Transformer? / 什么是 Transformer？

**The backbone architecture behind GPT, LLaMA, Qwen, and MiniMind.** It processes sequences of tokens by repeatedly applying self-attention and feed-forward layers.

**GPT、LLaMA、Qwen 和 MiniMind 的骨干架构。** 通过反复应用自注意力和前馈层来处理 token 序列。

```
┌─────────────────────────────────────────┐
│           Transformer Block              │
│                                         │
│  Input → RMSNorm → Self-Attention → +  │
│                                ↓        │
│           Input ──────────────→ +       │
│                                ↓        │
│           → RMSNorm → FFN (MLP) → +    │
│                                ↓        │
│           Input ──────────────→ +       │
│                                ↓        │
│                               Output    │
└─────────────────────────────────────────┘
          (Repeated N times, N=8 in MiniMind)
```

**Key code location / 关键代码位置:**
- `MiniMindBlock` in `model/model_minimind.py:258` — One Transformer block
- `MiniMindModel` in `model/model_minimind.py:288` — Stack of N blocks

### 2.2 RMSNorm (Root Mean Square Normalization) / 均方根归一化

**A faster alternative to Layer Normalization.** Instead of centering the data (mean=0), it only normalizes by the root mean square. This is used in LLaMA and MiniMind.

**Layer Normalization 的更快替代方案。** 只用均方根归一化，不需要中心化。LLaMA 和 MiniMind 使用此方法。

```python
# Formula / 公式:
# RMSNorm(x) = x / sqrt(mean(x²) + ε) × weight
#
# Where ε (eps) prevents division by zero
# weight is a learnable parameter (one per dimension)

class RMSNorm(nn.Module):
    def forward(self, x):
        return self.weight * x / torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
```

### 2.3 Position Encoding / 位置编码

Transformers don't inherently know token order. Position encoding tells the model WHERE each token is in the sequence.

Transformer 本身不知道 token 的顺序。位置编码告诉模型每个 token 在序列中的**位置**。

#### RoPE (Rotary Position Embedding) / 旋转位置编码

**The state-of-the-art position encoding used in LLaMA, Qwen, and MiniMind.** It rotates query and key vectors by an angle proportional to their position, naturally encoding relative positions.

**LLaMA、Qwen 和 MiniMind 使用的最先进位置编码。** 通过与位置成比例的角度旋转 query 和 key 向量，自然编码相对位置。

```python
# For position p and dimension i:
# θ_i = base^(-2i/d)    (frequency)
# RoPE applies:  q' = q * cos(p·θ) + rotate_half(q) * sin(p·θ)
#
# This encodes position information INTO the attention computation
```

**YaRN (Yet another RoPE extensioN):** A scaling extension to RoPE that allows the model to handle longer sequences than seen during training. MiniMind uses YaRN for 32K context support.

**YaRN:** RoPE 的缩放扩展，允许模型处理比训练时更长的序列。MiniMind 使用 YaRN 支持 32K 上下文。

### 2.4 Pre-Norm vs Post-Norm / 前归一化 vs 后归一化

**Pre-Norm** (used in MiniMind/LLaMA): Apply normalization BEFORE each sub-layer (attention, FFN). More stable for deep models.

**前归一化**（MiniMind/LLaMA 使用）：在每个子层之前应用归一化。对深层模型更稳定。

```
Pre-Norm:   x → Norm → SubLayer → + residual → out
Post-Norm:  x → SubLayer → + residual → Norm → out
```

---

## 3. Attention Mechanisms / 注意力机制

### 3.1 Self-Attention / 自注意力

**The core innovation of Transformers.** Each token "attends to" (looks at) all other tokens to understand context.

**Transformer 的核心创新。** 每个 token "关注"所有其他 token 以理解上下文。

```python
# Simplified formula / 简化公式:
# Attention(Q, K, V) = softmax(Q·K^T / sqrt(d)) · V
#
# Q (Query): "What am I looking for?"
# K (Key):   "What do I contain?"
# V (Value): "What information do I provide?"
# sqrt(d):   Scaling factor (d = head dimension)
```

### 3.2 GQA (Grouped-Query Attention) / 分组查询注意力

**An efficiency optimization over standard Multi-Head Attention (MHA).** Multiple query heads share the same key-value heads, reducing memory usage.

**标准多头注意力（MHA）的效率优化。** 多个查询头共享相同的键值头，减少内存使用。

```
Standard MHA: 8 query heads, 8 KV heads  (full capacity)
MQA:          8 query heads, 1 KV head    (extreme sharing)
GQA:          8 query heads, 4 KV heads   (balanced) ← MiniMind uses this
              (n_rep = 8/4 = 2, each KV head shared by 2 query heads)
```

**Code location / 代码位置:** `Attention` class in `model/model_minimind.py:140`

### 3.3 Flash Attention / 闪速注意力

**A hardware-optimized attention implementation** that is dramatically faster and uses less memory than standard attention. PyTorch's `scaled_dot_product_attention` automatically uses it.

**硬件优化的注意力实现**，比标准注意力快得多且内存占用更少。PyTorch 的 `scaled_dot_product_attention` 自动使用它。

```python
# Flash Attention is automatically used when:
# 1. seq_len > 1 (not single-token generation)
# 2. Training or prefill (not causal-masked generation)
# 3. No custom attention mask

output = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout, is_causal=True)
```

---

## 4. Training Fundamentals / 训练基础

### 4.1 Loss Function / 损失函数

**Measures how wrong the model's prediction is.** The training goal is to minimize this loss.

**衡量模型预测有多"错"。** 训练目标是最小化此损失。

#### Cross-Entropy Loss / 交叉熵损失

**The standard loss for classification and next-token prediction.** It measures the difference between predicted probability distribution and the true label.

**分类和下一 token 预测的标准损失。** 衡量预测概率分布与真实标签之间的差异。

```python
loss = CrossEntropyLoss(predicted_logits, target_tokens)
# For each position:
#   - Model outputs logits (unnormalized scores) for all 6400 vocab tokens
#   - True label is one token (e.g., "hello" = token 42)
#   - Loss = -log(softmax(logits)[42])
#   - Higher loss = more wrong = more room to improve
```

**In MiniMind-O, two losses are computed / 在 MiniMind-O 中计算两个损失:**
- `text_loss`: CrossEntropy on text token predictions (LLM output)
- `audio_loss`: CrossEntropy on 8-layer Mimi code predictions (Talker output)

### 4.2 Backpropagation / 反向传播

**The algorithm that computes gradients** (how much each weight contributes to the loss). It's like "blaming" each weight for the error.

**计算梯度的算法**（每个权重对损失的贡献程度）。就像为错误"归咎"每个权重。

```
Forward:   Input → Model → Prediction → Loss
                                         ↓
Backward:  Gradient of Loss w.r.t. each weight ← Chain Rule
                                         ↓
Update:    weight = weight - learning_rate × gradient
```

### 4.3 Gradient Accumulation / 梯度累积

**Simulates a larger batch size when GPU memory is limited.** Instead of updating weights after each batch, gradients are accumulated over N steps, then one update is performed.

**在 GPU 内存有限时模拟更大的 batch size。** 不是每个 batch 后更新权重，而是累积 N 步的梯度，然后执行一次更新。

```python
# With accumulation_steps=4:
# Step 1: loss.backward() → gradients accumulated
# Step 2: loss.backward() → gradients accumulated
# Step 3: loss.backward() → gradients accumulated
# Step 4: loss.backward() → gradients accumulated
#         optimizer.step() → weights updated (once)
#         optimizer.zero_grad() → reset gradients
```

### 4.4 Gradient Clipping / 梯度裁剪

**Prevents exploding gradients** by capping the total gradient norm. If gradients get too large, training becomes unstable.

**通过限制总梯度范数来防止梯度爆炸。** 如果梯度太大，训练会变得不稳定。

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
# If total gradient norm > 1.0, scale ALL gradients down proportionally
```

---

## 5. Advanced Optimization / 高级优化

### 5.1 AdamW Optimizer / AdamW 优化器

**The standard optimizer for LLM training.** It adapts the learning rate for each weight individually using momentum and variance estimates.

**LLM 训练的标准优化器。** 使用动量和方差估计为每个权重自适应调整学习率。

```python
optimizer = optim.AdamW(model.parameters(), lr=5e-4)
# Key parameters:
#   lr:         Learning rate (5e-4 = 0.0005)
#   betas:      Momentum coefficients (default 0.9, 0.999)
#   weight_decay: L2 regularization (prevents overfitting)
```

### 5.2 Learning Rate Schedule / 学习率调度

**Changes the learning rate during training.** MiniMind uses **Cosine Annealing** — starting high and smoothly decreasing.

**在训练过程中改变学习率。** MiniMind 使用**余弦退火** — 从高开始平滑下降。

```
Learning Rate
    ↑
1.0 │ ╲
    │   ╲
    │    ╲
0.5 │     ╲
    │       ╲
    │         ╲____
0.1 │               ────────
    └──────────────────────→ Steps
    0%                100%

Formula: lr = base_lr × (0.1 + 0.45 × (1 + cos(π × step/total_steps)))
Start: lr × 1.0    End: lr × 0.1
```

### 5.3 Mixed Precision (AMP) / 混合精度训练

**Uses lower precision (float16/bfloat16) for most operations** to speed up training and reduce memory, while keeping critical operations in float32.

**大多数操作使用低精度（float16/bfloat16）**来加速训练和减少内存，同时保持关键操作为 float32。

```
bfloat16: Recommended for A100, RTX 3090/4090 (Ampere+ GPUs)
          8 exponent bits, 7 mantissa bits
          No GradScaler needed

float16:  For older GPUs (V100, RTX 2080)
          5 exponent bits, 10 mantissa bits
          Needs GradScaler to prevent underflow

Code: torch.cuda.amp.autocast(dtype=torch.bfloat16)
```

### 5.4 Teacher Forcing / 教师迫力

**Training technique for sequence models.** The model receives the GROUND TRUTH token as input at each step, rather than its own (potentially wrong) prediction.

**序列模型的训练技术。** 模型在每一步接收**真实标签**作为输入，而不是自己的（可能错误的）预测。

```
Training (Teacher Forcing):
  Step 1: Input="The" → Target="cat"
  Step 2: Input="cat"  → Target="sat"
  Step 3: Input="sat"  → Target="on"
  (Always using ground truth as next input)

Inference (No Teacher Forcing):
  Step 1: Input="The" → Predict="cat"  → use prediction
  Step 2: Input="cat" → Predict="sat"  → use prediction
  Step 3: Input="sat" → Predict="on"   → use prediction
```

### 5.5 Scheduled Sampling / 计划采样

**Bridges the gap between teacher forcing and real inference.** During training, randomly replaces some ground-truth inputs with the model's own predictions, teaching it to recover from errors.

**弥合教师强制和真实推理之间的差距。** 训练时随机将部分真实输入替换为模型自己的预测，教会它从错误中恢复。

```python
# 5% of the time, replace input tokens with random tokens
if random() < scheduled_sampling_prob:
    input_token = random.randint(0, vocab_size)  # model's prediction
# This reduces "exposure bias" — the mismatch between training and inference
```

---

## 6. Model Architecture Components / 模型架构组件

### 6.1 SwiGLU Activation / SwiGLU 激活函数

**An improved activation function used in LLaMA and MiniMind.** It uses a gating mechanism:

**LLaMA 和 MiniMind 使用的改进激活函数。** 使用门控机制：

```
SwiGLU(x) = down_proj(silu(gate_proj(x)) × up_proj(x))
                    ↑         ↑                ↑
                  2048→768  768→2048→silu     768→2048
                             (gate)          (value)

silu(x) = x × sigmoid(x)  =  x / (1 + e^(-x))
```

### 6.2 MoE (Mixture of Experts) / 混合专家

**A technique to increase model capacity without proportional compute increase.** Instead of one big FFN, there are N smaller "expert" FFNs, and a router selects the top-K experts for each token.

**在不成比例增加计算量的情况下增加模型容量的技术。** 用 N 个较小的"专家" FFN 替代一个大的 FFN，路由器为每个 token 选择 top-K 个专家。

```
Input token → Router → Selects Expert 2 and Expert 3 (top-2)
                          ↓                    ↓
                      Expert 1              Expert 2    Expert 3    Expert N
                      (not used)            (active)   (active)   (not used)
                          ↓                    ↓
                      Output = weighted_sum(active_expert_outputs)

In MiniMind-O: 4 experts, top-1 routing (only 1 expert per token)
```

**Load Balancing Auxiliary Loss / 负载均衡辅助损失:**
Encourages the router to distribute tokens evenly across experts (prevents one expert from being overloaded).

鼓励路由器在专家之间均匀分配 token（防止一个专家过载）。

```python
# MiniMind-O uses top-1 routing (num_experts_per_tok=1)
# aux_loss = num_experts × coef × (load × avg_score).sum()
# coef = 5e-4 (very small, prevents aux loss from dominating)
```

**Code location / 代码位置:** `MOEFeedForward` in `model/model_minimind.py:212`

### 6.3 Weight Tying / 权重共享

**The input embedding layer and output prediction layer share the same weight matrix.** This reduces parameter count and often improves performance.

**输入嵌入层和输出预测层共享同一个权重矩阵。** 减少参数量并通常提升性能。

```python
# In MiniMind:
self.model.embed_tokens.weight = self.lm_head.weight  # same tensor
# Input:  token_id → embedding vector (using weight W)
# Output: hidden_state → logits (using W^T)
```

### 6.4 KV Cache / 键值缓存

**Optimization for autoregressive generation.** During text generation, previously computed key/value vectors are cached and reused, avoiding redundant computation.

**自回归生成的优化。** 文本生成时，缓存并复用之前计算的 key/value 向量，避免冗余计算。

```python
# Without KV cache: O(n²) compute for n tokens
# With KV cache:    O(n) compute per new token
# Only the new token's Q/K/V is computed; old K/V are from cache
```

---

## 7. Multi-Modal Technologies / 多模态技术

### 7.1 Vision Encoder (SigLIP2) / 视觉编码器

**Converts images into feature vectors** that the language model can understand. SigLIP2 is a vision-language model that outputs 64 patch tokens per image.

**将图像转换为语言模型可以理解的特征向量。** SigLIP2 是视觉-语言模型，每张图像输出 64 个 patch token。

```
Image (256×256×3) → SigLIP2 → 64 tokens × 768 dim
                                 ↓
                    Vision Projector (MLP) → 64 tokens × 768 dim (LLM space)
                                 ↓
                    Injected into text sequence at <image> positions
```

### 7.2 Audio Encoder (SenseVoice) / 音频编码器

**Converts raw audio (waveform) into feature vectors.** SenseVoice is a Conformer-based encoder that outputs fbank features.

**将原始音频（波形）转换为特征向量。** SenseVoice 是基于 Conformer 的编码器，输出 fbank 特征。

```
Audio (16kHz waveform) → SenseVoice → fbank features (T frames × 560 dim)
                                                         ↓
                                          Audio Projector (MLP) → hidden_states
                                                         ↓
                                          Injected at </think> token positions
```

### 7.3 Projector (MLP Bridge) / 投影器（MLP 桥接）

**Projects features from encoder space into LLM hidden space.** Since different encoders produce different dimensional features, the projector bridges the gap.

**将特征从编码器空间投影到 LLM 隐藏空间。** 由于不同编码器产生不同维度的特征，投影器弥合了差距。

```
Audio Encoder Output:  560-dim  → MMAudioProjector → 768-dim (LLM hidden)
Vision Encoder Output: 768-dim  → MMVisionProjector → 768-dim (LLM hidden)

Both projectors use: LayerNorm → Linear → GELU → Linear
```

### 7.4 Thinker–Talker Architecture / Thinker-Talker 架构

**MiniMind-O's key architectural innovation.** Two decoupled paths handle different responsibilities:

**MiniMind-O 的核心架构创新。** 两条解耦的路径处理不同的职责:

```
┌──────────────────────────────────────────────────────────────┐
│                    Thinker (Language Model)                   │
│  Input: text + audio features + image features               │
│  Output: text logits + bridge_states (intermediate hidden)   │
│  Role: Understanding, reasoning, text generation             │
└────────────────────────┬─────────────────────────────────────┘
                         │ bridge_states (middle layer output)
                         ▼
┌──────────────────────────────────────────────────────────────┐
│                    Talker (Audio Decoder)                     │
│  Input: bridge_states + audio codebook embeddings            │
│  Output: 8-layer Mimi code predictions                       │
│  Role: Speech synthesis, voice cloning, streaming            │
└──────────────────────────────────────────────────────────────┘
```

### 7.5 Bridge Layer / 桥接层

**The intermediate layer of the Thinker whose hidden states are fed to the Talker.** Not the first layer (too shallow, not enough semantics) and not the last layer (too shaped by LM head). The middle layer balances context fusion and semantic richness.

**Thinker 的中间层，其隐藏状态被送入 Talker。** 不是第一层（太浅，语义不够）也不是最后一层（被 LM head 过度塑形）。中间层平衡了上下文融合和语义丰富性。

```python
bridge_layer = num_hidden_layers // 2 - 1  # Default: layer 3 of 8
# Thinker: layers[0] → layers[1] → ... → layers[3] → ... → layers[7]
#                                        ↑ bridge
#                                        ↓
#                                   Talker receives here
```

---

## 8. Audio Processing / 音频处理

### 8.1 Mimi Codec / Mimi 编解码器

**Converts audio waveforms to discrete tokens and back.** Like a "zipper" for audio — compresses continuous audio into discrete codes.

**将音频波形转换为离散 token 并转换回来。** 像音频的"拉链" — 将连续音频压缩为离散代码。

```
Audio (24kHz waveform) → Mimi Encoder → 8 layers of codes (12.5 Hz)
                                         ↓
                                   8 codebooks × T timesteps
                                         ↓
Mimi Decoder ← 8 layers of codes ← Model generates these
     ↓
Audio (24kHz waveform)
```

**Key parameters / 关键参数:**
- `audio_vocab_size = 2112` (2048 codes + 64 special tokens)
- `num_codebooks = 8` (8 parallel prediction layers)
- `frame_rate = 12.5 Hz` (12.5 frames per second of audio)

### 8.2 fbank (Filter Bank) Features / 滤波器组特征

**A compressed representation of audio** that mimics human hearing. Each frame represents ~25ms of audio with 560 frequency bands.

**音频的压缩表示**，模拟人类听觉。每帧表示约 25ms 的音频，有 560 个频段。

```
Raw Audio (16kHz) → fbank extraction → (T frames × 560 features)
                                         ↓
                                    SenseVoice processes this
                                         ↓
                                    Output: (T frames × 560 features)
```

### 8.3 SpecAugment / 频谱增强

**Data augmentation in the frequency-time domain.** Randomly masks frequency bands and time steps to prevent overfitting.

**频域-时域的数据增强。** 随机遮蔽频带和时间步以防止过拟合。

```
Original:        After Freq Mask:    After Time Mask:
████████████     ██░░░░████████     ████████████
████████████     ██░░░░████████     ████████████
████████████     ██████████████     ████░░░░░░██
████████████     ██████████████     ████░░░░░░██
████████████     ██████████████     ████████████
   ↑                  ↑                  ↑
Frequency axis    Random freq band   Random time steps
Time axis ──→     zeroed out         zeroed out
```

### 8.4 Data Augmentation for Audio / 音频数据增强

MiniMind-O applies 7 types of augmentation to improve robustness:

MiniMind-O 应用 7 种增强类型以提高鲁棒性:

| Augmentation / 增强 | Effect / 效果 | Probability / 概率 |
|---|---|---|
| Speed change / 变速 | 0.7x–1.6x playback speed | 50% |
| Gaussian noise / 高斯噪声 | Simulate background noise | 30% |
| Volume change / 音量变化 | 0.8–1.2x amplitude | 30% |
| Time mask / 时间遮蔽 | Zero out 250ms segment | 20% |
| Low-pass filter / 低通滤波 | Simulate telephone quality | 20% |
| Reverb / 混响 | Simulate room echo | 30% |
| Pink noise / 粉红噪声 | 1/f environmental noise | 20% |

---

## 9. Distributed Training / 分布式训练

### 9.1 DDP (Distributed Data Parallel) / 分布式数据并行

**Training on multiple GPUs simultaneously.** Each GPU processes a different batch of data, and gradients are synchronized across GPUs.

**同时在多个 GPU 上训练。** 每个 GPU 处理不同的数据 batch，梯度在 GPU 之间同步。

```bash
# Launch 4-GPU training / 启动 4 GPU 训练
torchrun --nproc_per_node=4 train_sft_omni.py

# What happens internally / 内部流程:
# GPU 0: processes batch 0, 4, 8, ... → computes gradients
# GPU 1: processes batch 1, 5, 9, ... → computes gradients
# GPU 2: processes batch 2, 6, 10, ... → computes gradients
# GPU 3: processes batch 3, 7, 11, ... → computes gradients
# All GPUs: average gradients → update weights (same result as 1 big batch)
```

### 9.2 torch.compile / PyTorch 编译加速

**JIT (Just-In-Time) compilation** that fuses operations and optimizes the model graph. Can provide 20-30% speedup. First compilation takes a few minutes.

**JIT（即时）编译**，融合操作并优化模型图。可提供 20-30% 的加速。首次编译需要几分钟。

```python
model = torch.compile(model)  # Enable compilation
# After compilation, forward pass is significantly faster
# Note: compiled model has different internal structure
# Need: model._orig_mod to access original model
```

### 9.3 NCCL (NVIDIA Collective Communication Library) / NVIDIA 集合通信库

**The backend communication library for GPU-to-GPU operations** in distributed training. Handles gradient all-reduce, broadcast, and other collective operations.

**分布式训练中 GPU 间操作的后端通信库。** 处理梯度 all-reduce、广播和其他集合操作。

```python
dist.init_process_group(backend="nccl")
# NCCL is optimized for NVIDIA GPUs
# Alternative: "gloo" (CPU-only, slower)
```

---

## 10. Key Concepts in MiniMind-O / MiniMind-O 核心概念

### 10.1 9-Channel Input / 9 路输入

**MiniMind-O's unique input format.** Each training sample has 9 parallel channels:

**MiniMind-O 的独特输入格式。** 每个训练样本有 9 个并行通道:

```
input_ids shape = (9, T)

Channel 0-7: 8 audio codebook layers (Mimi codes)
Channel 8:   text token IDs

Each channel has the same sequence length T.
At each time step, the model sees 8 audio codes + 1 text token simultaneously.
```

### 10.2 Multi-Token Prediction (MTP) / 多 token 预测

**Talker predicts 8 audio codebook layers simultaneously at each time step.** Instead of generating one code at a time (autoregressive), it generates all 8 layers in parallel using shared weights + layer-specific adapters.

**Talker 在每个时间步同时预测 8 个音频码本层。** 不是一次生成一个代码（自回归），而是使用共享权重 + 层特定适配器并行生成所有 8 层。

```
Shared base:     Linear(hidden → vocab)        — same for all 8 layers
Adapter layer 0: Linear(hidden → 256) → GELU → Linear(256 → vocab)
Adapter layer 1: Linear(hidden → 256) → GELU → Linear(256 → vocab)
...
Adapter layer 7: Linear(hidden → 256) → GELU → Linear(256 → vocab)

Output: base_output + adapter_i(hidden) for each layer i
```

### 10.3 Voice Cloning / 音色克隆

**In-context voice cloning without fine-tuning.** The model takes reference audio codes as prefix context, and the Talker generates speech in that voice.

**无需微调的上下文内音色克隆。** 模型将参考音频代码作为前缀上下文，Talker 以该音色生成语音。

```
Input: [speaker_embedding] + [reference_audio_codes] + [text_tokens]
                                          ↓
                          Talker conditions on these
                                          ↓
Output: [generated_audio_codes] in the reference voice
```

### 10.4 Streaming Generation / 流式生成

**Audio tokens are generated incrementally** and decoded in real-time. The user doesn't need to wait for the entire response to finish.

**音频 token 增量生成并实时解码。** 用户不需要等待整个响应完成。

```
Text tokens:    [The] [cat] [sat] [on] [the] [mat] [EOS]
Audio codes:    [═══] [═══] [═══] [═══] [═══] [═══]
                  ↓     ↓     ↓     ↓     ↓     ↓
Decoder:     24kHz audio stream (play as generated)
```

### 10.5 Barge-in / 打断

**Real-time interruption.** When the model is generating speech, the user can start talking, and the system detects this via VAD (Voice Activity Detection) and stops generation.

**实时打断。** 模型正在生成语音时，用户可以开始说话，系统通过 VAD（语音活动检测）检测到并停止生成。

```
State Machine / 状态机:
  listening → speech_start → speaking → (silence timeout) → listening
      ↑                                                    │
      └──── interrupt (barge-in) ◀── generating state ─────┘
```

### 10.6 Freeze Strategy / 冻结策略

**Controlling which parts of the model are trainable** during fine-tuning. This is crucial for transfer learning.

**控制微调期间模型的哪些部分可训练。** 这对迁移学习至关重要。

```python
# freeze_backbone='none':  All layers trainable (full fine-tuning)
# freeze_backbone='all':   Only audio/vision adapters trainable
# freeze_backbone='last1': All except last layer frozen
#
# mode='all':         Train all modules
# mode='audio_proj':  Only train audio projector
# mode='vision_proj': Only train vision projector
```

---

## Glossary Quick Reference / 术语速查

| Term / 术语 | Chinese / 中文 | One-Line Description / 一句话描述 |
|---|---|---|
| MLP | 多层感知机 | Stack of fully-connected layers / 全连接层堆叠 |
| Transformer | 变换器 | Self-attention + FFN architecture / 自注意力+前馈架构 |
| Attention | 注意力 | Token-to-token relevance scoring / token 间相关性评分 |
| GQA | 分组查询注意力 | Shared KV heads for efficiency / 共享 KV 头提高效率 |
| RoPE | 旋转位置编码 | Position encoding via rotation / 通过旋转编码位置 |
| RMSNorm | 均方根归一化 | Faster normalization / 更快的归一化 |
| MoE | 混合专家 | Sparse FFN routing / 稀疏前馈路由 |
| SwiGLU | SwiGLU 激活 | Gated activation function / 门控激活函数 |
| AdamW | AdamW 优化器 | Adaptive learning rate optimizer / 自适应学习率优化器 |
| Cosine LR | 余弦学习率 | Smooth LR decay / 平滑学习率衰减 |
| AMP | 混合精度 | float16/bfloat16 training / 低精度训练 |
| DDP | 分布式数据并行 | Multi-GPU training / 多 GPU 训练 |
| Teacher Forcing | 教师迫力 | Use ground truth as input / 使用真实标签作为输入 |
| KV Cache | 键值缓存 | Cache attention KV for speed / 缓存注意力 KV 加速 |
| SpecAugment | 频谱增强 | Frequency/time masking / 频域/时域遮蔽 |
| fbank | 滤波器组 | Audio frequency features / 音频频域特征 |
| Mimi Codec | Mimi 编解码器 | Audio ↔ discrete codes / 音频↔离散代码 |
| Thinker | 思考器 | Language understanding module / 语言理解模块 |
| Talker | 说话者 | Speech generation module / 语音生成模块 |
| Bridge | 桥接 | Thinker→Talker connection / 思考器→说话者连接 |
| Barge-in | 打断 | Real-time conversation interruption / 实时对话打断 |

---

*This guide is maintained alongside the MiniMind-O codebase. For architecture diagrams, see [ARCHITECTURE.md](./ARCHITECTURE.md).*

*本指南与 MiniMind-O 代码库同步维护。架构图表请参见 [ARCHITECTURE.md](./ARCHITECTURE.md)。*
