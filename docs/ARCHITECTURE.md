# 📐 MiniMind-O Architecture & Flow Diagrams
# 📐 MiniMind-O 架构与流程图

> All diagrams use [Mermaid](https://mermaid-js.github.io/mermaid/) syntax.
> You can render these in GitHub, VS Code (with Mermaid plugin), or any Mermaid-compatible viewer.
>
> 所有图表使用 [Mermaid](https://mermaid-js.github.io/mermaid/) 语法。
> 可在 GitHub、VS Code（安装 Mermaid 插件）或任何兼容 Mermaid 的查看器中渲染。

---

## 1. Overall Architecture / 整体架构

```mermaid
graph TB
    subgraph Input["📥 Input / 输入"]
        TXT["Text Tokens<br/>文本 Token"]
        AUD["Audio Waveform<br/>音频波形 (16kHz)"]
        IMG["Image<br/>图像 (256×256)"]
        SPK["Speaker Embedding<br/>说话人嵌入 (192-dim)"]
    end

    subgraph Encoders["🔧 Frozen Encoders / 冻结编码器"]
        SE["SenseVoice-Small<br/>音频编码器<br/>(~234M params, frozen)"]
        VIE["SigLIP2-base<br/>视觉编码器<br/>(~94M params, frozen)"]
        MIMI["Mimi Codec<br/>音频编解码器<br/>(~96M params, frozen)"]
    end

    subgraph Projectors["🔗 Trainable Projectors / 可训练投影器"]
        AP["MMAudioProjector<br/>音频投影器 (MLP)<br/>512 → 768"]
        VP["MMVisionProjector<br/>视觉投影器 (MLP)<br/>768 → 768"]
    end

    subgraph Thinker["🧠 Thinker (LLM Backbone) / 思考器（LLM 主干）"]
        ET["embed_tokens<br/>嵌入层"]
        D["Dropout"]
        TB["N × MiniMindBlock<br/>Transformer 块<br/>(N=8, hidden=768)"]
        BRIDGE["Bridge Layer<br/>桥接层 (layer 3)"]
        FN["final_norm<br/>最终归一化"]
        LH["lm_head<br/>语言模型头"]
    end

    subgraph Talker["🗣️ Talker (Audio Decoder) / 说话者（音频解码器）"]
        TE["TalkerEmbedding<br/>音频嵌入<br/>(8-codebook)"]
        EP["embed_proj<br/>桥接投影器"]
        CP["codec_proj<br/>音频码投影器"]
        SP["spk_proj<br/>说话人投影器"]
        TTB["4 × MiniMindBlock<br/>Talker Transformer 块"]
        TN["Talker Norm"]
        TH["TalkerHead<br/>(8 parallel adapters)"]
    end

    subgraph Output["📤 Output / 输出"]
        TL["Text Logits<br/>文本预测<br/>(vocab_size=6400)"]
        AL["Audio Logits<br/>8-layer 音频预测<br/>(vocab_size=2112)"]
    end

    %% Encoders
    AUD --> SE
    SE -->|"fbank (T×560)"| AP
    IMG --> VIE
    VIE -->|"64 tokens × 768"| VP

    %% Projectors to Thinker
    AP -->|"hidden_states"| TB
    VP -->|"vision_tokens"| TB
    TXT --> ET
    ET --> D
    D --> TB

    %% Thinker internals
    TB --> BRIDGE
    BRIDGE -->|"bridge_states"| EP
    TB --> FN
    FN --> LH
    LH --> TL

    %% Talker
    MIMI -.->|"8 codebook tokens"| TE
    EP -->|"text_scale=3.0"| TTB
    CP -->|"audio_scale=1.0"| TTB
    SPK --> SP
    SP -->|"speaker condition"| TTB
    TE --> CP
    TTB --> TN
    TN --> TH
    TH --> AL

    %% Styling
    style Input fill:#e8f5e9,stroke:#4caf50
    style Encoders fill:#fff3e0,stroke:#ff9800
    style Projectors fill:#e3f2fd,stroke:#2196f3
    style Thinker fill:#f3e5f5,stroke:#9c27b0
    style Talker fill:#fce4ec,stroke:#e91e63
    style Output fill:#e0f2f1,stroke:#009688
```

### Architecture Summary / 架构概要

| Module / 模块 | Implementation / 实现 | Params / 参数量 | Trainable / 可训练 |
|---|---|---|---|
| Thinker | MiniMind Transformer (8L, d=768) | ~64M | Yes |
| Talker | MiniMind Blocks (4L, d=768) | ~47M | Yes |
| Audio Proj | MLP (512→768) | ~1M | Yes |
| Vision Proj | MLP (768→768) | ~1M | Yes |
| Audio Encoder | SenseVoice-Small | ~234M | **No (frozen)** |
| Vision Encoder | SigLIP2-base | ~94M | **No (frozen)** |
| Speech Codec | Mimi | ~96M | **No (frozen)** |

---

## 2. Forward Pass Sequence / 前向传播序列

```mermaid
sequenceDiagram
    participant Data as Training Data
    participant Enc as Encoders<br/>(SenseVoice + SigLIP2)
    participant Proj as Projectors<br/>(Audio + Vision)
    participant THK as Thinker<br/>(8-layer Transformer)
    participant BRG as Bridge<br/>(Layer 3)
    participant TKR as Talker<br/>(4-layer Transformer)
    participant Loss as Loss<br/>Computation

    Data->>THK: text_ids (9, T)
    Data->>Enc: audio fbank + image

    par Encode Audio
        Enc->>Proj: audio features (T×560)
        Proj->>THK: audio hidden_states (T×768)
    and Encode Vision
        Enc->>Proj: image features (64×768)
        Proj->>THK: vision tokens (64×768)
    end

    THK->>THK: embed_tokens + inject audio/vision
    THK->>THK: MiniMindBlock × 8

    Note over THK,BRG: Layer 3 output saved as bridge_states
    THK->>BRG: hidden_states
    BRG->>TKR: bridge_states

    THK->>THK: Layers 4-7 + final_norm
    THK->>Loss: text_logits (vocab=6400)

    TKR->>TKR: fuse bridge + audio_codes + spk_emb
    TKR->>TKR: MiniMindBlock × 4
    TKR->>Loss: audio_logits (8 × vocab=2112)

    Loss->>Loss: text_loss = CrossEntropy(text)
    Loss->>Loss: audio_loss = CrossEntropy(8 codebooks)
    Loss->>Loss: total_loss = text_loss + audio_loss + aux_loss
```

---

## 3. Training Pipeline Flow / 训练流程

```mermaid
flowchart TD
    START([🚀 Start Training]) --> PARSE["1. Parse Arguments<br/>解析参数"]
    PARSE --> DDP["2. Init DDP<br/>初始化分布式训练"]
    DDP --> SEED["3. Set Random Seed<br/>设置随机种子"]
    SEED --> MODEL["4. Init Model<br/>初始化模型"]
    MODEL --> LOAD{"from_weight?<br/>加载权重?"}

    LOAD -->|"llm"| LLM_W["Load LLM base weights<br/>加载 LLM 基座权重"]
    LOAD -->|"sft_*"| SFT_W["Load fine-tuned weights<br/>加载微调权重"]
    LOAD -->|"none"| RAND["Random init<br/>随机初始化"]

    LLM_W --> FREEZE["5. Apply Freeze Strategy<br/>应用冻结策略"]
    SFT_W --> FREEZE
    RAND --> FREEZE

    FREEZE --> OPTIM["6. Create Optimizer<br/>创建优化器 (AdamW)"]
    OPTIM --> DATA["7. Create Dataset<br/>创建数据集 (OmniDataset)"]
    DATA --> SAMPLER["8. Create DataLoader<br/>创建数据加载器"]
    SAMPLER --> RESUME{"Resume from<br/>checkpoint?"}

    RESUME -->|"Yes"| RESTORE["Restore model + optimizer<br/>恢复模型+优化器状态"]
    RESUME -->|"No"| TRAIN_START
    RESTORE --> TRAIN_START

    TRAIN_START["9. Start Training Loop"] --> EPOCH{"for each epoch"}
    EPOCH --> BATCH{"for each batch"}
    BATCH --> FORWARD["Forward Pass<br/>前向传播"]
    FORWARD --> TEXT_LOSS["Compute text_loss<br/>计算文本损失"]
    TEXT_LOSS --> AUDIO_LOSS["Compute audio_loss<br/>计算音频损失"]
    AUDIO_LOSS --> TOTAL["total = text + audio + aux<br/>总损失"]
    TOTAL --> BACKWARD["Backward + Grad Accum<br/>反向传播+梯度累积"]
    BACKWARD --> CLIP["Gradient Clipping<br/>梯度裁剪"]
    CLIP --> STEP{"accumulation<br/>step done?"}
    STEP -->|"No"| BATCH
    STEP -->|"Yes"| UPDATE["Optimizer Step<br/>优化器更新"]
    UPDATE --> LOG{"Log interval?"}
    LOG -->|"Yes"| PRINT["Print loss, lr, ETA<br/>打印日志"]
    LOG -->|"No"| SAVE{"Save interval?"}
    PRINT --> SAVE
    SAVE -->|"Yes"| CKPT["Save Checkpoint<br/>保存检查点"]
    SAVE -->|"No"| BATCH_END{"More batches?"}
    CKPT --> BATCH_END
    BATCH_END -->|"Yes"| BATCH
    BATCH_END -->|"No"| EPOCH_END{"More epochs?"}
    EPOCH_END -->|"Yes"| EPOCH
    EPOCH_END -->|"No"| CLEANUP["10. Cleanup<br/>清理"]
    CLEANUP --> END([✅ Done])

    style START fill:#c8e6c9
    style END fill:#c8e6c9
    style FORWARD fill:#bbdefb
    style BACKWARD fill:#ffcdd2
    style CKPT fill:#fff9c4
```

---

## 4. Data Pipeline / 数据管道

```mermaid
flowchart LR
    subgraph Raw["Raw Parquet Data / 原始 Parquet 数据"]
        CONV["conversations<br/>对话历史"]
        QAUD["question_audios<br/>用户音频字节"]
        AAUD["answer_audios<br/>助手音频 codes"]
        IMG["image_bytes<br/>图像字节"]
        REF["ref_audios<br/>参考音频 codes"]
        SPK["spk_emb<br/>说话人嵌入"]
    end

    subgraph Process["Processing Steps / 处理步骤"]
        direction TB
        S1["1. Truncate to single turn<br/>截断为单轮对话"]
        S2["2. Load & augment audio<br/>加载+增强音频"]
        S3["3. Load image<br/>加载图像"]
        S4["4. Parse 8-layer audio codes<br/>解析 8 层音频代码"]
        S5["5. Tokenize prompt → input_ids<br/>分词"]
        S6["6. Generate text labels<br/>生成文本标签"]
        S7["7. Generate 8-layer audio labels<br/>生成 8 层音频标签"]
        S8["8. Build 9-channel input<br/>构造 9 路输入"]
        S9["9. Scheduled Sampling<br/>计划采样"]
    end

    subgraph Output["Output Sample / 输出样本"]
        O1["input_ids<br/>(9, T)"]
        O2["text_labels<br/>(T,)"]
        O3["audio_labels<br/>(8, T)"]
        O4["audio_inputs<br/>(1, T, 560)"]
        O5["pixel_values<br/>(dict)"]
        O6["spk_emb<br/>(192,)"]
    end

    CONV --> S1
    QAUD --> S2
    IMG --> S3
    AAUD --> S4
    REF --> S4
    SPK --> S8

    S1 --> S5
    S2 --> S7
    S3 --> S5
    S4 --> S7
    S5 --> S6
    S6 --> S8
    S7 --> S8
    S8 --> S9

    S9 --> O1
    S6 --> O2
    S7 --> O3
    S2 --> O4
    S3 --> O5
    SPK --> O6

    style Raw fill:#fff3e0
    style Process fill:#e3f2fd
    style Output fill:#e8f5e9
```

---

## 5. Inference Flow (Text-to-Speech) / 推理流程（文本转语音）

```mermaid
flowchart TD
    INPUT["📝 User Input<br/>用户输入"] --> TOKENIZE["Tokenize<br/>分词"]
    TOKENIZE --> THINKER

    subgraph THINKER["Thinker Forward / Thinker 前向"]
        T1["embed_tokens"] --> T2["+ audio/image features"]
        T2 --> T3["Transformer × 8"]
        T3 --> T4["bridge_states (layer 3)"]
        T3 --> T5["text_logits"]
    end

    T5 --> SAMPLE["Sample text token<br/>采样文本 token"]
    SAMPLE --> EOS{"EOS token?"}

    EOS -->|"No"| TALKER_IN
    EOS -->|"Yes"| DONE([✅ Generation Complete<br/>生成完成])

    subgraph TALKER_IN["Talker Forward / Talker 前向"]
        TK1["bridge_states → embed_proj"]
        TK2["audio_codes → codec_proj"]
        TK3["speaker_emb → spk_proj"]
        TK1 --> TK4["text×3.0 + audio×1.0 + speaker"]
        TK2 --> TK4
        TK3 --> TK4
        TK4 --> TK5["Transformer × 4"]
        TK5 --> TK6["8 × audio_logits"]
    end

    TK6 --> SAMPLE_A["Sample 8 audio codes<br/>采样 8 个音频代码"]
    SAMPLE_A --> DECODE["Mimi Decoder<br/>Mimi 解码器"]
    DECODE --> STREAM["🔊 Stream 24kHz Audio<br/>流式播放音频"]
    STREAM --> UPDATE_INPUT["Update input buffer<br/>更新输入缓冲区"]
    UPDATE_INPUT --> THINKER

    style INPUT fill:#e8f5e9
    style DONE fill:#c8e6c9
    style THINKER fill:#f3e5f5
    style TALKER_IN fill:#fce4ec
    style STREAM fill:#e0f2f1
```

---

## 6. Thinker-Talker Interaction / Thinker-Talker 交互

```mermaid
graph LR
    subgraph Thinker["Thinker / 思考器"]
        direction TB
        I["Input: text + audio + image"]
        L0["Layer 0"]
        L1["Layer 1"]
        L2["Layer 2"]
        L3["Layer 3 ⭐ Bridge"]
        L4["Layer 4"]
        L5["Layer 5"]
        L6["Layer 6"]
        L7["Layer 7"]
        N["Norm → lm_head → text_logits"]

        I --> L0 --> L1 --> L2 --> L3 --> L4 --> L5 --> L6 --> L7 --> N
    end

    subgraph Talker["Talker / 说话者"]
        direction TB
        E["embed_proj(bridge) × 3.0"]
        C["codec_proj(audio_codes) × 1.0"]
        F["Fuse: E + C + spk_proj"]
        T0["Talker Block 0"]
        T1["Talker Block 1"]
        T2["Talker Block 2"]
        T3["Talker Block 3"]
        H["TalkerHead → 8 × audio_logits"]

        E --> F
        C --> F
        F --> T0 --> T1 --> T2 --> T3 --> H
    end

    L3 -->|"bridge_states<br/>(semantic info)"| E
    N -->|"text output"| TEXT_OUT["📝 Text Response"]
    H -->|"8 codebook codes"| AUD_OUT["🔊 Audio Output"]

    style Thinker fill:#f3e5f5,stroke:#9c27b0
    style Talker fill:#fce4ec,stroke:#e91e63
```

---

## 7. 9-Channel Input Layout / 9 路输入布局

```mermaid
graph TB
    subgraph InputLayout["input_ids = (9, T)"]
        direction LR
        CH0["Ch 0: audio_layer_0<br/>音频码本层 0"]
        CH1["Ch 1: audio_layer_1<br/>音频码本层 1"]
        CH2["Ch 2: audio_layer_2<br/>音频码本层 2"]
        CH3["Ch 3: audio_layer_3<br/>音频码本层 3"]
        CH4["Ch 4: audio_layer_4<br/>音频码本层 4"]
        CH5["Ch 5: audio_layer_5<br/>音频码本层 5"]
        CH6["Ch 6: audio_layer_6<br/>音频码本层 6"]
        CH7["Ch 7: audio_layer_7<br/>音频码本层 7"]
        CH8["Ch 8: text_tokens<br/>文本 Token"]
    end

    subgraph Labels["Labels / 标签"]
        direction LR
        TL["text_labels (T,)<br/>文本标签<br/>-100 = ignore"]
        AL["audio_labels (8, T)<br/>音频标签<br/>-100 = ignore"]
    end

    CH0 & CH1 & CH2 & CH3 & CH4 & CH5 & CH6 & CH7 -->|"Talker<br/>predicts"| AL
    CH8 -->|"Thinker<br/>predicts"| TL

    style InputLayout fill:#e3f2fd
    style Labels fill:#fff3e0
```

---

## 8. Loss Computation / 损失计算

```mermaid
flowchart TD
    subgraph Forward["Forward Pass Output / 前向传播输出"]
        TEXT_LOGITS["text_logits<br/>(B, T, 6400)"]
        AUDIO_LOGITS["audio_logits<br/>8 × (B, T, 2112)"]
    end

    subgraph TextLoss["Text Loss / 文本损失"]
        TL1["CrossEntropy(text_logits, text_labels)"]
        TL2["Mask: only assistant tokens<br/>掩码: 仅助手回复部分"]
        TL3["text_loss = masked_mean"]
        TL1 --> TL2 --> TL3
    end

    subgraph AudioLoss["Audio Loss / 音频损失"]
        AL1["For each codebook i (0-7):"]
        AL2["CrossEntropy(audio_logits[i], audio_labels[i])"]
        AL3["Weight: ×10 for stop_token (2050)<br/>停止 token 权重 ×10"]
        AL4["audio_loss = mean over 8 codebooks"]
        AL1 --> AL2 --> AL3 --> AL4
    end

    subgraph AuxLoss["Auxiliary Loss / 辅助损失"]
        AUX["MoE load balancing loss<br/>MoE 负载均衡损失<br/>coef = 5e-4"]
    end

    TEXT_LOGITS --> TL1
    AUDIO_LOGITS --> AL2

    TL3 --> TOTAL["total_loss = (text + audio + aux) / accumulation_steps"]
    AL4 --> TOTAL
    AUX --> TOTAL

    TOTAL --> BACKWARD["Backward Pass<br/>反向传播"]

    style Forward fill:#e3f2fd
    style TextLoss fill:#f3e5f5
    style AudioLoss fill:#fce4ec
    style AuxLoss fill:#fff3e0
```

---

## 9. Freeze Strategy Visualization / 冻结策略可视化

```mermaid
graph LR
    subgraph mode_all["mode='all' / 全量训练"]
        direction TB
        A1["Thinker ✅"] 
        A2["Talker ✅"]
        A3["Audio Proj ✅"]
        A4["Vision Proj ✅"]
        A5["Audio Encoder ❄️"]
        A6["Vision Encoder ❄️"]
    end

    subgraph mode_audio["mode='audio_proj' / 仅音频投影"]
        direction TB
        B1["Thinker ❄️"]
        B2["Talker ❄️"]
        B3["Audio Proj ✅"]
        B4["Vision Proj ❄️"]
        B5["Audio Encoder ❄️"]
        B6["Vision Encoder ❄️"]
    end

    subgraph mode_vision["mode='vision_proj' / 仅视觉投影"]
        direction TB
        C1["Thinker ❄️"]
        C2["Talker ❄️"]
        C3["Audio Proj ❄️"]
        C4["Vision Proj ✅"]
        C5["Audio Encoder ❄️"]
        C6["Vision Encoder ❄️"]
    end

    style mode_all fill:#e8f5e9
    style mode_audio fill:#fff3e0
    style mode_vision fill:#e3f2fd
```

✅ = Trainable / 可训练 &nbsp;&nbsp; ❄️ = Frozen / 冻结

---

## 10. Real-time Interaction State Machine / 实时交互状态机

```mermaid
stateDiagram-v2
    [*] --> Listening

    Listening --> Speaking: speech detected<br/>检测到语音
    Speaking --> Listening: silence timeout<br/>静音超时
    Speaking --> Generating: speech ends<br/>语音结束
    Generating --> Listening: barge-in detected<br/>检测到打断
    Generating --> Listening: generation complete<br/>生成完成

    state Speaking {
        [*] --> Collecting
        Collecting --> Collecting: more audio chunks<br/>更多音频块
        Collecting --> [*]: min silence reached<br/>达到最小静音
    }

    state Generating {
        [*] --> Prefill
        Prefill --> Streaming: start token generation<br/>开始 token 生成
        Streaming --> Streaming: yield text + audio<br/>产出文本+音频
        Streaming --> [*]: EOS or max tokens<br/>EOS 或最大 token
    }
```

---

*These diagrams are maintained alongside the MiniMind-O codebase. For technology explanations, see [TECH_GUIDE.md](./TECH_GUIDE.md).*

*这些图表与 MiniMind-O 代码库同步维护。技术术语解释请参见 [TECH_GUIDE.md](./TECH_GUIDE.md)。*
