# ══════════════════════════════════════════════════════════════════════════════
# MiniMind-O 多模态数据集 / Omni Multi-Modal Dataset
#
# ── 数据格式 / Data Format ──
#   Parquet 文件，每行包含：
#   Parquet files, each row contains:
#     conversations:  JSON 对话历史 / Chat history
#     question_audios: 用户侧音频字节 / User-side audio bytes
#     answer_audios:  助手侧音频 tokens / Assistant-side audio tokens (Mimi codes)
#     image_bytes:    图像字节 / Image bytes
#     ref_audios:     参考音频 tokens (说话人风格) / Reference audio tokens
#     spk_emb:        说话人嵌入 / Speaker embedding
#
# ── 训练协议 / Training Protocol ──
#   每条数据 = 1 个 (user, assistant) 对话轮次
#   Each data = 1 conversation turn
#   - 语音输入: user 说一句话 → audio → fbank → audio_proj → LLM
#   - 语音输出: LLM 输出 → talker (8-codebook Mimi) → audio tokens → 解码成波形
#   - 文本输入: user 打字 → text tokens → LLM
#   - 文本输出: LLM → text tokens → 打印
#
# ── 9路输入布局 / 9-Channel Input Layout ──
#   input_ids shape = (9, T)
#   [0..7]: 8-layer audio code predictions (autoregressive teacher forcing)
#   [8]:    text token IDs
#
# ══════════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  TODO: 数据集改造清单 / Dataset Adaptation Checklist:                    ║
# ╠═══════════════════════════════════════════════════════════════════════════╣
# ║                                                                          ║
# ║  1. 适配新音频编解码器 / Adapt to New Audio Codec:                       ║
# ║     - Mimi (当前, 8 codebooks) -> DAC (1 codebook)                      ║
# ║     - Mimi (current, 8 codebooks) -> DAC (1 codebook)                   ║
# ║     - 修改 audio_codes_8layers 的解析逻辑                               ║
# ║     - Modify audio_codes_8layers parsing logic                         ║
# ║     - 修改 audio_vocab_size (Mimi=2112, DAC=1024 等)                   ║
# ║     - Modify audio_vocab_size (Mimi=2112, DAC=1024 etc.)               ║
# ║     - 修改 audio_labels 的维度 (8 layers -> 1 layer)                    ║
# ║     - Modify audio_labels dimensions (8 layers -> 1 layer)              ║
# ║                                                                          ║
# ║  2. 适配新音频编码器 / Adapt to New Audio Encoder:                       ║
# ║     - SenseVoice (fbank 560-dim) -> Whisper (80-dim mel)               ║
# ║     - SenseVoice (fbank 560-dim) -> Whisper (80-dim mel)                ║
# ║     - 修改 load_audio_inputs() 中的特征提取                             ║
# ║     - Modify feature extraction in load_audio_inputs()                  ║
# ║     - 修改 augment_mel() 中的频率维度                                   ║
# ║     - Modify frequency dimension in augment_mel()                       ║
# ║                                                                          ║
# ║  3. 适配新 chat_template / Adapt to New Chat Template:                  ║
# ║     - 修改 create_chat_prompt() 的 prompt 格式                          ║
# ║     - Modify create_chat_prompt() prompt format                         ║
# ║     - 修改 generate_text_labels() 的 assistant 标记                     ║
# ║     - Modify generate_text_labels() assistant markers                   ║
# ║     - Qwen 使用 im_start/im_end 标记                                   ║
# ║     - Qwen uses im_start/im_end markers                                ║
# ║                                                                          ║
# ║  4. 适配不同模型输入格式 / Adapt to Different Input Formats:             ║
# ║     - 当前 9-channel 输入仅适配 MiniMindOmni                           ║
# ║     - Current 9-channel input only fits MiniMindOmni                   ║
# ║     - Qwen2-VL 使用 3D-RoPE，输入格式不同                              ║
# ║     - Qwen2-VL uses 3D-RoPE, different input format                    ║
# ║     - LLaVA 使用 image_token 序列嵌入                                  ║
# ║     - LLaVA uses image_token sequence embedding                        ║
# ║                                                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
# ══════════════════════════════════════════════════════════════════════════════

import torch
import os
import math
import random
import numpy as np
import soundfile as sf
import librosa
import json
import io
from PIL import Image
from scipy.signal import resample
from torch.utils.data import Dataset
import pyarrow as pa
import pyarrow.parquet as pq

os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ══════════════════════════════════════════════════════════════════════════════
# 对话预处理 / Chat Pre-Processing
# ══════════════════════════════════════════════════════════════════════════════

def pre_processing_chat(conversations, add_system_ratio=0.2):
    """
    随机添加系统提示词 / Randomly prepend a system prompt.
    
    只有 20% 概率添加，增加训练多样性。
    Added with 20% probability to increase training diversity.
    
    如果有 tools 字段（函数调用数据），跳过处理。
    Skip if tools field present (function-calling data).
    """
    if any(conv.get('tools') for conv in conversations): return conversations

    SYSTEM_PROMPTS = [
        "你是一个知识丰富的AI，尽力为用户提供准确的信息。",
        "你是minimind，一个小巧但有用的语言模型。",
        "你是一个专业的AI助手，请提供有价值的回答。",
        "你是minimind，请尽力帮助用户解决问题。",
        "你是一个可靠的AI，请给出准确的回答。",
        "You are a helpful AI assistant.",
        "You are minimind, a lightweight intelligent assistant.",
        "You are a friendly chatbot. Please answer the user's questions carefully.",
        "You are a knowledgeable AI. Try your best to provide accurate information.",
        "You are minimind, a small but useful language model."
    ]
    if conversations[0].get('role') != 'system':
        if random.random() < add_system_ratio:
            return [{'role': 'system', 'content': random.choice(SYSTEM_PROMPTS)}] + conversations
    return conversations


def post_processing_chat(prompt_content, empty_think_ratio=0.2):
    """
    清理空的思考标签 / Clean up empty think tags.
    
    如果 think 块为空 (<think>\\n\\n</think>\\n\\n)，
    80% 概率删除它（因为空思考没有意义）。
    If the think block is empty, 80% chance to remove it.
    """
    if '<think>\n\n</think>\n\n' in prompt_content and random.random() > empty_think_ratio:
        prompt_content = prompt_content.replace('<think>\n\n</think>\n\n', '')
    return prompt_content


# ══════════════════════════════════════════════════════════════════════════════
# OmniDataset: 多模态 SFT 数据集 / Multi-Modal SFT Dataset
#
# ── 数据流 / Data Pipeline ──
#
#   Parquet ─▶ OmniDataset.__getitem__(idx)
#              │
#              ├─ conversations ─▶ pre_processing_chat() ─▶ create_chat_prompt()
#              │                    (add system prompt)      (inject audio/image tokens)
#              │                                              │
#              │                                              └▶ tokenizer.encode() ─▶ input_ids
#              │                                                                         │
#              ├─ question_audios ─▶ load_audio_inputs() ─▶ mel fbank (1, T, 560)
#              │                      │
#              │                      └─ augment_wav() + augment_mel() (data aug)
#              │
#              ├─ answer_audios ─▶ last_audio_codes (8 lists of code IDs)
#              │                    ▶ Y_audio_layers (8 × T)
#              │                    ▶ audio_labels   (8 × T, -100 for non-target)
#              │
#              ├─ image_bytes ─▶ load_image_inputs() ─▶ pixel_values
#              │
#              ├─ ref_audios ─▶ ref_codes (optional, speaker style)
#              └─ spk_emb ──────▶ speaker embedding vector (192-dim)
#
#   ┌─────────────────────────────────────────────────────────────────────┐
#   │ 返回 output = (input_ids, text_labels, audio_labels,               │
#   │                audio_inputs, audio_len, pixel_values, spk_emb)      │
#   │                                                                     │
#   │   input_ids:    (9, T)  = 8 audio code layers + 1 text layer       │
#   │   text_labels:  (T,)    = text LM targets (-100 = ignore)          │
#   │   audio_labels: (8, T)  = audio code targets (-100 = ignore)       │
#   │   audio_inputs: (1, T_audio, 560) = mel filterbank features         │
#   │   audio_len:    int     = valid encoder frames                      │
#   │   pixel_values: dict/tensor = image inputs                          │
#   │   spk_emb:      (192,)  = speaker embedding                         │
#   └─────────────────────────────────────────────────────────────────────┘
#
# ── 关键设计 / Key Design Points ──
#   1. 随机截断多轮对话为单轮（减少padding浪费）
#      Randomly truncate multi-turn to single turn (reduce padding waste)
#   2. 随机放置 audio_token 位置（before/after/both sides of text）
#      Randomize audio_token placement (before/after/both sides of text)
#   3. Scheduled Sampling: 训练时随机替换输入token，提高推理容错
#      Randomly replace input tokens during training for error tolerance
#   4. 数据增强: 变速/加噪/频掩/时掩/SpecAugment
#      Data augmentation: speed change/noise/freq mask/time mask/SpecAugment
#   5. 8-codebook audio: Mimi codec 的 8 层并列预测
#      8 parallel prediction heads for Mimi codec
#
# TODO: 如果改用 WaveTokenizer/DAC 等不同音频编解码器:
# TODO: If switching to WaveTokenizer/DAC or other audio codecs:
# TODO:   audio_vocab_size（码本大小）
# TODO:   num_codebooks（编解码器层数，Mimi=8，DAC可能不同）
# TODO:   需要修改音频 token 的解析方式
# TODO:   May need to change audio token parsing logic
# ══════════════════════════════════════════════════════════════════════════════

class OmniDataset(Dataset):
    def __init__(self, data_path, tokenizer, audio_processor=None, vision_processor=None,
                 max_length=1200, audio_special_token='<|audio_pad|>', image_special_token='<|image_pad|>',
                 audio_stop_token=2050,  # <|audio_stop|> — Mimi special token
                 audio_pad_token=2049,   # <|audio_pad|>  — padding token
                 audio_spk_token=2051,   # <|audio_spk|>  — speaker token
                 audio_vocab_size=2112,  # 2048 mimi codes + 64 special tokens
                 scheduled_sampling=0.05,
                 image_token_len=64):
        super().__init__()
        tables = [pa.Table.from_batches(pq.ParquetFile(p.strip()).iter_batches()) for p in data_path.split(',')]
        tables = [t.cast(pa.schema([f.with_type(pa.large_string()) if pa.types.is_string(f.type) else f for f in t.schema])) for t in tables]
        self.table = pa.concat_tables(tables, promote_options='default')
        self.tokenizer = tokenizer
        self.audio_processor = audio_processor
        self.vision_processor = vision_processor
        self.max_length = max_length
        self.audio_token = audio_special_token
        self.image_token_len = image_token_len
        self.image_token = image_special_token * image_token_len
        self.audio_stop_token = audio_stop_token
        self.audio_pad_token = audio_pad_token
        self.audio_spk_token = audio_spk_token
        self.audio_vocab_size = audio_vocab_size
        self.scheduled_sampling_prob = scheduled_sampling
        self.text_vocab_size = len(tokenizer)
        self.image_token_id = tokenizer.encode(image_special_token, add_special_tokens=False)[0]
        self.audio_token_id = tokenizer.encode(audio_special_token, add_special_tokens=False)[0]
        self.think_end_ids = tokenizer.encode('</think>\n\n', add_special_tokens=False)
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\n', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.table)

    @staticmethod
    def process_audio(audio_path, audio_processor):
        """
        从文件路径加载音频并提取 fbank 特征。
        Load audio from file path and extract fbank features.

        返回 / Returns: (fbank (T,560), valid_len)
        T = 时间帧数 / Number of time frames
        560 = SenseVoice LFR 后的特征维度 = 80 fbank × 7 LFR 堆叠
        """
        wav, sr = sf.read(audio_path)
        if wav.ndim > 1: wav = wav.mean(axis=1)
        if sr != 16000: wav = librosa.resample(wav.astype(float), orig_sr=sr, target_sr=16000)
        inputs = audio_processor(wav.astype(np.float32), sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        valid_len = inputs.attention_mask.sum().item()
        return inputs.input_features.squeeze(0), valid_len

    def augment_wav(self, wav, sr=16000):
        """
        波形数据增强 / Waveform Data Augmentation.
        
        共 7 种增强，每种有一定概率触发 / 7 augmentation types with randomized probability:
        ① 变速 Speed (50%)  0.7x–1.6x → 模拟快/慢语速
        ② 高斯噪声 Noise (30%)       → 模拟环境底噪
        ③ 音量 Volume (30%)  0.8–1.2x → 模拟说话音量变化
        ④ 时间遮蔽 Time Mask (20%)    → 模拟静音/丢包
        ⑤ 低通滤波 LPF (20%)         → 模拟电话/低质量麦克风
        ⑥ 混响 Reverb (30%)          → 模拟房间回声
        ⑦ 粉红噪声 Pink Noise (20%)  → 模拟空调/远处人声
        
        TODO: 如果训练数据量很大，可以去掉速度变速（改变语义时间对齐）
        TODO: If data is large, consider removing speed change (alters timing)
        """
        # 随机变速(0.7~1.6x)：改变音频时长和音调，覆盖快/慢语速
        if random.random() < 0.5:
            speed = random.uniform(0.7, 1.6)
            wav = resample(wav, int(len(wav) / speed)).astype(np.float32)
        # 随机加噪：叠加轻微高斯白噪声，模拟录音环境差异
        if random.random() < 0.3:
            noise = np.random.randn(len(wav)).astype(np.float32) * random.uniform(0.001, 0.01)
            wav = wav + noise
        # 随机音量：缩放振幅0.8~1.2倍，模拟说话音量变化
        if random.random() < 0.3:
            wav = wav * random.uniform(0.8, 1.2)
        # 随机时间遮蔽：将0.25秒片段置零，模拟短暂静音/丢包
        if random.random() < 0.2 and len(wav) > sr:
            start = random.randint(0, len(wav) - sr // 4)
            wav[start:start + sr // 4] = 0
        # 随机低通滤波：移动平均模糊高频，模拟电话/低质量麦克风
        if random.random() < 0.2:
            k = random.choice([3, 5, 7])
            wav = np.convolve(wav, np.ones(k) / k, mode='same').astype(np.float32)
        # 随机混响：合成指数衰减脉冲响应卷积，模拟房间反射/回声
        if random.random() < 0.3:
            ir_len = int(sr * random.uniform(0.05, 0.2))
            ir = np.random.randn(ir_len).astype(np.float32) * np.exp(-np.linspace(0, 10, ir_len))
            ir[0] = 1.0
            ir /= np.sqrt(np.sum(ir ** 2) + 1e-6)
            wav = np.convolve(wav, ir, mode='same').astype(np.float32)
        # 随机粉红噪声：1/f噪声模拟房间环境底噪（空调/远处人声）
        if random.random() < 0.2:
            pink = np.cumsum(np.random.randn(len(wav))).astype(np.float32)
            pink /= np.max(np.abs(pink)) + 1e-6
            wav = wav + pink * random.uniform(0.003, 0.015)
        return np.clip(wav, -1.0, 1.0).astype(np.float32)

    def augment_mel(self, fbank):
        """
        SpecAugment: 频域+时域遮蔽 / Frequency + Time Masking.
        
        在 fbank 特征空间做数据增强 / Augment in fbank feature space:
        - 频率遮蔽 (Freq Mask):  随机抹掉 1~64 个频段
        - 时间遮蔽 (Time Mask):  随机抹掉 1~10 帧
        防止过拟合，提升对不完整输入/噪声的容错。
        Prevents overfitting, improves robustness to degraded inputs.
        """
        # fbank: (T, 560) — SenseVoice LFR 后的特征（时间维在前，频率维在后）
        T, D = fbank.shape
        # SpecAugment频率遮蔽：随机抹掉1~64维，防止对特定频段过拟合
        if random.random() < 0.5:
            f = random.randint(1, 64)
            f0 = random.randint(0, D - f)
            fbank[:, f0:f0 + f] = 0
        # SpecAugment时间遮蔽：随机抹掉1~min(10,T)帧，提升对不完整输入的容错
        if random.random() < 0.5 and T > 1:
            t = random.randint(1, min(10, T))
            t0 = random.randint(0, T - t)
            fbank[t0:t0 + t, :] = 0
        return fbank

    def load_audio_inputs(self, audio_bytes):
        """
        从字节加载音频，做波形增强 + SpecAugment。
        Load audio from bytes, apply waveform augmentation + SpecAugment.

        返回 / Returns:
            mel: (T, 560) 增广后的 fbank / Augmented filterbank features
            valid_len: 有效帧数（padding 前的实际帧数）
        """
        if not audio_bytes: return None, 0
        wav, sr = sf.read(io.BytesIO(audio_bytes))
        if wav.ndim > 1: wav = wav.mean(axis=1)
        if sr != 16000: wav = librosa.resample(wav.astype(float), orig_sr=sr, target_sr=16000)
        wav = self.augment_wav(wav.astype(np.float32))
        inputs = self.audio_processor(wav, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        valid_len = inputs.attention_mask.sum().item()
        return self.augment_mel(inputs.input_features.squeeze(0)), valid_len

    def load_image_inputs(self, image_bytes):
        """
        从字节加载图像，通过 vision_processor 预处理。
        Load image from bytes, preprocess via vision_processor.

        TODO: 如果换视觉编码器（如 SigLIP2 → CLIP），
        TODO: If switching vision encoder (e.g., SigLIP2 → CLIP),
        TODO: vision_processor 的输出格式可能变化
        TODO: vision_processor output format may change
        """
        if not image_bytes or self.vision_processor is None: return None
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        inputs = self.vision_processor(images=image, return_tensors="pt")
        if hasattr(inputs, 'keys'): return {k: v for k, v in inputs.items()}
        return inputs.pixel_values

    def create_chat_prompt(self, conversations, audio_features_length=0):
        """
        将对话列表转换成模型输入 prompt 字符串。
        Convert conversation list to model input prompt string.
        
        随机将 audio_token 插入到最后一个 user 消息的：
        Randomly place audio_token in the last user message:
        - 40%: 替换整个文本 / Replace all text
        - 20%: 纯文本（不加音频token） / Text only (no audio token)
        - 20%: 音频在文本前 / Audio before text
        - 20%: 音频在文本后 / Audio after text
        
        image_token 也有类似的随机位置排列逻辑。
        image_token has similar randomized placement logic.
        """
        conversations = pre_processing_chat(conversations)
        messages = []
        is_last_user = lambda i: i == max(j for j, t in enumerate(conversations) if t['role'] == 'user')
        for idx, turn in enumerate(conversations):
            role, content = turn['role'], turn['content']
            if role == 'user' and is_last_user(idx) and audio_features_length > 0:
                ap = self.audio_token * audio_features_length
                r = random.random()
                if r < 0.4: content = ap
                elif r < 0.6: content = content
                elif r < 0.8: content = ap + '\n\n' + content
                else: content = content + '\n\n' + ap
            if '<image>' in content:
                r = random.random()
                if r < 0.2: content = '<image>\n' + content.replace('<image>', '').strip()
                elif r < 0.4: content = '<image>\n\n' + content.replace('<image>', '').strip()
                elif r < 0.6: content = content.replace('<image>', '').strip() + '\n' + '<image>'
                else: content = content.replace('<image>', '').strip() + '\n\n' + '<image>'
            messages.append({"role": role, "content": content})
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return post_processing_chat(prompt)

    
    def generate_text_labels(self, input_ids):
        """
        生成文本标签：只对 assistant 回复部分计算 loss。
        Generate text labels: only compute loss on assistant responses.

        找到每个 <bos_id>assistant</bos_id> 之间的区域，
        将其设为 label（其他位置 = -100 不参与 loss）。
        Find regions between bos/assistant markers and set as labels.
        
        TODO: 如果改用 Qwen/Llama 的 chat_template，assistant 前缀标记可能不同
        TODO: If switching to Qwen/Llama chat_template, assistant prefix may differ
        """
        labels = [-100] * len(input_ids)
        ranges = []
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                ranges.append((start, end))
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    labels[j] = input_ids[j]
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return labels, ranges
    
    def apply_scheduled_sampling(self, input_ids, audio_labels, text_labels):
        """
        Scheduled Sampling: 训练时随机用噪声替代部分 GT token，提高推理容错。
        
        原理 / Rationale:
        Teacher forcing 导致训练和推理时的输入分布不一致（exposure bias）。
        以 scheduled_sampling_prob 的概率随机替换输入 token，
        让模型暴露在"错误历史"中，学会自我纠正。
        Scheduled sampling alleviates exposure bias from teacher forcing.
        
        - 音频层 (0-7): 随机替换 audio_labels 区域外的 token
        - 文本层 (8):   随机替换 text_labels 区域的 token（保护 image token）
        
        TODO: scheduled_sampling 在模型收敛后建议渐降为 0
        TODO: Reduce scheduled_sampling to 0 as model converges
        """
        if self.scheduled_sampling_prob <= 0:
            return input_ids
        audio_mask = (audio_labels != -100).any(dim=0) & (torch.rand(input_ids.size(1)) < self.scheduled_sampling_prob)
        for i in range(8):
            input_ids[i] = torch.where(audio_mask, torch.randint(0, self.audio_vocab_size, input_ids[i].shape), input_ids[i])
        # 保护 image token 的连续性
        text_mask = (text_labels != -100) & (input_ids[8] != self.image_token_id) & (torch.rand(input_ids.size(1)) < self.scheduled_sampling_prob)
        input_ids[8] = torch.where(text_mask, torch.randint(0, self.text_vocab_size, input_ids[8].shape), input_ids[8])
        return input_ids

    def __getitem__(self, index: int):
        """
        获取一条训练样本 / Get one training sample.
        
        ┌──────────────────────────────────────────────────────────────────┐
        │ __getitem__ 内部流程 / Internal Flow:                           │
        │                                                                │
        │ 1. 从 Parquet 读取原始数据 / Read raw data from Parquet       │
        │    ├─ conversations  ──▶ 对话历史（JSON list）                  │
        │    ├─ question_audios ─▶ 用户侧音频字节 / User audio bytes      │
        │    ├─ answer_audios   ─▶ 助手侧音频tokens / Asst audio codes   │
        │    ├─ image_bytes     ─▶ 图像 / Image                           │
        │    ├─ ref_audios      ─▶ 参考音频风格 / Reference audio style  │
        │    └─ spk_emb         ─▶ 说话人嵌入 / Speaker embedding        │
        │                                                                │
        │ 2. 截断多轮对话至单轮 / Truncate multi-turn to single turn    │
        │                                                                │
        │ 3. 加载并增强音频 / Load + augment audio (waveform + mel)     │
        │    └─ ▶ audio_inputs: (1, T_fbank, 560)                       │
        │                                                                │
        │ 4. 加载图像 / Load image                                       │
        │    └─ ▶ pixel_values: dict or tensor                           │
        │                                                                │
        │ 5. 解析 answer_audio codes → 8层 code lists                   │
        │    └─ ▶ last_audio_codes: list[list[int]] (8 layers)           │
        │                                                                │
        │ 6. Tokenize prompt → input_ids (1D, length ≤ max_length)      │
        │    │                                                            │
        │ 7. 生成 text labels (仅最后一个 assistant 回复)                │
        │    └─ ▶ text_labels: list[int] (length = max_length)           │
        │                                                                │
        │ 8. 生成 8 层 audio labels + teacher-forcing input codes        │
        │    └─ ▶ audio_labels: (8, T)                                   │
        │    └─ ▶ Y_audio_layers: (8, T)  (teacher forcing input)       │
        │        │ - ref_codes 右对齐到 assistant_start 之前              │
        │        │ - spk_emb 占位在 ref_start-1                          │
        │        │ - target codes 从 assistant_start+layer_idx+1 开始     │
        │                                                                │
        │ 9. 构造 9 路输入 / Build 9-channel input                       │
        │    input_ids = concat(                                         │
        │        Y_audio[:, :-1],    # (8, T-1)                          │
        │        text_ids[:-1]       # (1, T-1)                          │
        │    ) → (9, T-1)                                                │
        │                                                                │
        │ 10. Scheduled Sampling (按概率替换部分输入 token)              │
        │                                                                │
        │ 11. 返回 / Return:                                             │
        │     (input_ids, text_labels, audio_labels,                     │
        │      audio_inputs, audio_len, pixel_values, spk_emb)           │
        └──────────────────────────────────────────────────────────────────┘
        
        TODO: 如果改用 QwenOmniModel（非 MiniMind），
        TODO: If switching to QwenOmniModel (not MiniMind):
        TODO:   audio_inputs 的形状可能变化（Conformer vs SenseVoice 特征维度不同）
        TODO:   audio_inputs shape may change (Conformer vs SenseVoice)
        TODO:   audio_labels 的层数可能需要对应 mimi 标准 8 层
        TODO:   audio_labels layers should match mimi standard 8 layers
        """
        conversations = json.loads(self.table['conversations'][index].as_py())
        question_audios = self.table['question_audios'][index].as_py() if 'question_audios' in self.table.column_names else []
        answer_audios = self.table['answer_audios'][index].as_py() if 'answer_audios' in self.table.column_names else []
        image_bytes = self.table['image_bytes'][index].as_py() if 'image_bytes' in self.table.column_names else []
        if image_bytes and not isinstance(image_bytes, list): image_bytes = [image_bytes]
        ref_audios = self.table['ref_audios'][index].as_py() if 'ref_audios' in self.table.column_names else []
        spk_emb_raw = self.table['spk_emb'][index].as_py() if 'spk_emb' in self.table.column_names else []
        
        # ────────── 2. 随机截断多轮对话至单轮 ──────────
        # 多轮对话中随机选取一个 assistant 回复，向前截断
        # 如果截断后超出 max_length，继续往前回退
        asst_indices = [i for i, t in enumerate(conversations) if t['role'] == 'assistant']
        if len(asst_indices) > 1:
            rand_idx = random.randint(0, len(asst_indices) - 1)
            for i in range(rand_idx, -1, -1):
                conversations = conversations[:asst_indices[i] + 1]
                test_prompt = self.create_chat_prompt(conversations, 0)
                if len(self.tokenizer(test_prompt).input_ids) + 100 < self.max_length:
                    break
        
        # ────────── 3. 加载图像 ──────────
        pixel_values = None
        user_count = sum(1 for t in conversations if t['role'] == 'user')
        if image_bytes and len(image_bytes) > 0 and self.vision_processor:
            pixel_values = self.load_image_inputs(image_bytes[0])
        
        # ────────── 4. 加载并增强音频 ──────────
        # 只加载最后一个 user 轮次的音频（与 user_count 对应）
        audio_inputs, audio_len, audio_features_length = None, 0, 0
        user_count = sum(1 for t in conversations if t['role'] == 'user')
        if question_audios and user_count > 0 and user_count <= len(question_audios) and self.audio_processor:
            audio_bytes = question_audios[user_count - 1]
            if audio_bytes:
                mel, valid_len = self.load_audio_inputs(audio_bytes)
                if mel is not None:
                    audio_inputs = mel.unsqueeze(0)  # (1, T, 560)
                    audio_len = valid_len
                    audio_features_length = valid_len or 1
        
        # 填充 dummy tensor 保持 batch 维度对齐
        if audio_inputs is None and self.audio_processor:
            audio_inputs = torch.zeros(1, 1, 560)
            audio_len = 0
        if pixel_values is None and self.vision_processor:
            pixel_values = {'pixel_values': torch.zeros(1, 3, 256, 256)}
        
        # ────────── 5. 解析 answer_audio codes ──────────
        # b"tokens" 是扁平存储的 8 路 codec tokens:
        # [layer0_t0, layer1_t0, ..., layer7_t0, layer0_t1, ...]
        # 需要解交织成 8 个独立的 list
        # 每个 list 末尾添加 <|audio_stop|> (2050)
        last_audio_codes = None
        asst_count = sum(1 for t in conversations if t['role'] == 'assistant')
        if answer_audios and asst_count > 0 and asst_count <= len(answer_audios):
            tokens = answer_audios[asst_count - 1]
            if tokens:
                audio_codes_8layers = [[] for _ in range(8)]
                for i in range(0, len(tokens) - 7, 8):
                    for j in range(8): audio_codes_8layers[j].append(tokens[i + j])
                for layer in audio_codes_8layers: layer.append(self.audio_stop_token)
                last_audio_codes = audio_codes_8layers
        
        # ────────── 6. Tokenize prompt ──────────
        prompt = self.create_chat_prompt(conversations, audio_features_length)
        if pixel_values is not None: prompt = prompt.replace('<image>', self.image_token)
        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        
        # ────────── 7. 生成 text labels ──────────
        text_labels, assistant_ranges = self.generate_text_labels(input_ids)
        # 只保留最后一个 assistant 的 label，前面的设为 -100
        for start, end in assistant_ranges[:-1]:
            mask_end = min(end + len(self.eos_id), self.max_length)
            text_labels[start:mask_end] = [-100] * (mask_end - start)
        
        # ────────── 8. 生成 8 层 audio labels ──────────
        # Y_audio_layers: teacher forcing 输入（作为模型下一时间步的输入）
        # audio_labels: 训练目标（参与 loss 计算）
        # 布局（以 layer0 为例）:
        #   [pad, pad, ..., spk, ref0, ref1, ..., | code0, code1, ..., stop, pad, ...]
        #                                            ↑
        #                                    assistant_start + layer_idx + 1
        Y_audio_layers = [[self.audio_pad_token] * self.max_length for _ in range(8)]
        audio_labels = [[-100] * self.max_length for _ in range(8)]
        if assistant_ranges and last_audio_codes:
            assistant_start, assistant_end = assistant_ranges[-1]
            # 跳过 think 标签区域（</think> 后的第一个位置才是 audio 开始位置）
            for pos in range(assistant_start, min(assistant_end, assistant_start + 50)):
                if input_ids[pos:pos + len(self.think_end_ids)] == self.think_end_ids:
                    assistant_start = pos + len(self.think_end_ids)
                    break
            
            # 参考音频 (ref_codes): 右对齐到 assistant_start 之前
            # spk_emb: 占 1 个 token 在 ref_start-1 位置
            # 50% 概率丢弃 ref_codes（只保留 spk_emb）
            has_spk = bool(spk_emb_raw)
            has_ref = bool(ref_audios) and random.random() > 0.5
            spk_reserve = 1 if has_spk else 0
            if has_ref:
                ref_codes = [[] for _ in range(8)]
                for i in range(0, len(ref_audios) - 7, 8):
                    for j in range(8): ref_codes[j].append(ref_audios[i + j])
                ref_len = len(ref_codes[0])
                ref_start = max(spk_reserve, assistant_start - ref_len)
                for layer_idx in range(8):
                    codes = ref_codes[layer_idx][-(assistant_start - ref_start):] if ref_len > (assistant_start - ref_start) else ref_codes[layer_idx]
                    for i, code in enumerate(codes):
                        Y_audio_layers[layer_idx][ref_start + i] = code
            else:
                ref_start = assistant_start
            if has_spk and ref_start > 0:
                spk_pos = ref_start - 1
                for layer_idx in range(8):
                    Y_audio_layers[layer_idx][spk_pos] = self.audio_spk_token
            
            # target codes: 从 assistant_start 之后开始，层间偏移 1 位
            # 8 层并列，每层偏移自己 layer_idx+1 位
            # 这是 Mimi codec 的解码方式：每层输出一个 code
            for layer_idx in range(8):
                codes = last_audio_codes[layer_idx]
                start_pos = assistant_start + layer_idx + 1
                for i, code in enumerate(codes):
                    if start_pos + i < self.max_length:
                        Y_audio_layers[layer_idx][start_pos + i] = code
                        audio_labels[layer_idx][start_pos + i] = code
        
        # ────────── 9. 9 路输入构造 ──────────
        # 每个时间步，模型接收 8 个 audio code tokens + 1 个 text token
        # 输入 = Y_audio[:-1]（shift-1 teacher forcing）
        X_audio = torch.tensor([layer[:-1] for layer in Y_audio_layers], dtype=torch.long)  # (8, T-1)
        X_text = torch.tensor(input_ids[:-1], dtype=torch.long)  # (T-1,)
        input_ids = torch.cat((X_audio, X_text.unsqueeze(0)), dim=0)  # (9, T-1)
        text_labels = torch.tensor(text_labels[1:], dtype=torch.long)  # (T-1,)
        audio_labels = torch.tensor([layer[1:] for layer in audio_labels], dtype=torch.long)  # (8, T-1)
        
        # ────────── 10. Scheduled Sampling ──────────
        input_ids = self.apply_scheduled_sampling(input_ids, audio_labels, text_labels)
        spk_emb = torch.tensor(spk_emb_raw, dtype=torch.float32) if spk_emb_raw else torch.zeros(192)
        return input_ids, text_labels, audio_labels, audio_inputs, audio_len, pixel_values, spk_emb


# 测试parquet数据读取
if __name__ == '__main__':
    for path in ['sft_a2a.parquet']:
        if not os.path.exists(path): continue
        t = pa.Table.from_batches(pq.ParquetFile(path).iter_batches())
        conversations = json.loads(t['conversations'][0].as_py())
        answer_audios = t['answer_audios'][0].as_py() if 'answer_audios' in t.column_names else []
        user_msg = conversations[0]
        asst_msg = conversations[1] if len(conversations) > 1 else {}
        print(f'{path}: {len(t)}条, 列{t.column_names}')
        print(f'  User: {user_msg["content"][:50]}...')
        print(f'  Asst: {asst_msg.get("content", "")[:50]}...')
        if answer_audios:
            print(f'  answer_audios: {len(answer_audios)}轮, 首轮{len(answer_audios[0])}tokens')