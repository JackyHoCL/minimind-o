# ══════════════════════════════════════════════════════════════════════════════
# MiniMind-Omni: 多模态模型 (Text + Audio + Image)
# MiniMind-Omni: Multi-Modal Model (Text + Audio + Image)
#
# ── 整体架构 / Overall Architecture ──
#
#   ┌──────────────────────────────────────────────────────────────────┐
#   │  MiniMindOmni 前向传播流程 / Forward Pass Flow:                  │
#   │                                                                  │
#   │  text_ids ──▶ embed_tokens ──▶ Dropout ──▶ [hidden_states]      │
#   │                                               │                  │
#   │  audio_inputs ──▶ SenseVoice ──▶ audio_proj ──▶ inject_audio     │
#   │    (fbank)        (encoder)     (MLP)         (replace <pad>)   │
#   │                                               │                  │
#   │  pixel_values ──▶ SigLIP2 ──▶ vision_proj ──▶ count_vision      │
#   │    (image)        (encoder)    (MLP)         (replace <image>)  │
#   │                                               │                  │
#   │  ┌───────────────────────────────────────────┘                  │
#   │  ▼                                                              │
#   │  hidden_states → N×MiniMindBlock(layers) → [bridge_states]     │
#   │  bridge 送给 talker 做条件输入 / bridge → talker conditioning   │
#   │                                               │                  │
#   │  ┌───────────────────────────────────────────┘                  │
#   │  ▼                                                              │
#   │  ├─· thinker: final_norm → lm_head → text_logits                │
#   │  └─· talker:  embed_proj(bridge) + codec_proj(audio_ids)        │
#   │                → TalkerModule(layers) → lm_head → audio_logits  │
#   │                                                                  │
#   │  返回 / Returns: MoeCausalLMOutputWithPast                       │
#   │    .logits       = text_logits  (文本预测 / Text prediction)      │
#   │    .audio_logits = audio_logits (音频预测 / Audio prediction)    │
#   │    .aux_loss     = MoE 辅助损失 + dummy 梯度                     │
#   │    .past_key_values = KV 缓存                                    │
#   └──────────────────────────────────────────────────────────────────┘
#
# ── 训练模式 / Training Modes ──
#   audio_proj (A2A): 训练 audio_proj + talker，冻结 thinker 和 vision
#   all (T2A):       解冻所有模块联合训练
#
# ══════════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  TODO: 适配其他模型（如 Qwen3-Omni）的改造清单 /                          ║
# ║  TODO: Adaptation Checklist for Other Models (e.g., Qwen3-Omni)          ║
# ╠═══════════════════════════════════════════════════════════════════════════╣
# ║                                                                          ║
# ║  1. LLM 主干替换 / LLM Backbone Replacement:                             ║
# ║     - 将 MiniMindForCausalLM 替换为 Qwen2ForCausalLM (from HF)          ║
# ║     - Replace MiniMindForCausalLM with Qwen2ForCausalLM (from HF)       ║
# ║     - 修改 hidden_size, num_layers, vocab_size 匹配 Qwen 配置            ║
# ║     - Modify hidden_size, num_layers, vocab_size to match Qwen config   ║
# ║     - 注意 Qwen 使用 GQA + SwiGLU + RMSNorm（与 MiniMind 一致）         ║
# ║     - Note: Qwen uses GQA + SwiGLU + RMSNorm (same as MiniMind)        ║
# ║                                                                          ║
# ║  2. 音频编解码器替换 / Audio Codec Replacement:                           ║
# ║     - Mimi (当前) → DAC / EnCodec / Bark codec                          ║
# ║     - Mimi (current) → DAC / EnCodec / Bark codec                       ║
# ║     - 需修改: audio_vocab_size, num_codebooks, frame_rate               ║
# ║     - Need to modify: audio_vocab_size, num_codebooks, frame_rate       ║
# ║     - TalkerHead 的 num_layers 可能需要调整                              ║
# ║     - TalkerHead num_layers may need adjustment                         ║
# ║                                                                          ║
# ║  3. 音频编码器替换 / Audio Encoder Replacement:                           ║
# ║     - SenseVoice (当前) → Qwen3-ASR / Whisper / WavLM                  ║
# ║     - SenseVoice (current) → Qwen3-ASR / Whisper / WavLM               ║
# ║     - 需修改: audio_proj 的 in_dim（特征维度可能不同）                   ║
# ║     - Need to modify: audio_proj in_dim (feature dim may differ)        ║
# ║     - SenseVoice 输出 560-dim, Whisper 输出 80-dim, WavLM 输出 1024    ║
# ║     - SenseVoice: 560-dim, Whisper: 80-dim, WavLM: 1024-dim            ║
# ║                                                                          ║
# ║  4. 视觉编码器替换 / Vision Encoder Replacement:                         ║
# ║     - SigLIP2 (当前) → CLIP / SigLIP2-Large / InternViT               ║
# ║     - SigLIP2 (current) → CLIP / SigLIP2-Large / InternViT            ║
# ║     - 需修改: vision_proj 的 in_dim 和 image_token_len                  ║
# ║     - Need to modify: vision_proj in_dim and image_token_len            ║
# ║     - 不同编码器输出的 patch 数量不同（SigLIP2=64, CLIP=576 等）       ║
# ║     - Different encoders output different patch counts                  ║
# ║                                                                          ║
# ║  5. 多模态输入扩展 / Multi-Modal Input Extensions:                       ║
# ║     - 添加视频输入: 需要新的 VideoEncoder + video_proj                  ║
# ║     - Add video input: need new VideoEncoder + video_proj               ║
# ║     - 添加音频理解（非Talker输出）: 用 audio_proj 注入                  ║
# ║     - Add audio understanding: inject via audio_proj                    ║
# ║     - Qwen3-Omni 使用 3D-RoPE 处理视频时空位置                         ║
# ║     - Qwen3-Omni uses 3D-RoPE for video spatio-temporal positions       ║
# ║                                                                          ║
# ║  6. 序列格式修改 / Sequence Format Changes:                              ║
# ║     - 当前 9-channel 输入需要适配新模型的 token 格式                    ║
# ║     - Current 9-channel input needs adaptation to new model format      ║
# ║     - Qwen 使用 chat_template，需对齐 token ID                         ║
# ║     - Qwen uses chat_template, need to align token IDs                  ║
# ║     - image_token, audio_token 的 ID 需要匹配新 tokenizer              ║
# ║     - image_token, audio_token IDs need to match new tokenizer          ║
# ║                                                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
# ══════════════════════════════════════════════════════════════════════════════

import os, math, torch, soundfile as sf, librosa, warnings, numpy as np, onnxruntime as ort, logging, contextlib, io
from types import SimpleNamespace
from torch import nn
from torch.nn import functional as F
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from transformers import SiglipImageProcessor, SiglipVisionModel, logging as hf_logging
from .model_minimind import *


class OmniConfig(MiniMindConfig):
    """
    MiniMind-Omni 配置 / Multi-Modal Configuration
    
    继承 MiniMindConfig，增加多模态参数。
    Extends MiniMindConfig with multi-modal parameters.
    
    关键参数 / Key Params:
        num_talker_hidden_layers: Talker 中 Transformer 层数 (默认 4)
        talker_hidden_size:       Talker 隐藏维度 (默认 768)
        bridge_layer:             Thinker 中哪一层输出送给 Talker (默认中间层-1)
        audio_vocab_size:         Mimi codec 词汇量 (2048 codes + 64 special)
        spk_emb_size:             说话人嵌入维度 (默认 192)
    """
    model_type = "minimind-o"
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.num_talker_hidden_layers = kwargs.get("num_talker_hidden_layers", 4)
        self.talker_hidden_size = kwargs.get("talker_hidden_size", 768)
        self.audio_ids = kwargs.get("audio_ids", [16]) # "<|audio_pad|>" token id
        self.audio_special_token = kwargs.get("audio_special_token", "<|audio_pad|>")
        self.audio_hidden_size = kwargs.get("audio_hidden_size", 512)
        self.audio_vocab_size = kwargs.get("audio_vocab_size", 2112)
        self.audio_pad_token = kwargs.get("audio_pad_token", 2049)
        self.audio_stop_token = kwargs.get("audio_stop_token", 2050)
        self.audio_spk_token = kwargs.get("audio_spk_token", 2051)
        self.spk_emb_size = kwargs.get("spk_emb_size", 192)
        self.think_end_ids = kwargs.get("think_end_ids", [26, 234, 234]) # </think>\n\n (MiniMind tokenizer)
        self.image_ids = kwargs.get("image_ids", [12]) # "<|image_pad|>" token id
        self.image_special_token = kwargs.get("image_special_token", "<|image_pad|>")
        self.image_hidden_size = kwargs.get("image_hidden_size", 768)
        self.image_token_len = kwargs.get("image_token_len", 64)
        self.bridge_layer = kwargs.get("bridge_layer", self.num_hidden_layers // 2 - 1)

class MMAudioProjector(nn.Module):
    """
    音频投影器: SenseVoice 特征 → thinker hidden dim
    Audio Projector: SenseVoice features → thinker hidden dim
    
    结构 / Structure: LayerNorm → Linear → GELU → Linear
    """
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
    def forward(self, x):
        return self.mlp(x)


class MMVisionProjector(nn.Module):
    """
    视觉投影器: SigLIP2 特征 → thinker hidden dim
    Vision Projector: SigLIP2 features → thinker hidden dim
    结构同音频投影器 / Same structure as audio projector
    """
    def __init__(self, in_dim, out_dim, source_tokens=64, target_tokens=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
    def forward(self, x):
        return self.mlp(x)


class TalkerHead(nn.Module):
    """
    Talker 输出头: 8 层并列预测 / 8 parallel prediction heads
    
    结构 / Structure:
        base:      Linear(in, out)  — 共享基础层 / Shared base
        adapters:  8× [Linear→GELU→Linear]  — 每层独立适配器
        output:    [base_out + adapter_i(x) for i in range(8)]
    
    TODO: 如果换其他音频编解码器（如 DAC），num_layers 可能不同
    TODO: If switching codecs, num_layers may differ
    """
    def __init__(self, in_features, out_features, num_layers=8, rank=256):
        super().__init__()
        self.num_layers = num_layers
        self.base = nn.Linear(in_features, out_features, bias=False)
        self.adapters = nn.ModuleList([nn.Sequential(nn.Linear(in_features, rank, bias=False), nn.GELU(), nn.Linear(rank, out_features, bias=False)) for _ in range(num_layers)])
    def forward(self, x):
        base_out = self.base(x)
        return [base_out + adapter(x) for adapter in self.adapters]


class TalkerEmbedding(nn.Module):
    """
    Talker 输入嵌入: 8 层并列 token → hidden / 8 parallel token → hidden
    
    均值融合: 8 层嵌入取平均 / Average pooling over 8 codebook layers
    每层: base_embed + adapter_i(token_i)
    """
    def __init__(self, num_embeddings, embedding_dim, num_layers=8, rank=256):
        super().__init__()
        self.num_layers = num_layers
        self.base = nn.Embedding(num_embeddings, embedding_dim)
        self.adapters = nn.ModuleList([nn.Sequential(nn.Embedding(num_embeddings, rank), nn.GELU(), nn.Linear(rank, embedding_dim, bias=False)) for _ in range(num_layers)])
    def forward(self, x):
        base_out = self.base(x)
        return sum(base_out[:, i, :] + self.adapters[i](x[:, i, :]) for i in range(len(self.adapters))) / self.num_layers

class SenseVoiceAudioProcessor:
    """
    SenseVoice 音频处理器 (适配 HuggingFace 接口)
    SenseVoice Audio Processor (HF-compatible wrapper)
    
    将 wav → fbank (T, 560) 特征
    560 = 80 mel bands × 7 frames (LFR stacking)
    
    返回 SimpleNamespace: {input_features, attention_mask}
    兼容 HuggingFace feature extractor 接口签名
    Compatible with HF feature extractor API shape
    """
    def __init__(self, frontend): self.frontend = frontend
    def __call__(self, wav, sampling_rate=16000, return_tensors="pt", return_attention_mask=True, **kwargs):
        if isinstance(wav, np.ndarray): wav = torch.from_numpy(wav).float()
        if wav.dim() == 1: wav = wav.unsqueeze(0)
        with torch.no_grad():
            fbank, flen = self.frontend(wav, torch.tensor([wav.size(1)]))
        return SimpleNamespace(input_features=fbank, attention_mask=(torch.arange(fbank.size(1)) < flen[0]).long().unsqueeze(0))


class TalkerModule(nn.Module):
    """
    音频解码器 / Audio Decoder Module
    
    输入融合 / Input Fusion:
        hidden_states = embed_proj(bridge) * text_scale
                      + codec_proj(audio_emb) * audio_scale
                      + spk_proj(spk_emb)  (如果 spk token 存在)
        
        text_scale 初始 3.0, audio_scale 初始 1.0 → 文本占主导
        text_scale=3.0, audio_scale=1.0 initially → text-dominated
        
    结构 / Structure:
        TalkerEmbedding → codec_proj → + → N×MiniMindBlock → norm → TalkerHead
                                            ↑
                                    embed_proj(bridge)
                                    
    TODO: 升级到 Qwen3.5 时，TalkerModule 可以复用 thinker 的 Transformer 层
    TODO: When upgrading to Qwen3.5, consider reusing thinker's transformer layers
    """
    def __init__(self, config):
        super().__init__()
        self.talker_config = MiniMindConfig(hidden_size=config.talker_hidden_size, use_moe=config.use_moe)
        self.layers = nn.ModuleList([MiniMindBlock(l, self.talker_config) for l in range(config.num_talker_hidden_layers)])
        self.norm = RMSNorm(config.talker_hidden_size, eps=config.rms_norm_eps)
        self.lm_head = TalkerHead(config.talker_hidden_size, config.audio_vocab_size)
        self.embed_tokens = TalkerEmbedding(config.audio_vocab_size, config.talker_hidden_size)
        self.codec_proj = nn.Sequential(nn.Linear(config.talker_hidden_size, config.talker_hidden_size), nn.GELU(), nn.Linear(config.talker_hidden_size, config.talker_hidden_size), RMSNorm(config.talker_hidden_size, eps=config.rms_norm_eps))
        self.embed_proj = nn.Sequential(nn.Linear(config.hidden_size, config.hidden_size), nn.GELU(), nn.Linear(config.hidden_size, config.talker_hidden_size), RMSNorm(config.talker_hidden_size, eps=config.rms_norm_eps))
        self.text_scale, self.audio_scale = nn.Parameter(torch.tensor(3.0)), nn.Parameter(torch.tensor(1.0))
        self.spk_proj = nn.Linear(config.spk_emb_size, config.talker_hidden_size, bias=False)
        freqs_cos, freqs_sin = precompute_freqs_cis(dim=self.talker_config.head_dim, end=config.max_position_embeddings, rope_base=config.rope_theta, rope_scaling=config.rope_scaling)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)


class MiniMindOmni(MiniMindForCausalLM):
    config_class = OmniConfig
    def __init__(self, config: OmniConfig = None, audio_encoder_path="./model/SenseVoiceSmall", vision_model_path="./model/siglip2-base-p32-256-ve"):
        config = config or OmniConfig()
        super().__init__(config)
        object.__setattr__(self, 'thinker', self.model)  # alias: self.thinker == self.model
        object.__setattr__(self.model, 'lm_head', self.lm_head)  # alias: self.thinker.lm_head == self.lm_head
        self.talker = TalkerModule(config)
        self.audio_proj = MMAudioProjector(config.audio_hidden_size, config.hidden_size)
        self.vision_proj = MMVisionProjector(config.image_hidden_size, config.hidden_size, target_tokens=config.image_token_len)
        self.audio_pad_token, self.audio_stop_token, self.audio_spk_token = config.audio_pad_token, config.audio_stop_token, config.audio_spk_token
        audio_encoder, audio_processor = self.load_sensevoice(audio_encoder_path)
        object.__setattr__(self, 'audio_encoder', audio_encoder)
        object.__setattr__(self, 'audio_processor', audio_processor)
        vision_encoder, vision_processor = self.load_vision(vision_model_path)
        object.__setattr__(self, 'vision_encoder', vision_encoder)
        object.__setattr__(self, 'vision_processor', vision_processor)

    @staticmethod
    def load_sensevoice(path):
        """
        加载 SenseVoice 音频编码器 / Load SenseVoice audio encoder.
        
        SenseVoiceSmall: Conformer encoder (约 24M 参数) + LFR frontend
        输出特征: 每帧 560 维 (80 mel × 7 LFR stack)
        
        编码器被冻结 (requires_grad=False, eval mode, float32)
        只在 CPU 加载（再 .to(device)）
        在 __init__ 中，然后按需放在 GPU 上
        Encoder is frozen (no grad, eval, fp32).
        Loaded on CPU first, then moved to GPU in __init__.
        
        TODO: 替换为 Qwen3-ASR Conformer 时，代码类似
        TODO: Qwen3-ASR Conformer loading is similar
        """
        if not os.path.exists(path):
            warnings.warn(f"[MiniMindOmni] SenseVoice path not found: {path}")
            return None, None
        logging.getLogger().setLevel(logging.ERROR)
        hf_logging.set_verbosity_error()
        with contextlib.redirect_stdout(io.StringIO()):
            from funasr import AutoModel
            m = AutoModel(model=path, trust_remote_code=True, disable_update=True, device="cpu")
        encoder, frontend = m.model.encoder, m.kwargs["frontend"]
        for p in encoder.parameters(): p.requires_grad = False
        return encoder.eval().float(), SenseVoiceAudioProcessor(frontend.eval())

    @torch.compiler.disable
    def encode_audio_inputs(self, audio_inputs, audio_lens=None):
        """
        编码音频: fbank → SenseVoice → audio_proj → thinker hidden states
        Encode audio: fbank → SenseVoice → audio_proj → thinker hidden dim
        
        每个样本输出一个 2D tensor: (T_proj, hidden_size)
        掩码处理: 无音频样本输出 None
        Mask handling: samples without audio → None in output list
        
        TODO: 替换为 Qwen3-ASR Conformer 后，输出形状从 (T, 560) 变 (T, 80)
        TODO: Qwen3-ASR output shape: (T, 80) instead of (T, 560)
        TODO: 需要调整 audio_proj 的 in_dim
        TODO: Adjust audio_proj in_dim accordingly
        """
        if (audio_inputs is None) or (self.audio_encoder is None) or (not audio_inputs.any()): return None
        batch_mask = audio_inputs.flatten(1).any(1)
        enc_dtype = next(self.audio_encoder.parameters()).dtype
        valid_fbank = audio_inputs[batch_mask].to(dtype=enc_dtype)
        if audio_lens is not None:
            valid_lens = audio_lens[batch_mask].to(valid_fbank.device)
        else:
            valid_lens = torch.tensor([valid_fbank.size(1)] * valid_fbank.size(0), device=valid_fbank.device)
        with torch.no_grad():
            emb, _ = self.audio_encoder(valid_fbank, valid_lens)
        proj_dtype = next(self.audio_proj.parameters()).dtype
        emb_list = [self.audio_proj(emb[i, :max(1, min(valid_lens[i].item(), emb.size(1)))].unsqueeze(0).to(proj_dtype)).squeeze(0) for i in range(emb.size(0))]
        if batch_mask.all(): return emb_list
        out = [None] * audio_inputs.size(0)
        j = 0
        for i in range(audio_inputs.size(0)):
            if batch_mask[i]:
                out[i] = emb_list[j]
                j += 1
        return out

    @torch.compiler.disable
    def inject_audio_features(self, tokens, h, audio_feats, seqlen):
        """
        在 hidden_states 中，用投影后的音频特征替换 <|audio_pad|> token 位置。
        Replace <|audio_pad|> token positions with projected audio features.
        
        每个样本独立处理: 将连续的 audio_pad token 替换为对应长度的音频特征。
        如果音频特征用完 (af=None)，后面的 pad token 保持不变。
        Each sample processed independently: replace consecutive audio_pad tokens
        with corresponding audio features. If audio features exhausted, leave rest.
        
        TODO: 如果用 inputs_embeds 方式注入（QwenOmniModel），需改此方法
        TODO: If switching to inputs_embeds injection (QwenOmniModel), rewrite this
        """
        if audio_feats is None or not self.config.audio_ids:
            return h
        marker = self.config.audio_ids[0]
        out = []
        for b in range(h.size(0)):
            hb, seq, i = h[b], tokens[b].tolist(), 0
            af = audio_feats[b] if audio_feats[b] is not None else None
            while i < len(seq):
                if seq[i] == marker:
                    start = i
                    while i < len(seq) and seq[i] == marker:
                        i += 1
                    if af is not None:
                        inject_len = min(af.size(0), i - start)
                        hb = torch.cat((hb[:start], af[:inject_len], hb[start + inject_len:]), dim=0)
                        af = None
                else:
                    i += 1
            out.append(hb)
        return torch.stack(out)
    
    @staticmethod
    def load_vision(path):
        if path is None or not os.path.exists(path):
            warnings.warn(f"[MiniMindOmni] Vision model path not found: {path}. vision_encoder will be None!")
            return None, None
        hf_logging.set_verbosity_error()
        try:
            model = SiglipVisionModel.from_pretrained(path)
        except (RuntimeError, ValueError):
            return None, None
        processor = SiglipImageProcessor.from_pretrained(path)
        for p in model.parameters():
            p.requires_grad = False
        return model.eval(), processor

    @torch.compiler.disable
    def get_image_embeddings(self, image_inputs):
        if hasattr(image_inputs, 'keys'):
            image_inputs = {k: v.squeeze(1) if v.ndim > 2 and v.shape[1] == 1 else v for k, v in image_inputs.items()}
            pixel_attention_mask = image_inputs.get('pixel_attention_mask')
            if pixel_attention_mask is not None and not pixel_attention_mask.any():
                pv = image_inputs['pixel_values']
                return pv.new_zeros(pv.size(0), pv.size(1), self.config.image_hidden_size)
        with torch.no_grad():
            outputs = self.vision_encoder(**image_inputs)
        return outputs.last_hidden_state

    @torch.compiler.disable
    def encode_image_inputs(self, pixel_values):
        if pixel_values is None or self.vision_encoder is None: return None
        mask = pixel_values.flatten(1).any(1)
        if not mask.any(): return pixel_values.new_zeros(pixel_values.size(0), self.config.image_token_len, self.config.hidden_size)
        with torch.no_grad(): emb = self.vision_encoder(pixel_values=pixel_values[mask]).last_hidden_state
        if emb.dim() == 2: emb = emb.unsqueeze(0)
        emb = self.vision_proj(emb)
        if mask.all(): return emb
        idx = mask.nonzero().view(-1, 1, 1).expand_as(emb)
        return emb.new_zeros(pixel_values.size(0), *emb.shape[1:]).scatter(0, idx, emb)

    @torch.compiler.disable
    def count_vision_proj(self, tokens, h, vision_tensors=None, seqlen=512):
        if vision_tensors is None or not self.config.image_ids:
            return h
        marker, vf = self.config.image_ids[0], vision_tensors
        if vf.dim() == 3:
            vf = vf.unsqueeze(1)
        out = []
        for b in range(h.size(0)):
            hb, seq, k, i = h[b], tokens[b].tolist(), 0, 0
            while i < len(seq):
                if seq[i] == marker:
                    start = i
                    while i < len(seq) and seq[i] == marker:
                        i += 1
                    if k < vf.size(1):
                        hb = torch.cat((hb[:start], vf[b][k][:i - start], hb[i:]), dim=0)[:seqlen]
                        k += 1
                else:
                    i += 1
            out.append(hb)
        return torch.stack(out)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0, audio_inputs=None, audio_lens=None, pixel_values=None, **args):
        """
        MiniMindOmni 前向传播 / Forward Pass
        
        流程 / Flow:
        1. 解析 9 路输入 → text_ids + audio_ids
        2. Text embedding → hidden_states
        3. 注入音频特征 (替换 audio_pad token)
        4. 注入视觉特征 (替换 image_pad token)
        5. 通过 thinker (N×MiniMindBlock) → bridge_states (中间层) + h_thinker (最终层)
        6. Talker 融合 bridge + audio codes → talker Transformer → audio logits
        7. Text logits = lm_head(h_thinker), Audio logits = TalkerHead(h_talker)
        
        参数 / Args:
            input_ids: (B, T) 或 (B, 9, T) — 9 路 = 8 audio + 1 text
            audio_inputs: (B, 1, T_fbank, 560) 音频 fbank
            pixel_values: 图像输入
            
        TODO: 升级 Qwen 后，vision 部分用 Qwen2VL 的 RoPE-3D 实现
        TODO: Qwen2VL uses 3D-RoPE — check implementation
        """
        if len(input_ids.shape) == 2:
            batch_size, seq_length = input_ids.shape
            text_ids = input_ids
            audio_ids = torch.full((batch_size, 8, seq_length), self.audio_pad_token, dtype=torch.long, device=input_ids.device)
        else:
            batch_size, _, seq_length = input_ids.shape
            text_ids, audio_ids = input_ids[:, 8, :], input_ids[:, :8, :]
        if hasattr(past_key_values, 'layers'): past_key_values = None
        n_thinker, n_talker = len(self.thinker.layers), len(self.talker.layers)
        past_key_values = past_key_values or ([None] * (n_thinker + n_talker))
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        # Recompute RoPE buffers lost during meta-device init (transformers>=5.x)
        if self.thinker.freqs_cos[0, 0] == 0:
            freqs_cos, freqs_sin = precompute_freqs_cis(dim=self.config.head_dim, end=self.config.max_position_embeddings, rope_base=self.config.rope_theta, rope_scaling=self.config.rope_scaling)
            self.thinker.freqs_cos, self.thinker.freqs_sin = freqs_cos.to(input_ids.device), freqs_sin.to(input_ids.device)
        if self.talker.freqs_cos[0, 0] == 0:
            freqs_cos, freqs_sin = precompute_freqs_cis(dim=self.talker.talker_config.head_dim, end=self.config.max_position_embeddings, rope_base=self.config.rope_theta, rope_scaling=self.config.rope_scaling)
            self.talker.freqs_cos, self.talker.freqs_sin = freqs_cos.to(input_ids.device), freqs_sin.to(input_ids.device)
        presents = []

        # ======= Thinker: text-only input, output text logits =======
        hidden_states = self.thinker.dropout(self.thinker.embed_tokens(text_ids))
        position_embeddings = (self.thinker.freqs_cos[start_pos:start_pos + seq_length], self.thinker.freqs_sin[start_pos:start_pos + seq_length])
        if audio_inputs is not None and start_pos == 0:
            audio_features = self.encode_audio_inputs(audio_inputs, audio_lens)
            hidden_states = self.inject_audio_features(text_ids, hidden_states, audio_features, seq_length)
        if pixel_values is not None and start_pos == 0:
            if hasattr(pixel_values, 'keys'):
                img_emb = self.get_image_embeddings(pixel_values).to(hidden_states.dtype)
                vision_tensors = self.vision_proj(img_emb)
            else:
                if len(pixel_values.shape) == 6:
                    pixel_values = pixel_values.squeeze(2)
                if len(pixel_values.shape) == 4:
                    pixel_values = pixel_values.unsqueeze(1)
                bs, num, c, im_h, im_w = pixel_values.shape
                stack_dim = 1 if bs > 1 else 0
                vision_tensors = torch.stack([
                    self.encode_image_inputs(pixel_values[:, i, :, :, :])
                    for i in range(num)
                ], dim=stack_dim)
            hidden_states = self.count_vision_proj(tokens=text_ids, h=hidden_states, vision_tensors=vision_tensors, seqlen=seq_length)
        bridge_states = hidden_states
        for i, (layer, past_key_value) in enumerate(zip(self.thinker.layers, past_key_values[:n_thinker])):
            hidden_states, present = layer(hidden_states, position_embeddings, past_key_value=past_key_value, use_cache=use_cache, attention_mask=attention_mask)
            presents.append(present)
            if i == self.config.bridge_layer: bridge_states = hidden_states
        h_thinker = self.thinker.norm(hidden_states)

        # ======= Talker: thinker hidden + audio codes, output audio logits =======
        talker_emb = self.talker.embed_tokens(audio_ids)
        spk_emb = args.get('spk_emb', None)
        if spk_emb is not None:
            spk_mask = (audio_ids[:, 0, :] == self.audio_spk_token).unsqueeze(-1)
            talker_emb = torch.where(spk_mask, self.talker.spk_proj(spk_emb).unsqueeze(1), talker_emb)
        hidden_states = self.talker.embed_proj(bridge_states) * self.talker.text_scale + self.talker.codec_proj(talker_emb) * self.talker.audio_scale
        talker_pos_emb = (self.talker.freqs_cos[start_pos:start_pos + seq_length], self.talker.freqs_sin[start_pos:start_pos + seq_length])
        for layer, past_key_value in zip(self.talker.layers, past_key_values[n_thinker:]):
            hidden_states, present = layer(hidden_states, talker_pos_emb, past_key_value=past_key_value, use_cache=use_cache, attention_mask=attention_mask)
            presents.append(present)
        h_talker = self.talker.norm(hidden_states)

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        aux_loss = sum(l.mlp.aux_loss for l in list(self.thinker.layers) + list(self.talker.layers) if isinstance(l.mlp, MOEFeedForward))
        aux_loss += sum(p.sum() for p in self.audio_proj.parameters()) * 0 + sum(p.sum() for p in self.vision_proj.parameters()) * 0 + sum(p.sum() for p in self.talker.lm_head.adapters.parameters()) * 0 + sum(p.sum() for p in self.talker.spk_proj.parameters()) * 0 # dummy gradient
        text_logits = self.thinker.lm_head(h_thinker[:, slice_indices, :])
        audio_logits = self.talker.lm_head(h_talker[:, slice_indices, :])
        
        out = MoeCausalLMOutputWithPast(aux_loss=aux_loss, logits=text_logits, past_key_values=presents)
        out.audio_logits = audio_logits
        return out

    @torch.inference_mode()
    def generate(self, input_ids, eos_token_id=2, max_new_tokens=1024, temperature=0.75, top_p=0.90,
                 stream=False, rp=1., use_cache=True, return_audio_codes=False, **args):
        if stream:
            return self.stream_generate(input_ids, eos_token_id, max_new_tokens, temperature, top_p, rp, use_cache, return_audio_codes, **args)
        tokens = list(self.stream_generate(input_ids, eos_token_id, max_new_tokens, temperature, top_p, rp, use_cache, return_audio_codes, **args))
        return tokens[-1] if tokens else input_ids

    def stream_generate(self, input_ids, eos_token_id, max_new_tokens, temperature, top_p, rp, use_cache, return_audio_codes=False, **args):
        start_pos, past_kvs, text_finished, first_finished = input_ids.shape[1], None, False, True
        audio_codes = [[] for _ in range(8)]
        audio_stop_pos = [None] * 8
        audio_buffer = torch.full((1, 8, start_pos), self.audio_pad_token, dtype=torch.long, device=input_ids.device)
        spk_emb = args.get('spk_emb', None)
        ref_codes = args.get('ref_codes', None)
        ref_len = ref_codes.shape[2] if ref_codes is not None else 0
        spk_reserve = 1 if spk_emb is not None else 0
        fill_end = start_pos
        fill_start = max(spk_reserve, start_pos - ref_len)
        if ref_codes is not None and fill_start < fill_end:
            audio_buffer[:, :, fill_start:fill_end] = ref_codes[:, :, -(fill_end - fill_start):]
        if spk_emb is not None and fill_start > 0:
            audio_buffer[:, :, fill_start - 1] = self.audio_spk_token
        think_end_step, generated_tokens = None, ([] if args.get('open_thinking', False) else None)
        while input_ids.shape[1] < start_pos + max_new_tokens:
            if past_kvs is None or not use_cache:
                out = self.forward(torch.cat((audio_buffer, input_ids.unsqueeze(1)), dim=1), past_key_values=past_kvs, use_cache=use_cache, **args)
            else:
                out = self.forward(torch.cat((audio_buffer[:, :, -1:], input_ids[:, -1:].unsqueeze(1)), dim=1), past_key_values=past_kvs, use_cache=use_cache, **args)
            past_kvs = out.past_key_values

            logits = out.logits[0, -1, :].clone() / (temperature + 1e-9)
            if rp != 1.0:
                seen = list(set(input_ids[0].tolist())); score = logits[seen]; logits[seen] = torch.where(score > 0, score / rp, score * rp)
            if top_p and top_p < 1.0:
                sorted_l, sorted_i = torch.sort(logits, descending=True)
                mask = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1) > top_p
                mask[1:], mask[0] = mask[:-1].clone(), False
                logits[sorted_i[mask]] = -float('Inf')
            text_token = torch.multinomial(F.softmax(logits, dim=-1), 1).item()

            if text_finished:
                text_token = args.get('enter_token_id', 201) if first_finished else args.get('pad_token_id', 0)
                first_finished = False

            step = input_ids.shape[1] - start_pos  # 已生成token数（0=首次，此时模型处理prompt末尾token）
            audio_step = step - 1  # 延迟1步：输出第1个text时无audio，输出第2个text时layer0开始
            if generated_tokens is not None:
                generated_tokens.append(text_token)
                if not think_end_step and generated_tokens[-len(self.config.think_end_ids):] == list(self.config.think_end_ids): think_end_step = step + 2
                audio_step = (step - think_end_step) if think_end_step else -1
            for i, al in enumerate(out.audio_logits):
                if audio_step < i:
                    audio_codes[i].append(self.audio_pad_token)
                else:
                    logits_i = al[0, -1, :].clone() / 0.2
                    for prev_code in audio_codes[i][-3:]: score = logits_i[prev_code]; logits_i[prev_code] = torch.where(score > 0, score / 1.05, score * 1.05)
                    top_val, top_idx = logits_i.topk(50)
                    code = top_idx[torch.multinomial(F.softmax(top_val, dim=-1), 1)].item()
                    audio_codes[i].append(code)
                    if audio_stop_pos[i] is None and code >= 2048: audio_stop_pos[i] = len(audio_codes[i]) - 1

            if text_finished and all(audio_stop_pos[i] is not None for i in range(8)): break

            input_ids = torch.cat((input_ids, torch.tensor([[text_token]], device=input_ids.device)), dim=1)
            audio_buffer = torch.cat((audio_buffer, torch.full((1, 8, 1), self.audio_pad_token, dtype=torch.long, device=input_ids.device)), dim=2)
            for i in range(min(audio_step + 1, 8)): audio_buffer[0, i, -1] = audio_codes[i][-1]

            audio_frame = None
            if return_audio_codes and audio_step >= 7:
                frame = [audio_codes[i][step - 7 + i] for i in range(8)]
                active_layers = sum(1 for i in range(8) if audio_stop_pos[i] is None or step - 7 + i < audio_stop_pos[i])
                if active_layers >= 8: audio_frame = frame
            if not text_finished:
                yield input_ids[:, start_pos:], audio_frame
                if text_token == eos_token_id: text_finished = True
            else:
                yield None, audio_frame


# ══════════════════════════════════════════════════════════════════════════════
# 实时语音活动检测 (VAD) 与对话会话管理
# Real-time Voice Activity Detection & Session Management
#
# 与模型本体零耦合，纯工程层 / Zero coupling with model, pure engineering
#
# SileroVAD: ONNX Runtime 推理 / ONNX Runtime inference
# RealtimeSession: VAD 状态机 + 语音端点检测 + 打断检测
#                  VAD state machine + endpointing + barge-in detection
#
# TODO: 生产环境中可以替换为 WebRTC VAD 以获得更好延迟
# TODO: Consider WebRTC VAD for lower latency in production
# ══════════════════════════════════════════════════════════════════════════════

class SileroVAD:
    """
    Silero VAD (Voice Activity Detection) — ONNX Runtime 封装
    
    一个轻量的 LSTM 模型，判断音频片段是否为"语音"
    Lightweight LSTM model, outputs speech probability per chunk
    
    使用 / Usage:
        vad = SileroVAD("silero_vad.onnx")
        prob = vad(chunk)  # 0~1 的概率 / Probability 0~1
        vad.reset()         # 重置 LSTM 隐状态 / Reset LSTM states
    """
    def __init__(self, path):
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"], sess_options=opts)
        self.h, self.c = np.zeros((2, 1, 64), dtype=np.float32), np.zeros((2, 1, 64), dtype=np.float32)

    def reset(self):
        self.h[:], self.c[:] = 0, 0

    def __call__(self, chunk, sr=16000):
        out, self.h, self.c = self.session.run(None, {"input": chunk.reshape(1, -1).astype(np.float32), "h": self.h, "c": self.c, "sr": np.array(sr, dtype="int64")})
        return float(out[0][0])


class RealtimeSession:
    """
    实时语音会话管理器 / Realtime Voice Session Manager
    
    状态机 / State Machine:
        listening ──▶ speech_start (开始说话) ──▶ speaking
            ▲                                       │
            │                                       │ (静音超时)
            └─────── speech_end ◀───────────────────┘
            
        在 generating 状态下检测到语音 → interrupt (打断)
        If speech detected while generating → interrupt (barge-in)
        
    参数:
        threshold:     VAD 阈值 (默认 0.8)
        min_speech_ms: 最小语音段长度 (128ms)
        min_silence_ms: 最小静音段长度 (800ms)，达标后触发 speech_end
    """
    def __init__(self, vad_path, sr=16000, threshold=0.8, min_speech_ms=128, min_silence_ms=800):
        self.vad, self.sr, self.threshold = SileroVAD(vad_path), sr, threshold
        self.min_speech, self.min_silence = int(sr * min_speech_ms / 1000), int(sr * min_silence_ms / 1000)
        self.reset()

    def reset(self):
        self.vad.reset()
        self.buffer, self.ring, self.speaking, self.generating, self.interrupt = [], [], False, False, False
        self.speech_samples = self.silence_samples = self.tail_silence = 0

    def push_chunk(self, chunk, W=1024):
        """
        输入音频块，返回状态 / Push audio chunk, return state.
        
        返回 / Returns:
            'listening':  等待语音 / Waiting for speech start
            'interrupt':  检测到打断 / Barge-in detected
            'speech_end': 一句话结束 / End of speech
        """
        for i in range(0, max(len(chunk), 1), W):
            w = chunk[i:i + W]
            if len(w) < W:
                w = np.pad(w, (0, W - len(w)))
            prob = self.vad(w, self.sr)
            if prob > self.threshold:
                self.silence_samples = self.tail_silence = 0
                self.speech_samples += len(w)
                self.buffer.append(w)
                if self.speech_samples >= self.min_speech and not self.speaking:
                    self.speaking = True
                    self.buffer = self.ring + self.buffer
                    self.ring = []
                if self.generating and self.speaking:
                    self.interrupt = True
                    return 'interrupt'
            elif self.speaking:
                self.silence_samples += len(w)
                self.tail_silence += 1
                self.buffer.append(w)
                if self.silence_samples >= self.min_silence:
                    if self.tail_silence > 1:
                        del self.buffer[-(self.tail_silence - 1):]
                    self.speaking, self.speech_samples, self.silence_samples, self.tail_silence = False, 0, 0, 0
                    return 'speech_end'
            else:
                if self.speech_samples > 0:
                    self.buffer.clear()
                self.speech_samples = 0
                self.ring = [w]
        return 'listening'

    def get_audio(self):
        """
        获取缓存的音频数据 / Get buffered audio data.
        
        调用后清空 buffer / Clears buffer after reading.
        """
        audio = np.concatenate(self.buffer) if self.buffer else np.array([], dtype=np.float32)
        self.buffer.clear()
        return audio