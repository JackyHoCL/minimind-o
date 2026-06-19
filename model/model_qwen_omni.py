"""
Qwen3.5 Audio Thinker-Talker for minimind-o

Replaces MiniMind LLM backbone with Qwen3.5, keeping the same Thinker-Talker architecture:
- Thinker: frozen Qwen3.5 text model (handles text/audio/image understanding)
- Talker: trainable MiniMind-based module (generates 8-codebook Mimi audio)
- Audio encoder: pluggable (sensevoice / whisper-mel → projector)
- Tokenizer: Qwen3_5Tokenizer (248K vocab)
"""

import os
import math
import warnings
import contextlib
import io
import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import nn
from types import SimpleNamespace
from transformers import WhisperFeatureExtractor, SiglipImageProcessor, SiglipVisionModel, logging as hf_logging
from transformers.modeling_outputs import MoeCausalLMOutputWithPast


# ── Config ──────────────────────────────────────────────────────────────────


class QwenOmniConfig:
    """Configuration for Qwen3.5-based Omni model."""
    model_type = "qwen-omni"

    def __init__(self, **kwargs):
        self.qwen_model = kwargs.get("qwen_model", "Qwen/Qwen3.5-0.8B")
        self.audio_encoder_type = kwargs.get("audio_encoder_type", "sensevoice")
        self.audio_encoder_path = kwargs.get("audio_encoder_path", "./model/SenseVoiceSmall")
        self.vision_encoder_path = kwargs.get("vision_encoder_path", "./model/siglip2-base-p32-256-ve")
        self.bridge_layer = kwargs.get("bridge_layer", 11)  # default: 24 // 2 - 1
        self.hidden_size = kwargs.get("hidden_size", 1024)
        self.talker_hidden_size = kwargs.get("talker_hidden_size", 1024)
        self.num_hidden_layers = kwargs.get("num_hidden_layers", 24)
        self.num_talker_hidden_layers = kwargs.get("num_talker_hidden_layers", 4)
        self.use_moe = kwargs.get("use_moe", False)
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        self.rope_theta = kwargs.get("rope_theta", 1e6)
        self.rope_scaling = kwargs.get("rope_scaling", None)
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)
        self.audio_hidden_size = kwargs.get("audio_hidden_size", 1024)
        self.audio_vocab_size = kwargs.get("audio_vocab_size", 2112)
        self.audio_pad_token = kwargs.get("audio_pad_token", 2049)
        self.audio_stop_token = kwargs.get("audio_stop_token", 2050)
        self.audio_spk_token = kwargs.get("audio_spk_token", 2051)
        self.spk_emb_size = kwargs.get("spk_emb_size", 192)
        self.image_hidden_size = kwargs.get("image_hidden_size", 768)
        self.image_token_len = kwargs.get("image_token_len", 64)
        # Audio/image token strings (looked up dynamically from tokenizer at init)
        self.audio_special_token = kwargs.get("audio_special_token", "音频")
        self.image_special_token = kwargs.get("image_special_token", "图片")


# ── Audio Processors ────────────────────────────────────────────────────────


class SenseVoiceAudioProcessor:
    """Wraps SenseVoice-Small frontend. Outputs fbank (T × 560)."""
    def __init__(self, frontend):
        self.frontend = frontend

    def __call__(self, wav, sampling_rate=16000, return_tensors="pt", return_attention_mask=True, **kwargs):
        if isinstance(wav, np.ndarray):
            wav = torch.from_numpy(wav).float()
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        with torch.no_grad():
            fbank, flen = self.frontend(wav, torch.tensor([wav.size(1)]))
        return SimpleNamespace(
            input_features=fbank,
            attention_mask=(torch.arange(fbank.size(1)) < flen[0]).long().unsqueeze(0),
        )


class WhisperMelProcessor:
    """Wraps WhisperFeatureExtractor. Outputs mel spectrogram (T × 128).

    This is the audio feature extractor used by Qwen3-ASR.
    """
    def __init__(self, preprocessor):
        self.preprocessor = preprocessor

    def __call__(self, wav, sampling_rate=16000, **kwargs):
        if isinstance(wav, np.ndarray):
            wav = torch.from_numpy(wav).float()
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        with torch.no_grad():
            mel = self.preprocessor(wav, sampling_rate=sampling_rate, return_tensors="pt")
        return mel


# ── Audio Encoder: conformer-like ──────────────────────────────────────────


class ConformerConvModule(nn.Module):
    """Convolutional module from Conformer, used as a building block."""
    def __init__(self, dim, expansion_factor=2, kernel_size=31, dropout=0.0):
        super().__init__()
        inner_dim = dim * expansion_factor
        self.padding = nn.ReflectionPad1d(kernel_size // 2)
        self.conv = nn.Conv1d(inner_dim, inner_dim, kernel_size, stride=1, groups=inner_dim)
        self.bn = nn.LayerNorm(inner_dim)
        self.act = nn.GELU()
        self.pointwise_conv = nn.Linear(inner_dim, dim)

    def forward(self, x):
        """x: (batch, seq_len, hidden)"""
        x = x.transpose(1, 2)  # (batch, hidden, seq_len)
        x = self.padding(x)
        x = self.conv(x)
        x = x.transpose(1, 2)  # (batch, seq_len, hidden)
        x = self.bn(x)
        x = self.act(x)
        return self.pointwise_conv(x)


class ConformerBlock(nn.Module):
    """Simplified Conformer block matching Qwen3-ASR audio encoder design."""
    def __init__(self, dim, num_heads=8, mlp_expansion=4, conv_kernel=31, dropout=0.0):
        super().__init__()
        # Self-attention
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        # Depthwise conv
        self.conv = ConformerConvModule(dim, kernel_size=conv_kernel, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        # Feed-forward
        self.ffn_half1 = nn.Sequential(nn.Linear(dim, dim * mlp_expansion), nn.GELU())
        self.ffn_half2 = nn.Linear(dim * mlp_expansion, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(dim)
        self.norm4 = nn.LayerNorm(dim)

    def forward(self, x, attn_mask=None):
        # Self-attention
        x = x + self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), key_padding_mask=attn_mask)[0]
        # Conv
        x = x + self.dropout(self.conv(self.norm2(x)))
        # FFN (two halves)
        x = x + self.ffn_half2(self.dropout(self.ffn_half1(self.norm3(x))))
        return x


class Qwen3ASRAudioEncoder(nn.Module):
    """Audio encoder matching Qwen3-ASR design:
    - Input: mel spectrogram (T × 128)
    - Output: 1024-d features
    """
    def __init__(self, in_dim=128, out_dim=1024, d_model=1024, num_layers=18,
                 num_heads=16, mlp_expansion=4, conv_kernel=31, dropout=0.0):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        self.layers = nn.ModuleList([
            ConformerBlock(d_model, num_heads=num_heads, mlp_expansion=mlp_expansion,
                           conv_kernel=conv_kernel, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, out_dim)

    def forward(self, mel):
        """mel: (batch, seq_len, in_dim)"""
        x = self.in_proj(mel)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return self.out_proj(x)


# ── Reusable Modules (copied from model_omni.py) ───────────────────────────


class MMAudioProjector(nn.Module):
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
    def __init__(self, in_dim, out_dim, target_tokens=64):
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
    def __init__(self, in_features, out_features, num_layers=8, rank=256):
        super().__init__()
        self.num_layers = num_layers
        self.base = nn.Linear(in_features, out_features, bias=False)
        self.adapters = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_features, rank, bias=False),
                nn.GELU(),
                nn.Linear(rank, out_features, bias=False),
            )
            for _ in range(num_layers)
        ])

    def forward(self, x):
        base_out = self.base(x)
        return [base_out + adapter(x) for adapter in self.adapters]


class TalkerEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, num_layers=8, rank=256):
        super().__init__()
        self.num_layers = num_layers
        self.base = nn.Embedding(num_embeddings, embedding_dim)
        self.adapters = nn.ModuleList([
            nn.Sequential(
                nn.Embedding(num_embeddings, rank),
                nn.GELU(),
                nn.Linear(rank, embedding_dim, bias=False),
            )
            for _ in range(num_layers)
        ])

    def forward(self, x):
        # x shape: (batch, 8, seq_len)
        base_out = self.base(x)
        return sum(
            base_out[:, i, :] + self.adapters[i](x[:, i, :])
            for i in range(len(self.adapters))
        ) / self.num_layers


# ── TalkerModule (same as MiniMind-O, but uses configurable hidden size) ───


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps))


def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6, rope_scaling: dict = None):
    freqs, attn_factor = 1.0, 1.0
    if rope_scaling is not None:
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048),
            rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0),
            rope_scaling.get("beta_slow", 1.0),
            rope_scaling.get("attention_factor", 1.0),
        )
        if end / orig_max > 1.0:
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)
            freqs = freqs * (1 - ramp + ramp / factor)
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    return freqs_cos, freqs_sin


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, num_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (x[:, :, :, None, :].expand(bs, slen, num_kv_heads, n_rep, head_dim).reshape(bs, slen, num_kv_heads * n_rep, head_dim))


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    def rotate_half(x):
        return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
    return q_embed, k_embed


class FeedForward(nn.Module):
    def __init__(self, hidden_size, intermediate_size, hidden_act='silu'):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.act_fn = nn.SiLU() if hidden_act == 'silu' else nn.GELU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Attention(nn.Module):
    def __init__(self, hidden_size, num_heads, num_key_value_heads, head_dim, dropout=0.0):
        super().__init__()
        self.num_kv_heads = num_key_value_heads if num_key_value_heads is not None else num_heads
        self.num_heads = num_heads
        self.n_rep = self.num_heads // self.num_kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, x, cos, sin, past_key_value=None, attention_mask=None):
        bsz, seq_len, _ = x.shape
        xq = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        xk = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        xv = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        xq = self.q_norm(xq)
        xk = self.k_norm(xk)
        cos = cos[:seq_len].unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, head_dim)
        sin = sin[:seq_len].unsqueeze(0).unsqueeze(0)
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin, unsqueeze_dim=2)
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=2)
            xv = torch.cat([past_key_value[1], xv], dim=2)
        past_kv = (xk, xv)
        xk = repeat_kv(xk, self.n_rep)
        xv = repeat_kv(xv, self.n_rep)
        attn_out = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=0.0, is_causal=True)
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        return self.o_proj(attn_out), past_kv


class MiniMindBlock(nn.Module):
    def __init__(self, layer_id, hidden_size, num_heads, num_key_value_heads, head_dim,
                 intermediate_size, use_moe=False, num_experts=4, dropout=0.0):
        super().__init__()
        self.self_attn = Attention(hidden_size, num_heads, num_key_value_heads, head_dim, dropout)
        self.input_layernorm = RMSNorm(hidden_size)
        self.post_attention_layernorm = RMSNorm(hidden_size)
        self.mlp = FeedForward(hidden_size, intermediate_size)

    def forward(self, x, cos, sin, past_key_value=None, attention_mask=None):
        residual = x
        x_attn, pkv = self.self_attn(self.input_layernorm(x), cos, sin, past_key_value, attention_mask)
        x = residual + x_attn
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, pkv


class TalkerModule(nn.Module):
    """Independent speech-generation module.

    Input: bridge_states (from Thinker) + 8-stream audio code embeddings
    Output: 8-stream Mimi audio codebook logits
    """
    def __init__(self, config):
        super().__init__()
        hidden = config.talker_hidden_size
        num_layers = config.num_talker_hidden_layers
        use_moe = bool(config.use_moe)
        head_dim = max(hidden // 8, 1)
        intermediate_size = max(math.ceil(hidden * math.pi / 64) * 64, hidden * 2)

        self.layers = nn.ModuleList([
            MiniMindBlock(i, hidden, 8, 4, head_dim, intermediate_size, use_moe)
            for i in range(num_layers)
        ])
        self.norm = RMSNorm(hidden)
        self.lm_head = TalkerHead(hidden, config.audio_vocab_size)
        self.embed_tokens = TalkerEmbedding(config.audio_vocab_size, hidden)
        self.codec_proj = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), RMSNorm(hidden),
        )
        self.embed_proj = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size), nn.GELU(),
            nn.Linear(config.hidden_size, hidden), RMSNorm(hidden),
        )
        self.text_scale = nn.Parameter(torch.tensor(3.0))
        self.audio_scale = nn.Parameter(torch.tensor(1.0))
        self.spk_proj = nn.Linear(config.spk_emb_size, hidden, bias=False)
        freqs_cos, freqs_sin = precompute_freqs_cis(
            dim=head_dim, end=config.max_position_embeddings,
            rope_base=config.rope_theta, rope_scaling=config.rope_scaling,
        )
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self, audio_ids, bridge_states, spk_emb=None, attention_mask=None, past_key_values=None):
        bsz, seq_len = audio_ids.shape[0], audio_ids.shape[2]
        n_talker = len(self.layers)
        past_key_values = past_key_values or [None] * n_talker
        start_pos = past_key_values[0][0][0].shape[1] if past_key_values[0] is not None else 0

        talker_emb = self.embed_tokens(audio_ids)
        if spk_emb is not None:
            spk_mask = (audio_ids[:, 0, :] == 2051).unsqueeze(-1)
            talker_emb = torch.where(spk_mask, self.spk_proj(spk_emb).unsqueeze(1), talker_emb)
        hidden_states = self.embed_proj(bridge_states) * self.text_scale + self.codec_proj(talker_emb) * self.audio_scale

        cos = self.freqs_cos[start_pos:start_pos + seq_len]
        sin = self.freqs_sin[start_pos:start_pos + seq_len]
        presents = []
        for i, (layer, past_kv) in enumerate(zip(self.layers, past_key_values)):
            hidden_states, present = layer(hidden_states, cos, sin, past_kv, attention_mask)
            presents.append(present)
        h_talker = self.norm(hidden_states)
        audio_logits = self.lm_head(h_talker)
        return audio_logits, presents


# ── Main Model ──────────────────────────────────────────────────────────────


class QwenOmniModel(nn.Module):
    """Qwen3.5-based Omni model with frozen Thinker + trainable Talker.

    Architecture:
      Thinker (Qwen3.5, frozen) ──→ hidden_states at bridge_layer
      Audio Encoder (pluggable) ──→ mel/fbank ──→ projector ──→ inject at bridge
      Vision Encoder (SigLIP2) ──→ projector ──→ inject at bridge
      Talker (trainable) ──→ 8-codebook Mimi logits
    """

    def __init__(self, config: QwenOmniConfig, tokenizer=None,
                 audio_encoder_path=None, vision_encoder_path=None):
        super().__init__()
        self.config = config

        # ── Thinker: frozen Qwen3.5 ──────────────────────────────────
        from transformers import Qwen3_5TextModel
        self.thinker = Qwen3_5TextModel.from_config(
            config.text_config if hasattr(config, 'text_config') else None,
        )
        # Try loading pretrained weights
        try:
            self.thinker = Qwen3_5TextModel.from_pretrained(
                config.qwen_model, trust_remote_code=True,
            )
        except Exception:
            pass  # fallback to random init
        self.thinker.eval()
        for p in self.thinker.parameters():
            p.requires_grad = False

        # lm_head weight-tied to embed_tokens
        self.lm_head_weight = self.thinker.embed_tokens.weight
        self.lm_head = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.lm_head.weight = self.lm_head_weight

        # Thinker norm
        self.thinker_norm = self.thinker.norm

        # ── Talker: trainable ────────────────────────────────────────
        self.talker = TalkerModule(config)

        # ── Projectors: trainable ────────────────────────────────────
        self.audio_proj = MMAudioProjector(config.audio_hidden_size, config.hidden_size)
        self.vision_proj = MMVisionProjector(config.image_hidden_size, config.hidden_size,
                                             target_tokens=config.image_token_len)

        # ── Audio encoder (pluggable) ────────────────────────────────
        self.audio_encoder = None
        self.audio_processor = None
        if audio_encoder_path:
            self._load_audio_encoder(config.audio_encoder_type, audio_encoder_path)

        # ── Vision encoder ───────────────────────────────────────────
        self.vision_encoder = None
        self.vision_processor = None
        if vision_encoder_path:
            self._load_vision(vision_encoder_path)

    # ── Audio encoder loading ──────────────────────────────────────────────

    def _load_audio_encoder(self, encoder_type, path):
        if encoder_type == "sensevoice":
            self._load_sensevoice(path)
        elif encoder_type == "qwen3-asr":
            self._load_whisper_mel(path)
        else:
            warnings.warn(f"[QwenOmni] Unknown audio encoder type: {encoder_type}, using Qwen3-ASR mel path")
            self._load_whisper_mel(path)

    def _load_sensevoice(self, path):
        if not os.path.exists(path):
            warnings.warn(f"[QwenOmni] SenseVoice path not found: {path}")
            return
        logging.getLogger().setLevel(logging.ERROR)
        hf_logging.set_verbosity_error()
        with contextlib.redirect_stdout(io.StringIO()):
            from funasr import AutoModel
            m = AutoModel(model=path, trust_remote_code=True, disable_update=True, device="cpu")
        encoder, frontend = m.model.encoder, m.kwargs["frontend"]
        for p in encoder.parameters():
            p.requires_grad = False
        self.audio_encoder = encoder.eval().float()
        self.audio_processor = SenseVoiceAudioProcessor(frontend.eval())

    def _load_whisper_mel(self, path):
        """Load Qwen3-ASR path: WhisperFeatureExtractor + trainable conformer encoder."""
        self.audio_encoder = Qwen3ASRAudioEncoder(
            in_dim=128, out_dim=self.config.audio_hidden_size,
            d_model=1024, num_layers=18, num_heads=16,
            mlp_expansion=4, conv_kernel=31, dropout=0.0,
        )
        self.audio_processor = WhisperMelProcessor(
            WhisperFeatureExtractor.from_pretrained(path)
        )

    # ── Vision encoder loading ─────────────────────────────────────────────

    def _load_vision(self, path):
        if path is None or not os.path.exists(path):
            warnings.warn(f"[QwenOmni] Vision path not found: {path}. vision_encoder will be None!")
            return
        hf_logging.set_verbosity_error()
        try:
            model = SiglipVisionModel.from_pretrained(path)
        except (RuntimeError, ValueError):
            return
        processor = SiglipImageProcessor.from_pretrained(path)
        for p in model.parameters():
            p.requires_grad = False
        self.vision_encoder = model.eval()
        self.vision_processor = processor

    # ── Audio encoding ─────────────────────────────────────────────────────

    def encode_audio_inputs(self, audio_inputs, audio_lens=None):
        """Convert raw audio → projected features for injection.

        audio_inputs: (batch, mel_bins, seq_len) from processor
        Returns: list of (seq_len, hidden_size) tensors per sample
        """
        if (audio_inputs is None) or (self.audio_encoder is None) or (not audio_inputs.any()):
            return None

        batch_mask = audio_inputs.flatten(1).any(1)
        valid_mel = audio_inputs[batch_mask]
        if audio_lens is not None:
            valid_lens = audio_lens[batch_mask]
        else:
            valid_lens = torch.tensor([valid_mel.size(1)] * valid_mel.size(0), device=valid_mel.device)

        enc_dtype = next(self.audio_encoder.parameters()).dtype
        with torch.no_grad():
            emb = self.audio_encoder(valid_mel.to(dtype=enc_dtype))

        # emb shape: (valid_batch, seq_len, out_dim)
        # Project to hidden_size
        proj_dtype = next(self.audio_proj.parameters()).dtype
        emb_list = []
        for i in range(emb.size(0)):
            max_t = min(valid_lens[i].item(), emb.size(1))
            feat = emb[i, :max(1, int(max_t))]
            proj = self.audio_proj(feat).to(proj_dtype)
            emb_list.append(proj)

        if batch_mask.all():
            return emb_list
        out = [None] * audio_inputs.size(0)
        j = 0
        for i in range(audio_inputs.size(0)):
            if batch_mask[i]:
                out[i] = emb_list[j]
                j += 1
        return out

    # ── Feature injection ──────────────────────────────────────────────────

    def inject_audio_features(self, tokens, h, audio_feats, seqlen):
        """Inject audio features into hidden states at audio token marker positions."""
        if audio_feats is None or not getattr(self.config, 'audio_token_id', None):
            return h
        marker = self.config.audio_token_id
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

    def inject_image_features(self, tokens, h, vision_tensors, seqlen=512):
        """Inject image features at image token marker positions."""
        if vision_tensors is None or not getattr(self.config, 'image_token_id', None):
            return h
        marker = self.config.image_token_id
        if vision_tensors.dim() == 3:
            vision_tensors = vision_tensors.unsqueeze(1)
        out = []
        for b in range(h.size(0)):
            hb, seq, k, i = h[b], tokens[b].tolist(), 0, 0
            while i < len(seq):
                if seq[i] == marker:
                    start = i
                    while i < len(seq) and seq[i] == marker:
                        i += 1
                    if k < vision_tensors.size(1):
                        hb = torch.cat(
                            (hb[:start], vision_tensors[b][k][:i - start], hb[i:]), dim=0
                        )[:seqlen]
                        k += 1
                else:
                    i += 1
            out.append(hb)
        return torch.stack(out)

    # ── Vision encoding ────────────────────────────────────────────────────

    def encode_image_inputs(self, pixel_values):
        """Encode images through SigLIP2 + projector → (batch, num_images, num_tokens, hidden_size)."""
        if pixel_values is None or self.vision_encoder is None:
            return None
        mask = pixel_values.flatten(1).any(1)
        if not mask.any():
            return pixel_values.new_zeros(
                pixel_values.size(0), self.config.image_token_len, self.config.hidden_size
            )
        with torch.no_grad():
            emb = self.vision_encoder(pixel_values=pixel_values[mask]).last_hidden_state
        if emb.dim() == 2:
            emb = emb.unsqueeze(0)
        emb = self.vision_proj(emb)
        if mask.all():
            return emb
        idx = mask.nonzero().view(-1, 1, 1).expand_as(emb)
        return emb.new_zeros(pixel_values.size(0), *emb.shape[1:]).scatter(0, idx, emb)

    # ── Forward ────────────────────────────────────────────────────────────

    def forward(self, input_ids, attention_mask=None, past_key_values=None,
                use_cache=False, logits_to_keep=0, audio_inputs=None,
                audio_lens=None, pixel_values=None, spk_emb=None, **args):
        """
        Args:
            input_ids: (batch, 9, seq_len) — 8 audio code streams + 1 text stream
            audio_inputs: raw audio (batch, mel_bins, seq_len) from audio processor
            pixel_values: image tensors from vision processor
            spk_emb: speaker embedding (batch, spk_emb_size)
        Returns:
            MoeCausalLMOutputWithPast with text logits and audio_logits
        """
        # Split: (batch, 8, seq_len) audio codes, (batch, seq_len) text
        if len(input_ids.shape) == 2:
            batch_size, seq_length = input_ids.shape
            text_ids = input_ids
            audio_ids = torch.full(
                (batch_size, 8, seq_length), self.config.audio_pad_token,
                dtype=torch.long, device=input_ids.device
            )
        else:
            batch_size, _, seq_length = input_ids.shape
            text_ids, audio_ids = input_ids[:, 8, :], input_ids[:, :8, :]

        n_thinker = len(self.thinker.layers)
        n_talker = len(self.talker.layers)
        total_layers = n_thinker + n_talker

        # ── Thinker forward ──────────────────────────────────────────
        hidden_states = self.thinker.embed_tokens(text_ids)
        thinker_out = self.thinker(
            use_cache=use_cache, past_key_values=past_key_values,
            output_hidden_states=True, attention_mask=attention_mask,
        )

        # Bridge states: hidden_states at bridge_layer
        # hidden_states[0] = embedding output, [1..n] = after each layer
        bridge_states = thinker_out.hidden_states[self.config.bridge_layer + 1]

        # Audio feature injection into bridge
        if audio_inputs is not None:
            audio_features = self.encode_audio_inputs(audio_inputs, audio_lens)
            bridge_states = self.inject_audio_features(text_ids, bridge_states, audio_features, seq_length)

        # Image feature injection into bridge
        if pixel_values is not None:
            vision_tensors = self.encode_image_inputs(pixel_values)
            bridge_states = self.inject_image_features(text_ids, bridge_states, vision_tensors, seq_length)

        # Final hidden states for text logits
        h_thinker = self.thinker_norm(thinker_out.hidden_states[-1])

        # ── Talker forward ───────────────────────────────────────────
        # Extract past_key_values for talker
        talker_pkv = thinker_out.past_key_values[n_thinker:] if thinker_out.past_key_values else None
        audio_logits, talker_pkvs = self.talker(
            audio_ids, bridge_states, spk_emb=spk_emb,
            attention_mask=attention_mask, past_key_values=talker_pkv,
        )

        # ── Text logits ──────────────────────────────────────────────
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        text_logits = self.lm_head(h_thinker[:, slice_indices, :])

        # Combine past_key_values
        all_pkvs = thinker_out.past_key_values
        if all_pkvs is None:
            all_pkvs = talker_pkvs

        out = MoeCausalLMOutputWithPast(
            logits=text_logits,
            past_key_values=all_pkvs,
        )
        out.audio_logits = audio_logits
        return out

    # ── Inference ──────────────────────────────────────────────────────────

    @torch.inference_mode()
    def generate(self, input_ids, eos_token_id=2, max_new_tokens=1024,
                 temperature=0.75, top_p=0.90, stream=False,
                 rp=1.0, use_cache=True, return_audio_codes=False, **args):
        if stream:
            return self.stream_generate(
                input_ids, eos_token_id, max_new_tokens, temperature,
                top_p, rp, use_cache, return_audio_codes, **args
            )
        tokens = list(self.stream_generate(
            input_ids, eos_token_id, max_new_tokens, temperature,
            top_p, rp, use_cache, return_audio_codes, **args
        ))
        return tokens[-1] if tokens else input_ids

    @torch.inference_mode()
    def stream_generate(self, input_ids, eos_token_id, max_new_tokens,
                        temperature, top_p, rp, use_cache, return_audio_codes, **args):
        """Streaming generation with DynamicCache support.

        For Qwen3.5: uses the model's native DynamicCache for past_key_values.
        """
        start_pos = input_ids.shape[1]
        audio_codes = [[] for _ in range(8)]
        audio_stop_pos = [None] * 8
        audio_buffer = torch.full(
            (1, 8, start_pos), self.config.audio_pad_token,
            dtype=torch.long, device=input_ids.device
        )
        spk_emb = args.get('spk_emb', None)
        ref_codes = args.get('ref_codes', None)
        ref_len = ref_codes.shape[2] if ref_codes is not None else 0
        spk_reserve = 1 if spk_emb is not None else 0
        fill_end = start_pos
        fill_start = max(spk_reserve, start_pos - ref_len)
        if ref_codes is not None and fill_start < fill_end:
            audio_buffer[:, :, fill_start:fill_end] = ref_codes[:, :, -(fill_end - fill_start):]
        if spk_emb is not None and fill_start > 0:
            audio_buffer[:, :, fill_start - 1] = 2051  # audio_spk_token

        think_end_step, generated_tokens = None, (
            [] if args.get('open_thinking', False) else None
        )
        past_kvs = None

        while input_ids.shape[1] < start_pos + max_new_tokens:
            if past_kvs is None or not use_cache:
                out = self.forward(
                    torch.cat((audio_buffer, input_ids.unsqueeze(1)), dim=1),
                    past_key_values=past_kvs, use_cache=use_cache, **args
                )
            else:
                out = self.forward(
                    torch.cat((audio_buffer[:, :, -1:], input_ids[:, -1:].unsqueeze(1)), dim=1),
                    past_key_values=past_kvs, use_cache=use_cache, **args
                )
            past_kvs = out.past_key_values
            logits = out.logits[0, -1, :] / (temperature + 1e-9)

            # Repetition penalty
            if rp != 1.0:
                seen = list(set(input_ids[0].tolist()))
                score = logits[seen]
                logits[seen] = torch.where(score > 0, score / rp, score * rp)

            # Top-p sampling
            if top_p and top_p < 1.0:
                sorted_l, sorted_i = torch.sort(logits, descending=True)
                mask = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1) > top_p
                mask[1:], mask[0] = mask[:-1].clone(), False
                logits[sorted_i[mask]] = -float('Inf')

            text_token = torch.multinomial(F.softmax(logits, dim=-1), 1).item()

            step = input_ids.shape[1] - start_pos
            audio_step = step - 1

            if generated_tokens is not None:
                generated_tokens.append(text_token)
                if not think_end_step and generated_tokens[-len(self.config.think_end_ids):] == list(self.config.think_end_ids):
                    think_end_step = step + 2
                audio_step = (step - think_end_step) if think_end_step else -1

            # Generate audio codes
            for i, al in enumerate(out.audio_logits):
                if audio_step < i:
                    audio_codes[i].append(self.config.audio_pad_token)
                else:
                    logits_i = al[0, -1, :].clone() / 0.2
                    for prev_code in audio_codes[i][-3:]:
                        score = logits_i[prev_code]
                        logits_i[prev_code] = torch.where(
                            score > 0, score / 1.05, score * 1.05
                        )
                    top_val, top_idx = logits_i.topk(50)
                    code = top_idx[torch.multinomial(F.softmax(top_val, dim=-1), 1)].item()
                    audio_codes[i].append(code)
                    if audio_stop_pos[i] is None and code >= 2048:
                        audio_stop_pos[i] = len(audio_codes[i]) - 1

            input_ids = torch.cat(
                (input_ids, torch.tensor([[text_token]], device=input_ids.device)), dim=1
            )
            audio_buffer = torch.cat(
                (audio_buffer, torch.full(
                    (1, 8, 1), self.config.audio_pad_token,
                    dtype=torch.long, device=input_ids.device
                )), dim=2
            )
            for i in range(min(audio_step + 1, 8)):
                audio_buffer[0, i, -1] = audio_codes[i][-1]

            audio_frame = None
            if return_audio_codes and audio_step >= 7:
                frame = [audio_codes[i][step - 7 + i] for i in range(8)]
                active_layers = sum(
                    1 for i in range(8)
                    if audio_stop_pos[i] is None or step - 7 + i < audio_stop_pos[i]
                )
                if active_layers >= 8:
                    audio_frame = frame

            yield input_ids[:, start_pos:], audio_frame
            if text_token == eos_token_id:
                break
