# ══════════════════════════════════════════════════════════════════════════════
# MiniMind-O Omni Modal SFT 训练脚本
# MiniMind-O Omni Modal Supervised Fine-Tuning Script
#
# ── 整体流程 / Overall Pipeline ──
#
#  ┌──────────────────────────────────────────────────────────────────┐
#  │ ① 参数解析 / Parse Arguments  (argparse)                         │
#  │    - 模型大小(hidden_size, num_layers)                            │
#  │    - 训练超参(batch_size, lr, epochs)                              │
#  │    - 训练模式(mode: all / audio_proj / vision_proj)               │
#  │    - 冻结策略(freeze_backbone: none / all / last1)                │
#  └────────────────────┬─────────────────────────────────────────────┘
#                       ▼
#  ┌──────────────────────────────────────────────────────────────────┐
#  │ ② 环境初始化 / Init Environment                                   │
#  │    - 分布式训练(DDP) / Distributed Data Parallel                  │
#  │    - 随机种子 / Random Seed                                       │
#  │    - 混合精度 / Mixed Precision (bfloat16/float16)                │
#  └────────────────────┬─────────────────────────────────────────────┘
#                       ▼
#  ┌──────────────────────────────────────────────────────────────────┐
#  │ ③ 模型初始化 / Init Model                                        │
#  │    - 加载预训练权重 / Load pretrained weights                      │
#  │    - 冻结策略 / Freeze specific layers                             │
#  │    - 可选: torch.compile 加速                                      │
#  └────────────────────┬─────────────────────────────────────────────┘
#                       ▼
#  ┌──────────────────────────────────────────────────────────────────┐
#  │ ④ 数据准备 / Prepare Data                                        │
#  │    - OmniDataset: 加载 parquet 格式的多模态数据                     │
#  │    - 音频处理: Whisper / SenseVoice 特征提取                       │
#  │    - 图像处理: SigLIP2 视觉编码器                                   │
#  │    - 标签生成: teacher-forcing + scheduled sampling               │
#  └────────────────────┬─────────────────────────────────────────────┘
#                       ▼
#  ┌──────────────────────────────────────────────────────────────────┐
#  │ ⑤ 训练循环 / Training Loop                                       │
#  │    ┌──────────────────────────────────────────────────────────┐  │
#  │    │ for each epoch:                                          │  │
#  │    │   for each batch:                                        │  │
#  │    │     1. 前向传播 / Forward Pass                            │  │
#  │    │        ┌─ Text LLM (Thinker)  → text_logits              │  │
#  │    │        ├─ Audio Decoder (Talker) → audio_logits          │  │
#  │    │        └─ Audio Encoder → injected at bridge layer       │  │
#  │    │     2. 计算损失 / Compute Loss                             │  │
#  │    │        ┌─ text_loss: CrossEntropy (assistant tokens)     │  │
#  │    │        └─ audio_loss: CrossEntropy (8-codebook tokens)   │  │
#  │    │     3. 反向传播 / Backward (梯度累积)                       │  │
#  │    │     4. 梯度裁剪 / Gradient Clipping                        │  │
#  │    │     5. 优化器步进 / Optimizer Step                         │  │
#  │    │     6. 日志 / Logging (loss, lr, eta)                     │  │
#  │    │     7. 保存 / Checkpoint (每 save_interval)               │  │
#  │    └──────────────────────────────────────────────────────────┘  │
#  └──────────────────────────────────────────────────────────────────┘
#
# ── 训练模式 / Training Modes ──
#   mode=all        : 全量训练 (训练所有可训练参数) / Full training
#   mode=audio_proj : 只训练音频投影器 / Train only audio projector
#   mode=vision_proj: 只训练视觉投影器 / Train only vision projector
#
# ── 冻结策略 / Freeze Strategies ──
#   freeze_backbone=none  : 所有层都训练 / Train all layers
#   freeze_backbone=all   : 冻结主干LLM，只训练audio/vision层
#                           Freeze LLM backbone, train only audio/vision layers
#   freeze_backbone=last1 : 冻结除最后一层外的所有层
#                           Freeze all except last layer
#
# ── 核心技术 / Key Techniques ──
#   1. Teacher Forcing     : 用真实标签作为下一时间步的输入
#                             Use ground-truth as next-step input
#   2. Scheduled Sampling  : 随机用模型自己的预测替代真实标签
#                             Randomly replace ground-truth with model's prediction
#   3. Gradient Accumulation: 多步梯度累积模拟大batch size
#                             Accumulate gradients over multiple steps
#   4. Mixed Precision     : bfloat16/float16 加速训练 + 减少显存
#                             bfloat16/float16 for speed + memory savings
#   5. DDP (Distributed Data Parallel): 多GPU训练
#                             Multi-GPU training
#
# ══════════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  TODO: 训练脚本改造清单 / Training Script Adaptation Checklist:          ║
# ╠═══════════════════════════════════════════════════════════════════════════╣
# ║                                                                          ║
# ║  1. 适配 Qwen3-Omni / Adapt to Qwen3-Omni:                              ║
# ║     - 替换 OmniConfig → Qwen2.5-Omni 的配置类                           ║
# ║     - Replace OmniConfig → Qwen2.5-Omni config class                    ║
# ║     - 修改 init_omni_model() → 使用 from_pretrained()                  ║
# ║     - Modify init_omni_model() → use from_pretrained()                 ║
# ║     - 调整冻结策略：Qwen 的参数量大，可能需要冻结更多层                  ║
# ║     - Adjust freeze strategy: Qwen has more params, may freeze more     ║
# ║                                                                          ║
# ║  2. 适配不同音频编解码器 / Adapt to Different Audio Codecs:              ║
# ║     - 修改数据路径指向新 codec 的数据格式                                ║
# ║     - Modify data path to point to new codec data format                ║
# ║     - 调整 loss 计算中的 codebook 数量                                   ║
# ║     - Adjust codebook count in loss computation                         ║
# ║     - Mimi=8 layers, DAC=1 layer (不同处理方式)                         ║
# ║     - Mimi=8 layers, DAC=1 layer (different approach)                   ║
# ║                                                                          ║
# ║  3. 适配更大模型 / Adapt to Larger Models:                               ║
# ║     - 使用 DeepSpeed ZeRO-2/3 替代简单 DDP                             ║
# ║     - Use DeepSpeed ZeRO-2/3 instead of simple DDP                      ║
# ║     - 添加 gradient checkpointing 节省显存                              ║
# ║     - Add gradient checkpointing for memory savings                     ║
# ║     - 考虑 FSDP (Fully Sharded Data Parallel)                          ║
# ║     - Consider FSDP (Fully Sharded Data Parallel)                       ║
# ║     - 修改优化器为 Lion 或 Adafactor                                    ║
# ║     - Switch optimizer to Lion or Adafactor                             ║
# ║                                                                          ║
# ║  4. 添加 LoRA 支持 / Add LoRA Support:                                  ║
# ║     - pip install peft                                                  ║
# ║     - 添加 --use_lora 参数                                              ║
# ║     - Add --use_lora argument                                           ║
# ║     - 添加 LoRA 配置和模型包装                                          ║
# ║     - Add LoRA config and model wrapping                                ║
# ║     - 适合训练 > 1B 的模型                                               ║
# ║     - Suitable for training models > 1B                                 ║
# ║                                                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
# ══════════════════════════════════════════════════════════════════════════════

import os
import sys

# 设置包路径 / Set package path
# 将项目根目录加入 sys.path，让 Python 能找到 model/, dataset/ 等模块
# Adds project root to sys.path so Python can find model/, dataset/ modules
__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import datasets
import argparse
import time
import warnings
import torch
import torch.nn as nn
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.model_omni import OmniConfig
from dataset.omni_dataset import OmniDataset
from trainer.trainer_utils import get_lr, Logger, is_main_process, init_distributed_mode, setup_seed, init_omni_model, omni_checkpoint, SkipBatchSampler, log_model_params

warnings.filterwarnings('ignore')


# ══════════════════════════════════════════════════════════════════════════════
# 批次整理函数 / Batch Collation Function
# ══════════════════════════════════════════════════════════════════════════════
def omni_collate_fn(batch):
    """
    自定义 collate 函数，用于处理变长的 audio_inputs 和 pixel_values。
    Custom collate function to handle variable-length audio inputs and pixel values.
    
    技术说明 / Technical Notes:
    - DataLoader 默认的 collate_fn 无法处理变长张量
      Default collate_fn cannot handle variable-length tensors
    - 音频特征需要按 batch 中最长序列 padding 到相同长度
      Audio features need padding to the longest sequence in batch
    - 图像特征使用字典格式 (SigLIP2 输出多尺度的 pixel_values)
      Image features use dict format (SigLIP2 outputs multi-scale pixel_values)
    """
    # 解包 batch 中的每个样本 / Unpack each sample in batch
    # 每个样本包含7个元素 / Each sample has 7 elements
    #   input_ids:      (9, seq_len) 9通道输入 (8路audio codes + 1路text)
    #   labels:         (seq_len,) 文本标签
    #   audio_labels:   (8, seq_len) 音频标签
    #   audio_inputs:   (mel_bins, T) or None 音频特征
    #   audio_lens:     int 音频有效长度
    #   pixel_values:   dict or tensor or None 图像特征
    #   spk_emb:        (192,) 说话人嵌入
    input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb = zip(*batch)
    
    # TODO: 如果升级到更大的模型，这里需要检查显存是否足够容纳整个batch
    # TODO: If upgrading to a larger model, check if GPU memory can hold the entire batch
    
    input_ids = torch.stack(input_ids)        # (batch, 9, seq_len)
    labels = torch.stack(labels)              # (batch, seq_len)
    audio_labels = torch.stack(audio_labels)  # (batch, 8, seq_len)
    audio_lens = torch.tensor(audio_lens, dtype=torch.long)  # (batch,)
    
    # ── 音频特征 padding / Audio feature padding ──
    # 由于每个样本的音频长度不同，需要 padding 到相同长度
    valid_audios = [a for a in audio_inputs if a is not None]
    if valid_audios:
        max_t = max(a.size(1) for a in valid_audios)
        # 在时间维度上 padding / Pad along time dimension
        padded = [a if a.size(1) == max_t else torch.nn.functional.pad(a, (0, 0, 0, max_t - a.size(1))) for a in valid_audios]
        audio_inputs = torch.cat(padded, dim=0)  # (valid_batch, mel_bins, max_T)
    else:
        audio_inputs = None

    # ── 图像特征合并 / Image feature merging ──
    # SigLIP2 可能返回 dict 或 tensor，需要统一处理
    valid_images = [p for p in pixel_values if p is not None]
    if valid_images:
        if hasattr(valid_images[0], 'keys'):
            keys = set.intersection(*[set(d.keys()) for d in valid_images])
            pixel_values = {k: torch.cat([d[k] for d in valid_images], dim=0) for k in keys}
        else:
            pixel_values = torch.cat(valid_images, dim=0)
    else:
        pixel_values = None
    
    spk_emb = torch.stack(spk_emb)  # (batch, 192)
    return input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb


# ══════════════════════════════════════════════════════════════════════════════
# 训练一个 Epoch / Train One Epoch
# ══════════════════════════════════════════════════════════════════════════════
def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    """
    训练一个完整的 epoch / Train one full epoch.
    
    参数 / Args:
        epoch:      当前 epoch 编号 (0-indexed) / Current epoch number
        loader:     DataLoader 实例 / DataLoader instance
        iters:      总迭代步数 / Total number of iterations
        start_step: 起始步数 (用于续训时跳过已训练步数) / Starting step (for resume)
        wandb:      wandb 日志实例 (None=不使用) / wandb logger instance
    
    技术细节 / Technical Details:
    - Teacher Forcing: 每一步都用真实标签作为下一时间步的输入
      Every step uses ground-truth labels as input for next timestep
    - 损失函数: CrossEntropyLoss(reduction='none') 然后手动 mask
      CrossEntropyLoss with manual masking for variable-length sequences
    - 梯度累积: accumulation_steps 步后才执行 optimizer.step()
      Gradient accumulated over accumulation_steps before optimizer.step()
    - 混合精度: 通过 autocast 上下文自动管理
      Mixed precision managed via autocast context
    
    TODO: 如果升级到更大的模型，建议：
    TODO: If upgrading to a larger model, consider:
    TODO:   1. 增加 gradient_checkpointing 节省显存
    TODO:   1. Enable gradient_checkpointing to save memory
    TODO:   2. 使用 ZeRO-2/3 优化器分片
    TODO:   2. Use ZeRO-2/3 for optimizer state sharding
    TODO:   3. 考虑 FSDP (Fully Sharded Data Parallel)
    TODO:   3. Consider FSDP (Fully Sharded Data Parallel)
    """
    start_time = time.time()
    last_step = start_step
    
    # 遍历 DataLoader / Iterate over DataLoader
    # DataLoader 每次返回一个 batch，由 collate_fn 整理好格式
    for step, (input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb) in enumerate(loader, start=start_step + 1):
        # ── 将数据移动到 GPU / Move data to GPU ──
        # DeepSpeed / FSDP 可能自动处理设备分配，但这里手动指定
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        audio_labels = audio_labels.to(args.device)
        audio_lens = audio_lens.to(args.device)
        if audio_inputs is not None:
            audio_inputs = audio_inputs.to(args.device)
        if pixel_values is not None:
            if hasattr(pixel_values, 'keys'):
                pixel_values = {k: v.to(args.device) for k, v in pixel_values.items()}
            else:
                pixel_values = pixel_values.to(args.device)
        spk_emb = spk_emb.to(args.device)
        last_step = step

        # ── 学习率调度 / Learning Rate Scheduling ──
        # 使用余弦退火调度 / Cosine annealing schedule
        # 公式: lr = base_lr * (0.1 + 0.45 * (1 + cos(π * step / total_steps)))
        # 从 base_lr 开始，最终衰减到 0.1 * base_lr
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # ── 前向传播 + 损失计算 / Forward Pass + Loss Computation ──
        with autocast_ctx:
            # model.forward() 接收文本或音频输入，返回文本logits和音频logits
            # 详细架构见 model/model_omni.py 或 model/model_qwen_omni.py
            res = model(input_ids, audio_inputs=audio_inputs, audio_lens=audio_lens, pixel_values=pixel_values, spk_emb=spk_emb)
            
            loss_fct = nn.CrossEntropyLoss(reduction='none')
            # reduction='none' 让我们可以对每个位置单独控制损失权重
            
            # ── 文本损失 / Text Loss ──
            # 使用 Teacher Forcing: 比较模型输出 logits 和真实标签 labels
            # labels 中 -100 的位置会被 mask 掉（不参与损失计算）
            # 只有 assistant 回复的部分 (labels != -100) 才计算损失
            text_loss_raw = loss_fct(res.logits.view(-1, res.logits.size(-1)), labels.view(-1))
            text_mask = (labels.view(-1) != -100).float()
            text_loss = (text_loss_raw * text_mask).sum() / (text_mask.sum() + 1e-9)
            
            # ── 音频损失 / Audio Loss ──
            # 8 个 codebook 分别计算 CrossEntropy 损失
            # audio_logits 是 list of 8 tensors, 每个 shape (batch, seq_len, vocab_size=2112)
            # 特殊处理: stop_token (id=2050) 的权重乘 10，让模型更重视停止预测
            audio_loss = res.audio_logits[0].sum() * 0  # init to 0
            for i, al in enumerate(res.audio_logits):
                al_flat = al.view(-1, al.size(-1))        # (batch*seq_len, vocab)
                target_flat = audio_labels[:, i, :].reshape(-1)  # (batch*seq_len,)
                layer_loss = loss_fct(al_flat, target_flat)
                valid_mask = (target_flat != -100).float()
                # 当目标为 stop_token (2050) 时，给 10 倍权重
                stop_mask = (target_flat == 2050).float()
                weighted_loss = layer_loss * valid_mask * (1 + stop_mask * 9)
                msum = valid_mask.sum()
                if msum > 0:
                    audio_loss = audio_loss + weighted_loss.sum() / (msum + 1e-9)
            audio_loss = audio_loss / 8  # 8 个 codebook 的平均
            
            # 总损失 / Total Loss
            # aux_loss: MoE 架构的辅助损失（非 MoE 时为 0）
            # 除以 accumulation_steps 是因为 loss 会在 backward 时累积
            loss = (text_loss + audio_loss + res.aux_loss) / args.accumulation_steps

        # ── 反向传播 + 梯度累积 / Backward Pass + Gradient Accumulation ──
        scaler.scale(loss).backward()
        
        # 每 accumulation_steps 步才更新一次参数
        if step % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)
            # 梯度裁剪: 防止梯度爆炸，将梯度范数限制在 grad_clip 内
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        # ── 日志记录 / Logging ──
        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            current_loss = loss.item() * args.accumulation_steps
            text_loss_val = text_loss.item() if isinstance(text_loss, torch.Tensor) else 0
            audio_loss_val = audio_loss.item() if isinstance(audio_loss, torch.Tensor) else 0
            current_lr = optimizer.param_groups[-1]['lr']
            # 预计剩余时间 / Estimated time remaining
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            Logger(f'Epoch:[{epoch+1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, text: {text_loss_val:.4f}, audio: {audio_loss_val:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
            if wandb: 
                wandb.log({"loss": current_loss, "text_loss": text_loss_val, 
                          "audio_loss": audio_loss_val, "lr": current_lr, "epoch_time": eta_min})

        # ── 保存检查点 / Save Checkpoint ──
        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = '_moe' if omni_config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{omni_config.hidden_size}{moe_suffix}.pth'
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)
            # 不保存 audio_encoder 和 vision_encoder 的权重（它们有独立的预训练权重）
            clean_state_dict = {k: v for k, v in raw_model.state_dict().items() if not k.startswith('audio_encoder.')}
            torch.save({k: v.half().cpu() for k, v in clean_state_dict.items()}, ckp)
            omni_checkpoint(omni_config, weight=args.save_weight, model=model, optimizer=optimizer, 
                          epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints', scaler=scaler)
            model.train()

        # 手动释放显存 / Manual memory cleanup
        del input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb, res, loss

    # ── 处理最后的未完成累积 / Handle remaining gradient accumulation ──
    if last_step > start_step and last_step % args.accumulation_steps != 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)


# ══════════════════════════════════════════════════════════════════════════════
# 主入口 / Main Entry Point
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # =====================================================================
    # 1. 参数解析 / Parse Arguments
    #    所有配置项都在这里，修改训练参数只需改这里
    #    All configuration lives here — modify training params only here
    # =====================================================================
    parser = argparse.ArgumentParser(description="MiniMind-O SFT")

    # ── 模型架构 / Model Architecture ──
    # TODO: 如果要使用更大的模型，修改 hidden_size 和 num_hidden_layers
    # TODO: To use a larger model, modify hidden_size and num_hidden_layers
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度 / Hidden layer dimension")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量 / Number of hidden layers")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构 / Use Mixture of Experts")
    
    # ── 训练参数 / Training Hyperparameters ──
    parser.add_argument("--epochs", type=int, default=15, help="训练轮数 / Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="每个GPU的batch size / Batch size per GPU")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="初始学习率 / Initial learning rate")
    parser.add_argument("--max_seq_len", default=512, type=int, help="最大序列长度 / Maximum sequence length")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数 / Gradient accumulation steps")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值 / Gradient clipping threshold")
    
    # ── 设备 / Device ──
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备 / Training device")
    
    # ── 精度 / Precision ──
    # bfloat16: 推荐用于 Ampere+ GPU (A100, RTX 3090, 4090, etc.)，无需损失缩放
    # float16:  老一代 GPU (V100, RTX 2080) 需要，配合 GradScaler
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型 / Mixed precision type")
    
    # ── 数据 / Data ──
    parser.add_argument("--data_path", type=str, default="../dataset/train_t2a_mini.parquet", help="训练数据路径(parquet格式) / Training data path")
    parser.add_argument("--num_workers", type=int, default=4, help="数据加载线程数 / DataLoader worker count")
    
    # ── 编码器路径 / Encoder Paths ──
    parser.add_argument("--audio_encoder_dir", type=str, default="../model/SenseVoiceSmall", help="音频encoder路径 / Audio encoder path (SenseVoice)")
    parser.add_argument("--vision_dir", type=str, default="../model/siglip2-base-p32-256-ve", help="视觉模型路径 / Vision model path (SigLIP2)")
    
    # ── 保存 / Saving ──
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录 / Model save directory")
    parser.add_argument('--save_weight', default='sft_omni', type=str, help="保存权重的前缀名 / Weight file prefix")
    parser.add_argument("--save_interval", type=int, default=1000, help="模型保存间隔(步) / Checkpoint save interval")
    
    # ── 日志 / Logging ──
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔 / Log print interval")
    
    # ── 权重初始化 / Weight Initialization ──
    # from_weight: 使用哪个权重作为初始化。'llm'=从头训练, 'none'=随机初始化
    # 也可以指定具体文件名前缀，如 'sft_omni' 会加载 out/sft_omni_768.pth
    parser.add_argument('--from_weight', default='llm', type=str, help="基于哪个权重训练 / Base weight for initialization")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测续训 / Auto-detect and resume training")
    
    # ── 训练策略 / Training Strategy ──
    # freeze_backbone: 冻结策略
    #   none  : 所有层都训练（全量微调）/ Full fine-tuning
    #   all   : 只训练 audio/vision 投影器 + talker / Train only adapters
    #   last1 : 训练主干最后1层 + 其他模块 / Train last layer + adapters
    parser.add_argument('--freeze_backbone', default='none', type=str, choices=['none', 'all', 'last1'], help="冻结主干策略 / Backbone freeze strategy")
    
    # mode: 训练模式
    #   all         : 训练所有模块 / Train all modules
    #   audio_proj  : 只训练音频投影器 / Train audio projector only
    #   vision_proj : 只训练视觉投影器 / Train vision projector only
    parser.add_argument('--mode', default='all', type=str, choices=['all', 'audio_proj', 'vision_proj'], help="训练模式 / Training mode")
    
    # ── 编译加速 / Compile ──
    # torch.compile: PyTorch 2.0+ 的 JIT 编译，可加速 20-30%
    # 但首次编译会慢几分钟，且只在支持 CUDA 的设备上生效
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速 / Use torch.compile")
    
    # ── 日志记录 / Experiment Tracking ──
    parser.add_argument("--use_wandb", action="store_true", help="是否使用W&B / Use Weights & Biases")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-O-SFT", help="wandb项目名 / W&B project name")
    
    args = parser.parse_args()

    # =====================================================================
    # 2. 初始化分布式训练和随机种子
    #    Initialize distributed training and random seed
    # =====================================================================
    # DDP (Distributed DataParallel): 多 GPU 训练时自动分配设备
    # 单个 GPU 时 init_distributed_mode() 返回 0（主进程）
    local_rank = init_distributed_mode()
    if dist.is_initialized(): 
        args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))

    # =====================================================================
    # 3. 配置目录、模型参数、检查点
    #    Setup directories, model config, and checkpoints
    # =====================================================================
    os.makedirs(args.save_dir, exist_ok=True)

    # OmniConfig: 定义模型架构参数
    # ├── hidden_size: 隐藏层维度（越大模型能力越强，但显存也越大）
    # ├── num_hidden_layers: Transformer 层数
    # └── use_moe: 是否使用混合专家模型 (MoE)
    #
    # TODO: 如果要换更大的模型，修改 OmniConfig 的参数
    # TODO: To use a larger model, modify OmniConfig parameters:
    #   hidden_size=2048, num_hidden_layers=24, etc.
    omni_config = OmniConfig(
        hidden_size=args.hidden_size, 
        num_hidden_layers=args.num_hidden_layers, 
        use_moe=bool(args.use_moe)
    )
    
    # 续训检测 / Resume checkpoint detection
    ckp_data = omni_checkpoint(omni_config, weight=args.save_weight, save_dir='../checkpoints') if args.from_resume==1 else None

    # =====================================================================
    # 4. 设置混合精度 / Setup Mixed Precision
    # =====================================================================
    device_type = "cuda" if "cuda" in args.device else "cpu"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    # autocast: 自动将部分操作转为低精度，部分保持高精度
    # - bfloat16: 无需 GradScaler（推荐 Ampere+ GPU）
    # - float16: 需要 GradScaler 防止下溢出
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)

    # =====================================================================
    # 5. 设置 W&B 日志 / Setup Weights & Biases
    # =====================================================================
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = f"MiniMind-O-SFT-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LR-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)

    # =====================================================================
    # 6. 初始化模型、分词器和数据
    #    Initialize model, tokenizer, and dataset
    # =====================================================================
    # init_omni_model: 创建 MiniMindOmni 实例
    # - 加载预训练权重（如果指定了 from_weight）
    # - 应用冻结策略（freeze_backbone）
    # - 复制 thinke r层到 talker（如果 talker 没有训练权重）
    model, tokenizer = init_omni_model(omni_config, from_weight=args.from_weight,
                                        audio_encoder_path=args.audio_encoder_dir,
                                        vision_model_path=args.vision_dir,
                                        save_dir=args.save_dir, device=args.device,
                                        freeze_backbone=args.freeze_backbone, from_resume=args.from_resume)

    # torch.compile: 编译模型以加速训练
    # 注意：编译后无法直接访问 model.module，需要 getattr(model, '_orig_mod', model)
    if args.use_compile == 1:
        model = torch.compile(model)
    
    # 确保编码器在正确的设备上
    if model.audio_encoder is not None: model.audio_encoder.to(args.device)
    if model.vision_encoder is not None: model.vision_encoder.to(args.device)
    
    # ── 设置各模块的可训练性 / Set trainable modules ──
    if args.mode == 'audio_proj':
        # 冻结所有参数，只打开 audio_proj
        for p in model.parameters(): p.requires_grad = False
        for p in model.audio_proj.parameters(): p.requires_grad = True
    elif args.mode == 'vision_proj':
        # 冻结所有参数，只打开 vision_proj
        for p in model.parameters(): p.requires_grad = False
        for p in model.vision_proj.parameters(): p.requires_grad = True
    # mode='all': 所有可训练参数都训练（默认行为）
    
    log_model_params(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    Logger(f'Trainable: {trainable:.2f}M | Mode: {args.mode} | Freeze: {args.freeze_backbone} | Compile: {"on" if args.use_compile else "off"}')

    # ── 数据集 / Dataset ──
    # OmniDataset 从 parquet 文件读取多模态数据
    # 每个样本包含: conversations (文本对话), question_audios, answer_audios, images
    # 数据格式: parquet (源自 HuggingFace datasets)
    #
    # 数据增强 / Data Augmentation:
    # - 音频: 变速、加噪、音量变化、时间遮蔽、低通滤波、混响、粉红噪声
    # - 频谱: SpecAugment (频率/时间遮蔽)
    # - 文本: Scheduled Sampling (随机替换部分输入为模型预测)
    train_ds = OmniDataset(
        args.data_path, 
        tokenizer, 
        audio_processor=model.audio_processor,
        vision_processor=model.vision_processor,
        max_length=args.max_seq_len,
        image_token_len=model.config.image_token_len
    )
    
    # ── 分布式采样器 / Distributed Sampler ──
    # DistributedSampler: 多 GPU 时确保每个 GPU 处理不同的数据子集
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    
    # ── 梯度缩放器 / Gradient Scaler ──
    # 只在 float16 模式下启用（bfloat16 不需要）
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))

    # ── 优化器 / Optimizer ──
    # AdamW: 带权重衰减的 Adam，是目前 LLM 训练的标准优化器
    # TODO: 升级到更大模型时，可考虑以下优化器:
    # TODO: When scaling up, consider:
    #   - Lion: 更快的收敛，但可能不稳定
    #   - AdamW with betas=(0.9, 0.95): 大模型常用
    #   - Adafactor: 节省显存（ZeRO 替代方案）
    #
    # TODO: 使用模型并行时，这里需要改用 FusedAdam 或其他分布式优化器
    # TODO: For model parallelism, switch to FusedAdam or other distributed optimizer
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)

    # =====================================================================
    # 7. 从检查点恢复状态
    #    Restore training state from checkpoint
    # =====================================================================
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'], strict=False)
        optimizer.load_state_dict(ckp_data['optimizer'])
        scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)

    # =====================================================================
    # 8. DDP 包装 / Wrap Model with DDP
    # =====================================================================
    # DistributedDataParallel: PyTorch 内置的分布式训练包装器
    # TODO: 对于超大模型（> 10B），考虑使用以下替代方案:
    # TODO: For very large models (>10B), consider:
    #   1. FSDP (Fully Sharded Data Parallel) — 分片优化器状态
    #   2. DeepSpeed ZeRO-3 — 分片参数+梯度+优化器状态
    #   3. Tensor Parallelism — 张量并行（跨 GPU 切分每个层）
    #   4. Pipeline Parallelism — 流水线并行（不同层在不同 GPU）
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])

    # =====================================================================
    # 9. 开始训练 / Start Training
    # =====================================================================
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch)
        indices = torch.randperm(len(train_ds)).tolist()
        
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, collate_fn=omni_collate_fn, num_workers=args.num_workers, pin_memory=True)
        
        if skip > 0:
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')
            train_epoch(epoch, loader, len(loader) + skip, start_step, wandb)
        else:
            train_epoch(epoch, loader, len(loader), 0, wandb)

    # =====================================================================
    # 10. 清理 / Cleanup
    # =====================================================================
    if dist.is_initialized(): 
        dist.destroy_process_group()
