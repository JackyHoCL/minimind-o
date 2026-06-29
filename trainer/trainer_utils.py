# ══════════════════════════════════════════════════════════════════════════════
# MiniMind-O 训练工具函数 / Training Utility Functions
#
# ── 包含的工具 / Utilities Included ──
#
#   get_lr()          学习率调度 / Learning Rate Scheduler (余弦退火)
#   init_distributed_mode()  分布式初始化 / DDP Initialization
#   setup_seed()      随机种子固定 / Random Seed Fixing
#   init_omni_model() 模型初始化 / Model Initialization + Weight Loading
#   log_model_params() 模型参数量统计 / Model Parameter Counting
#   omni_checkpoint() 检查点保存/加载 / Checkpoint Save/Load
#   SkipBatchSampler() 跳过前N个batch的采样器 / Sampler that skips N batches
#
# ── 分布式训练 (DDP) 说明 / DDP Notes ──
#   多 GPU 训练时，每个 GPU 运行一个进程，用 NCCL 通信
#   Each GPU runs a separate process, communicating via NCCL
#   - RANK:     全局进程编号 (0, 1, 2, ...)
#   - LOCAL_RANK: 当前节点内的进程编号
#   - WORLD_SIZE: 总进程数
#   - is_main_process(): 只有 RANK==0 的进程执行日志/保存
#
# ══════════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║  TODO: 工具函数改造清单 / Utility Adaptation Checklist:                  ║
# ╠═══════════════════════════════════════════════════════════════════════════╣
# ║                                                                          ║
# ║  1. init_omni_model() 适配 / Adapt init_omni_model():                   ║
# ║     - 使用 Qwen2ForCausalLM.from_pretrained() 替换当前模型             ║
# ║     - Use Qwen2ForCausalLM.from_pretrained() instead of current model   ║
# ║     - 修改 talker 初始化逻辑（Qwen 的层结构不同）                       ║
# ║     - Modify talker init logic (Qwen layer structure differs)           ║
# ║     - 调整 freeze_backbone 适配 Qwen 的层名                             ║
# ║     - Adjust freeze_backbone to match Qwen layer names                  ║
# ║                                                                          ║
# ║  2. omni_checkpoint() 适配 / Adapt omni_checkpoint():                   ║
# ║     - DeepSpeed 使用自己的 checkpoint 格式                               ║
# ║     - DeepSpeed uses its own checkpoint format                          ║
# ║     - FSDP 需要 save_state_dict / load_state_dict                       ║
# ║     - FSDP needs save_state_dict / load_state_dict                      ║
# ║     - Qwen HuggingFace 格式: model.save_pretrained()                   ║
# ║     - Qwen HuggingFace format: model.save_pretrained()                 ║
# ║                                                                          ║
# ║  3. 添加新工具函数 / Add New Utility Functions:                          ║
# ║     - get_peft_model() for LoRA/QLoRA wrapping                         ║
# ║     - create_qlora_config() for quantization settings                  ║
# ║     - log_wandb_metrics() for experiment tracking                       ║
# ║                                                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝
# ══════════════════════════════════════════════════════════════════════════════

import os
import random
import math
import numpy as np
import datasets
import torch
import torch.distributed as dist
from torch.utils.data import Sampler
from transformers import AutoTokenizer
from model.model_omni import MiniMindOmni


# ══════════════════════════════════════════════════════════════════════════════
# 基础工具 / Basic Utilities
# ══════════════════════════════════════════════════════════════════════════════

def is_main_process():
    """
    判断当前进程是否是主进程（用于日志、保存等操作）。
    Check if current process is the main process (for logging, saving).
    
    在分布式训练中，只有 RANK==0 的进程应该执行保存和打印
    In DDP, only RANK==0 should save checkpoints and print logs
    """
    return not dist.is_initialized() or dist.get_rank() == 0


def Logger(content):
    """只在主进程打印日志 / Print log only on main process"""
    if is_main_process():
        print(content)


def get_lr(current_step, total_steps, lr):
    """
    余弦退火学习率调度 / Cosine Annealing Learning Rate Schedule
    
    公式 / Formula:
        lr = base_lr * (0.1 + 0.45 * (1 + cos(π * step / total_steps)))
    
    特点 / Features:
    - 初始学习率 = base_lr (系数 0.1 + 0.45 * 2 = 1.0)
      Starting lr = base_lr
    - 最终学习率 = 0.1 * base_lr (系数 0.1 + 0.45 * 0 = 0.1)
      Final lr = 10% of initial
    - 余弦曲线平滑下降，比 Step Decay 更温和
      Cosine curve descends smoothly, gentler than step decay
    
    参数 / Args:
        current_step: 当前步数 / Current training step
        total_steps:  总步数 / Total training steps
        lr:           基础学习率 / Base learning rate
    """
    # 余弦部分: cos(π * step/total) 从 1 到 -1
    # 所以 (1 + cos(...)) 从 2 到 0
    # 因此 lr 从 lr*(0.1+0.45*2)=lr 到 lr*(0.1+0.45*0)=0.1*lr
    return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * current_step / total_steps)))


def init_distributed_mode():
    """
    初始化分布式训练模式 / Initialize DDP Mode
    
    用法 / Usage:
        # 使用 torchrun 启动多GPU训练
        # Launch multi-GPU training with torchrun:
        # torchrun --nproc_per_node=N train_sft_omni.py ...
    
    环境变量 / Environment Variables:
        RANK:       全局进程ID (由 torchrun 设置)
        LOCAL_RANK: 节点内进程ID (由 torchrun 设置)
        WORLD_SIZE: 总进程数
    """
    # RANK=-1 时表示非分布式模式（单卡训练）
    if int(os.environ.get("RANK", -1)) == -1:
        return 0  # 非DDP模式 / Not DDP mode
    
    # NCCL: NVIDIA Collective Communication Library
    # GPU间通信的后端，比 gloo 更快
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def setup_seed(seed: int):
    """
    固定所有随机种子，确保结果可复现。
    Fix all random seeds for reproducibility.
    
    注意 / Note:
        cuDNN deterministic 模式会降低性能
        cuDNN deterministic mode reduces performance
        训练时建议 deterministic=False, benchmark=True
        For training, use deterministic=False, benchmark=True
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ══════════════════════════════════════════════════════════════════════════════
# 模型参数统计 / Model Parameter Statistics
# ══════════════════════════════════════════════════════════════════════════════

def log_model_params(model, ignore_patterns=['audio_encoder', 'vision_encoder']):
    """
    统计并打印模型参数量 / Count and print model parameters
    
    对于 MoE 模型，会分别计算：
    For MoE models, separately calculates:
    - 总参数量 / Total params
    - 活跃参数量（每次前向传播实际使用的参数量）
      Active params (params actually used per forward pass)
    
    参数 / Args:
        model:            模型实例 / Model instance
        ignore_patterns:  忽略这些前缀的参数（如冻结的编码器）
                          Ignore parameters with these prefixes
    """
    def should_count(n): 
        return not any(p in n for p in ignore_patterns)
    
    total = sum(p.numel() for n, p in model.named_parameters() if should_count(n)) / 1e6
    
    # MoE 参数计算 / MoE parameter accounting
    cfg = model.config
    n_routed = getattr(cfg, 'n_routed_experts', getattr(cfg, 'num_experts', 0))
    n_active = getattr(cfg, 'num_experts_per_tok', 0)
    n_shared = getattr(cfg, 'n_shared_experts', 0)
    expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.experts.0.' in n and should_count(n)) / 1e6
    shared_expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.shared_experts.0.' in n and should_count(n)) / 1e6
    base = total - (expert * n_routed) - (shared_expert * n_shared)
    active = base + (expert * n_active) + (shared_expert * n_shared)
    if active < total: 
        Logger(f'Model Params: {total:.2f}M-A{active:.2f}M')
    else: 
        Logger(f'Model Params: {total:.2f}M')


# ══════════════════════════════════════════════════════════════════════════════
# 模型初始化 / Model Initialization
# ══════════════════════════════════════════════════════════════════════════════

def init_omni_model(omni_config, from_weight='full_sft', tokenizer_path='../model', 
                    audio_encoder_path='../model/SenseVoiceSmall', 
                    vision_model_path='../model/siglip2-base-p32-256-ve', 
                    save_dir='../out', device='cuda', 
                    freeze_backbone='none', from_resume=0):
    """
    初始化 Omni 模型并加载预训练权重。
    Initialize Omni model and load pretrained weights.
    
    流程 / Pipeline:
    1. 加载 tokenizer (Qwen3.5 或其他)
    2. 创建 MiniMindOmni 实例（随机初始化）
    3. 加载预训练权重（如果指定）
    4. 如果 talker 没有权重，从 thinker 复制对应层作为初始化
    5. 应用冻结策略
    
    权重加载策略 / Weight Loading Strategy:
    - from_weight='llm': 加载 LLM 基座模型权重
    - from_weight='none': 随机初始化（不加载任何权重）
    - from_weight='<name>': 加载保存的微调权重
    
    TODO: 如果升级到更大模型，需要修改:
    TODO: To upgrade to a larger model, modify:
    TODO:   1. MiniMindOmni → 替换为更大的模型类
    TODO:   1. Replace MiniMindOmni with larger model class
    TODO:   2. 增加 LoRA/QLoRA 微调支持
    TODO:   2. Add LoRA/QLoRA fine-tuning support
    TODO:   3. 如果是 Qwen/Llama 等 HuggingFace 模型，改用 from_pretrained()
    TODO:   3. For HF models like Qwen/Llama, use from_pretrained()
    
    参数 / Args:
        omni_config:        模型配置 / Model config
        from_weight:        基础权重名称 / Base weight name
        tokenizer_path:     Tokenizer 路径 / Tokenizer path
        audio_encoder_path: 音频编码器路径 / Audio encoder path
        vision_model_path:  视觉编码器路径 / Vision encoder path
        save_dir:           权重保存目录 / Weight save directory
        device:             设备 / Device
        freeze_backbone:    冻结策略 / Freeze strategy
        from_resume:        是否恢复训练 / Whether resuming training
    
    返回 / Returns:
        model, tokenizer
    """
    # ── 1. 加载 Tokenizer ──
    # Tokenizer 将文本 ↔ token IDs
    # 使用 AutoTokenizer 自动适配模型类型
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    
    # ── 2. 创建模型 ──
    # MiniMindOmni: 多模态模型 (Text + Audio + Image)
    # ├── model (thinker):   MiniMind LLM 基座 / LLM backbone
    # ├── talker:            音频解码器 / Audio decoder
    # ├── audio_proj:        音频投影器 / Audio projector
    # ├── vision_proj:       视觉投影器 / Vision projector
    # ├── audio_encoder:     音频编码器 (SenseVoice) / Audio encoder
    # └── vision_encoder:    视觉编码器 (SigLIP2) / Vision encoder
    model = MiniMindOmni(omni_config, audio_encoder_path=audio_encoder_path, 
                         vision_model_path=vision_model_path)
    
    # ── 3. 加载预训练权重 / Load Pretrained Weights ──
    if from_weight != 'none':
        moe_suffix = '_moe' if omni_config.use_moe else ''
        weight_path = f'{save_dir}/{from_weight}_{omni_config.hidden_size}{moe_suffix}.pth'
        if os.path.exists(weight_path):
            weights = torch.load(weight_path, map_location=device)
            
            # 检查形状不匹配的权重（可能因为模型架构变化）
            param_shapes = {k: v.shape for k, v in model.named_parameters()}
            incompatible = {k for k, v in weights.items() if k in param_shapes and v.shape != param_shapes[k]}
            if incompatible:
                Logger(f'跳过shape不匹配的权重: {incompatible}')
                weights = {k: v for k, v in weights.items() if k not in incompatible}
            
            model.load_state_dict(weights, strict=False)
            Logger(f'已加载权重: {weight_path}')
            
            # ── 4. Talker 初始化 / Talker Initialization ──
            # 如果加载的权重中没有 talker 参数（例如只加载了 LLM 基座），
            # 从 thinker 的最后几层复制参数到 talker。
            # 原理: thinker 的高层语义可能对 talker 的音频生成有帮助
            if from_resume == 0 and omni_config.talker_hidden_size == omni_config.hidden_size:
                n_talker = omni_config.num_talker_hidden_layers
                n_thinker = len(model.thinker.layers)
                has_talker = any(k.startswith('talker.layers.') for k in weights)
                if not has_talker and n_talker > 0:
                    for i in range(n_talker):
                        src = n_thinker - n_talker + i
                        model.talker.layers[i].load_state_dict(model.thinker.layers[src].state_dict())
                    Logger(f'Talker层初始化: 复制thinker layers[{n_thinker-n_talker}:{n_thinker}] → talker layers[0:{n_talker}]')
    
    # ── 5. 冻结策略 / Freeze Strategy ──
    # 迁移学习中，冻结部分层可以减少过拟合和训练成本
    # Transfer learning: freezing layers reduces overfitting and training cost
    if freeze_backbone == 'all':
        # 冻结整个 LLM 主干，只训练 audio/vision 适配器
        for param in model.model.parameters():
            param.requires_grad = False
    elif freeze_backbone == 'last1':
        # 冻结除了最后一层的所有层
        # 放开最后一层可以让模型轻微适应新任务
        for param in model.model.parameters():
            param.requires_grad = False
        if hasattr(model.model, 'layers') and len(model.model.layers) > 0:
            for param in model.model.layers[-1].parameters():
                param.requires_grad = True
    
    return model.to(device), tokenizer


# ══════════════════════════════════════════════════════════════════════════════
# 检查点管理 / Checkpoint Management
# ══════════════════════════════════════════════════════════════════════════════

def omni_checkpoint(omni_config, weight='pretrain_omni', model=None, optimizer=None, 
                    epoch=0, step=0, wandb=None, save_dir='../checkpoints', **kwargs):
    """
    保存或加载检查点 / Save or Load Checkpoint
    
    保存模式 (model is not None):
    - 保存主权重 (.pth): 只保存模型参数，用于推理
    - 保存恢复权重 (_resume.pth): 保存模型+优化器+调度器状态，用于续训
    
    加载模式 (model is None):
    - 从 _resume.pth 恢复训练状态
    - 自动处理 GPU 数量变化的 step 换算
    
    TODO: 升级到 DeepSpeed/FSDP 时，检查点格式会变化
    TODO: DeepSpeed/FSDP change checkpoint format significantly
    TODO: DeepSpeed 使用 ZeRO 优化器，需要保存分片检查点
    TODO: DeepSpeed saves sharded checkpoints with ZeRO optimizer
    
    参数 / Args:
        omni_config: 模型配置 / Model config
        weight:      权重名称 / Weight name
        model:       模型 (None=加载模式) / Model (None=load mode)
        optimizer:   优化器 / Optimizer
        epoch:       当前 epoch / Current epoch
        step:        当前步数 / Current step
        wandb:       W&B 实例 / W&B instance
        save_dir:    保存目录 / Save directory
        **kwargs:    额外保存的内容 / Extra items to save (e.g. scaler)
    
    返回 / Returns (加载模式):
        checkpoint data dict or None
    """
    os.makedirs(save_dir, exist_ok=True)
    moe_path = '_moe' if omni_config.use_moe else ''
    ckp_path = f'{save_dir}/{weight}_{omni_config.hidden_size}{moe_path}.pth'
    resume_path = f'{save_dir}/{weight}_{omni_config.hidden_size}{moe_path}_resume.pth'
    
    if model is not None:
        # ═══ 保存模式 / Save Mode ═══
        from torch.nn.parallel import DistributedDataParallel
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model
        raw_model = getattr(raw_model, '_orig_mod', raw_model)
        
        # 移除冻结的编码器参数（通过独立路径重新加载）
        clean_state_dict = {k: v for k, v in raw_model.state_dict().items() 
                           if not k.startswith('audio_encoder.') and not k.startswith('vision_encoder.')}
        state_dict = {k: v.half().cpu() for k, v in clean_state_dict.items()}
        
        # 原子写入: 先写 .tmp 再 rename，防止写入中断导致文件损坏
        ckp_tmp = ckp_path + '.tmp'
        torch.save(state_dict, ckp_tmp)
        os.replace(ckp_tmp, ckp_path)
        
        # 获取 wandb run id（用于续训时恢复相同的 wandb run）
        wandb_id = None
        if wandb:
            if hasattr(wandb, 'get_run'):
                run = wandb.get_run()
                wandb_id = getattr(run, 'id', None) if run else None
            else:
                wandb_id = getattr(wandb, 'id', None)
        
        # 恢复检查点: 包含所有恢复训练所需的状态
        resume_data = {
            'model': state_dict,
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'step': step,
            'world_size': dist.get_world_size() if dist.is_initialized() else 1,
            'wandb_id': wandb_id
        }
        # 保存额外的状态（如 GradScaler）
        for key, value in kwargs.items():
            if value is not None:
                if hasattr(value, 'state_dict'):
                    if isinstance(value, DistributedDataParallel):
                        resume_data[key] = value.module.state_dict()
                    else:
                        resume_data[key] = value.state_dict()
                else:
                    resume_data[key] = value
        
        resume_tmp = resume_path + '.tmp'
        torch.save(resume_data, resume_tmp)
        os.replace(resume_tmp, resume_path)
    else:  
        # ═══ 加载模式 / Load Mode ═══
        if os.path.exists(resume_path):
            ckp_data = torch.load(resume_path, map_location='cpu')
            
            # GPU 数量变化处理: 调整 step 以匹配新的总 batch size
            # 例如: 4 GPU → 2 GPU, 每个 GPU 的 batch 翻倍，step 减半
            saved_ws = ckp_data.get('world_size', 1)
            current_ws = dist.get_world_size() if dist.is_initialized() else 1
            if saved_ws != current_ws:
                ckp_data['step'] = ckp_data['step'] * saved_ws // current_ws
                Logger(f'GPU数量变化({saved_ws}→{current_ws})，step已自动转换为{ckp_data["step"]}')
            return ckp_data
        return None


# ══════════════════════════════════════════════════════════════════════════════
# 视觉语言模型 (VLM) 的 Collate 函数
# VLM Batch Collation Function
# ══════════════════════════════════════════════════════════════════════════════

def vlm_collate_fn(batch):
    """
    纯视觉语言模型的 batch 整理函数。
    Collation function for vision-language model (no audio).
    
    比 omni_collate_fn 简单，因为没有音频数据需要处理
    Simpler than omni_collate_fn since there's no audio data
    """
    input_ids = torch.stack([b[0] for b in batch])
    labels = torch.stack([b[1] for b in batch])
    pixel_data = [b[2] for b in batch]
    if hasattr(pixel_data[0], 'keys'):
        pixel_values = {k: torch.stack([d[k] for d in pixel_data]) for k in pixel_data[0].keys()}
    else:
        pixel_values = torch.stack(pixel_data)
    return input_ids, labels, pixel_values


# ══════════════════════════════════════════════════════════════════════════════
# 跳过前N个batch的采样器 / Skip-Batch Sampler (for Resume Training)
# ══════════════════════════════════════════════════════════════════════════════

class SkipBatchSampler(Sampler):
    """
    跳过前 skip_batches 个 batch 的采样器。
    Sampler that skips the first skip_batches batches.
    
    用途 / Use Case:
    续训时，上一个训练阶段已经处理了前 N 个 batch，
    需要跳过它们以避免重复训练相同的数据。
    When resuming, skip batches already processed in previous run.
    
    参数 / Args:
        sampler:      原始采样器 (DistributedSampler 或 index list)
        batch_size:   batch 大小
        skip_batches: 跳过的 batch 数量
    
    TODO: 升级到 DeepSpeed 时，SkipBatchSampler 可能不再需要
    TODO: DeepSpeed has its own resume mechanism
    TODO: DeepSpeed 的 resume 机制直接恢复数据加载位置
    """
    def __init__(self, sampler, batch_size, skip_batches=0):
        self.sampler = sampler
        self.batch_size = batch_size
        self.skip_batches = skip_batches
    
    def __iter__(self):
        batch = []
        skipped = 0
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:
                    skipped += 1
                    batch = []
                    continue
                yield batch
                batch = []
        # 处理最后一个不完整的 batch
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch
    
    def __len__(self):
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size
        return max(0, total_batches - self.skip_batches)
