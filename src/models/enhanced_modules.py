"""
MMFformer 改进模块 - 优先级实现
包含：跨模态对比学习 + 注意力池化 + 多尺度特征

@Author: AI Assistant
@Date: 2026-02-01
@Version: v1.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 【改进一】跨模态对比学习模块 ⭐⭐⭐⭐⭐
# ============================================================================

class CrossModalContrastiveLearning(nn.Module):
    """
    跨模态对比学习模块

    理论依据:
    1. CLIP启发的跨模态对齐
    2. InfoNCE损失拉近同一样本的音视频特征，推远不同样本
    3. 抑郁状态下音频(单调)和视频(低落)应在特征空间接近

    预期提升: 2-4% F1
    """
    def __init__(self, audio_dim=768, video_dim=768, proj_dim=256, temperature=0.07):
        super().__init__()
        self.temperature = temperature

        # 投影层：将音频和视频特征映射到统一空间
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, proj_dim)
        )

        self.video_proj = nn.Sequential(
            nn.Linear(video_dim, proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, proj_dim)
        )

        # Layer Norm 提升训练稳定性
        self.audio_norm = nn.LayerNorm(proj_dim)
        self.video_norm = nn.LayerNorm(proj_dim)

    def contrastive_loss(self, audio_emb, video_emb):
        """
        计算跨模态对比损失 (InfoNCE)

        Args:
            audio_emb: [B, D] 音频嵌入
            video_emb: [B, D] 视频嵌入

        Returns:
            对比损失标量
        """
        batch_size = audio_emb.size(0)

        # L2归一化
        audio_emb = F.normalize(audio_emb, dim=-1)
        video_emb = F.normalize(video_emb, dim=-1)

        # 计算相似度矩阵 [B, B]
        logits = torch.matmul(audio_emb, video_emb.T) / self.temperature

        # 对角线为正样本，其余为负样本
        labels = torch.arange(batch_size, device=logits.device)

        # 双向对比损失
        loss_a2v = F.cross_entropy(logits, labels)
        loss_v2a = F.cross_entropy(logits.T, labels)

        return (loss_a2v + loss_v2a) / 2

    def forward(self, audio_feat, video_feat, return_loss=True):
        """
        前向传播

        Args:
            audio_feat: [B, T_a, D_a] 或 [B, D_a]
            video_feat: [B, T_v, D_v] 或 [B, D_v]
            return_loss: 是否返回对比损失

        Returns:
            fused_feat: 融合特征
            contrast_loss: 对比损失 (如果 return_loss=True)
        """
        # 如果是时序特征，先平均池化
        if len(audio_feat.shape) == 3:
            audio_feat = audio_feat.mean(dim=1)  # [B, D]
        if len(video_feat.shape) == 3:
            video_feat = video_feat.mean(dim=1)  # [B, D]

        # 投影到统一空间
        audio_emb = self.audio_norm(self.audio_proj(audio_feat))
        video_emb = self.video_norm(self.video_proj(video_feat))

        # 计算对比损失
        if return_loss:
            contrast_loss = self.contrastive_loss(audio_emb, video_emb)
        else:
            contrast_loss = None

        # 融合特征（拼接）
        fused = torch.cat([audio_emb, video_emb], dim=-1)

        return fused, contrast_loss


# ============================================================================
# 【改进二】注意力池化模块 ⭐⭐⭐⭐⭐
# ============================================================================

class AttentionPooling(nn.Module):
    """
    基于注意力的自适应时序池化

    理论依据:
    1. 替代简单平均池化，自动学习重要时间步权重
    2. 抑郁检测中某些关键时刻（情绪低落瞬间）更重要
    3. 软注意力机制实现端到端可微

    预期提升: 1-2% F1 + 可解释性增强
    """
    def __init__(self, input_dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or input_dim // 4

        # 注意力打分网络
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, mask=None):
        """
        前向传播

        Args:
            x: [B, T, D] 时序特征
            mask: [B, T] padding mask (optional)

        Returns:
            pooled: [B, D] 池化后的特征
            attention_weights: [B, T] 注意力权重 (用于可视化)
        """
        # 计算注意力分数 [B, T, 1]
        attn_scores = self.attention(x)

        # 处理 padding mask
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask.unsqueeze(-1) == 0, -1e9)

        # Softmax 归一化
        attn_weights = F.softmax(attn_scores, dim=1)  # [B, T, 1]

        # 加权聚合
        pooled = torch.sum(x * attn_weights, dim=1)  # [B, D]

        return pooled, attn_weights.squeeze(-1)


# ============================================================================
# 【改进三】多尺度时序特征金字塔 ⭐⭐⭐⭐
# ============================================================================

class MultiScaleTemporalPyramid(nn.Module):
    """
    多尺度时序特征金字塔

    理论依据:
    1. 抑郁症状在不同时间尺度表现：微表情(瞬时)、语调(秒级)、情绪(分钟级)
    2. FPN启发，结合细粒度和粗粒度特征
    3. 类似计算机视觉中的多尺度目标检测

    预期提升: 1-3% F1
    """
    def __init__(self, in_channels, scales=[1, 2, 4, 8], out_channels=None):
        super().__init__()
        out_channels = out_channels or in_channels
        self.scales = scales

        # 每个尺度的卷积层
        self.scale_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels, out_channels // len(scales),
                         kernel_size=scale, stride=scale, padding=0),
                nn.BatchNorm1d(out_channels // len(scales)),
                nn.ReLU(inplace=True)
            ) for scale in scales
        ])

        # 特征融合
        self.fusion_conv = nn.Conv1d(out_channels, out_channels, kernel_size=1)
        self.fusion_norm = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        """
        前向传播

        Args:
            x: [B, T, D] 时序特征

        Returns:
            fused: [B, T, D] 多尺度融合特征
        """
        # [B, T, D] -> [B, D, T]
        x = x.transpose(1, 2)

        batch_size, channels, time_steps = x.shape
        multi_scale_feats = []

        # 提取多尺度特征
        for conv in self.scale_convs:
            feat = conv(x)  # [B, D/n, T/scale]

            # 上采样回原始时间长度
            if feat.size(-1) != time_steps:
                feat = F.interpolate(feat, size=time_steps, mode='linear', align_corners=False)

            multi_scale_feats.append(feat)

        # 拼接多尺度特征
        fused = torch.cat(multi_scale_feats, dim=1)  # [B, D, T]

        # 融合卷积
        fused = self.fusion_norm(self.fusion_conv(fused))

        # [B, D, T] -> [B, T, D]
        return fused.transpose(1, 2)


# ============================================================================
# 【改进四】增强的融合模块 (集成上述改进)
# ============================================================================

class EnhancedMultiModalFusion(nn.Module):
    """
    增强的多模态融合模块

    集成:
    1. 跨模态对比学习
    2. 注意力池化
    3. 多尺度特征金字塔

    使用方法:
        替换 MultiModalDepDet 中的融合部分
    """
    def __init__(self, audio_dim=768, video_dim=768, fusion_dim=256,
                 use_contrastive=True, use_multi_scale=True):
        super().__init__()

        self.use_contrastive = use_contrastive
        self.use_multi_scale = use_multi_scale

        # 多尺度特征提取
        if use_multi_scale:
            self.audio_pyramid = MultiScaleTemporalPyramid(audio_dim)
            self.video_pyramid = MultiScaleTemporalPyramid(video_dim)

        # 注意力池化
        self.audio_pooling = AttentionPooling(audio_dim)
        self.video_pooling = AttentionPooling(video_dim)

        # 跨模态对比学习
        if use_contrastive:
            self.contrastive_module = CrossModalContrastiveLearning(
                audio_dim, video_dim, fusion_dim
            )

        # 最终融合层
        final_dim = fusion_dim * 2 if use_contrastive else audio_dim + video_dim
        self.fusion_fc = nn.Sequential(
            nn.Linear(final_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

    def forward(self, audio_feat, video_feat, return_loss=True):
        """
        前向传播

        Args:
            audio_feat: [B, T_a, D_a] 音频时序特征
            video_feat: [B, T_v, D_v] 视频时序特征
            return_loss: 是否返回对比损失

        Returns:
            fused: [B, fusion_dim] 融合特征
            contrast_loss: 对比损失 (如果 return_loss=True)
            attention_weights: 字典，包含音频和视频的注意力权重
        """
        # 多尺度特征增强
        if self.use_multi_scale:
            audio_feat = self.audio_pyramid(audio_feat)
            video_feat = self.video_pyramid(video_feat)

        # 注意力池化
        audio_pooled, audio_attn = self.audio_pooling(audio_feat)
        video_pooled, video_attn = self.video_pooling(video_feat)

        # 跨模态对比学习
        if self.use_contrastive:
            fused, contrast_loss = self.contrastive_module(
                audio_pooled, video_pooled, return_loss
            )
        else:
            fused = torch.cat([audio_pooled, video_pooled], dim=-1)
            contrast_loss = None

        # 最终融合
        fused = self.fusion_fc(fused)

        # 收集注意力权重用于可视化
        attention_weights = {
            'audio': audio_attn,
            'video': video_attn
        }

        return fused, contrast_loss, attention_weights


# ============================================================================
# 【使用示例】集成到现有 MultiModalDepDet
# ============================================================================

class MultiModalDepDetEnhanced(nn.Module):
    """
    增强版 MultiModalDepDet

    使用方法:
        在 mainkfold.py 中:
        net = MultiModalDepDetEnhanced(**args.dvlog, fusion=args.fusion)
    """
    def __init__(self, audio_input_size=161, video_input_size=161,
                 fusion='it', num_heads=4):
        super().__init__()

        self.fusion = fusion

        # ... (保留原有的 audio_model, visual_model 等)

        # 替换原有融合模块为增强版本
        self.enhanced_fusion = EnhancedMultiModalFusion(
            audio_dim=768,
            video_dim=768,
            fusion_dim=256,
            use_contrastive=True,
            use_multi_scale=True
        )

        # 分类头
        self.classifier = nn.Linear(256, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, mask=None, return_loss=True):
        """
        前向传播

        Returns:
            logits: 分类预测
            contrast_loss: 对比损失
            attention_weights: 注意力权重（可视化用）
        """
        # 特征提取（复用原有代码）
        audio_feat = ...  # [B, T, 768]
        video_feat = ...  # [B, T, 768]

        # 增强融合
        fused, contrast_loss, attention_weights = self.enhanced_fusion(
            audio_feat, video_feat, return_loss
        )

        # 分类
        logits = self.classifier(fused)

        return logits, contrast_loss, attention_weights


# ============================================================================
# 【训练时的损失函数】
# ============================================================================

def combined_loss(logits, labels, contrast_loss, lambda_contrast=0.1):
    """
    组合损失函数

    Args:
        logits: 分类预测
        labels: 真实标签
        contrast_loss: 跨模态对比损失
        lambda_contrast: 对比损失权重

    Returns:
        总损失
    """
    # 二分类损失
    classification_loss = F.binary_cross_entropy_with_logits(logits, labels)

    # 总损失
    if contrast_loss is not None:
        total_loss = classification_loss + lambda_contrast * contrast_loss

        return total_loss, {
            'total': total_loss.item(),
            'classification': classification_loss.item(),
            'contrastive': contrast_loss.item()
        }
    else:
        return classification_loss, {'total': classification_loss.item()}


# ============================================================================
# 【可视化工具】
# ============================================================================

def visualize_attention_weights(attention_weights, video_length, save_path):
    """
    可视化注意力权重，找出关键时刻

    Args:
        attention_weights: dict{'audio': [B, T_a], 'video': [B, T_v]}
        video_length: 视频总时长（秒）
        save_path: 保存路径
    """
    import matplotlib.pyplot as plt
    import numpy as np

    audio_attn = attention_weights['audio'][0].detach().cpu().numpy()
    video_attn = attention_weights['video'][0].detach().cpu().numpy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6))

    # 音频注意力
    time_audio = np.linspace(0, video_length, len(audio_attn))
    ax1.plot(time_audio, audio_attn, color='blue', linewidth=2)
    ax1.fill_between(time_audio, audio_attn, alpha=0.3, color='blue')
    ax1.set_ylabel('Attention Weight', fontsize=12)
    ax1.set_title('Audio Attention Weights (关键语音片段)', fontsize=14)
    ax1.grid(True, alpha=0.3)

    # 标注峰值（关键时刻）
    peaks = np.argsort(audio_attn)[-5:]  # Top 5
    for peak in peaks:
        ax1.axvline(time_audio[peak], color='red', linestyle='--', alpha=0.5)
        ax1.text(time_audio[peak], audio_attn[peak], f'{time_audio[peak]:.1f}s',
                fontsize=9, color='red')

    # 视频注意力
    time_video = np.linspace(0, video_length, len(video_attn))
    ax2.plot(time_video, video_attn, color='green', linewidth=2)
    ax2.fill_between(time_video, video_attn, alpha=0.3, color='green')
    ax2.set_xlabel('Time (seconds)', fontsize=12)
    ax2.set_ylabel('Attention Weight', fontsize=12)
    ax2.set_title('Video Attention Weights (关键表情帧)', fontsize=14)
    ax2.grid(True, alpha=0.3)

    # 标注峰值
    peaks = np.argsort(video_attn)[-5:]
    for peak in peaks:
        ax2.axvline(time_video[peak], color='red', linestyle='--', alpha=0.5)
        ax2.text(time_video[peak], video_attn[peak], f'{time_video[peak]:.1f}s',
                fontsize=9, color='red')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"注意力权重可视化已保存至: {save_path}")


if __name__ == "__main__":
    # 测试代码
    batch_size = 8
    audio_time = 146
    video_time = 129
    audio_dim = 768
    video_dim = 768

    # 模拟数据
    audio_feat = torch.randn(batch_size, audio_time, audio_dim)
    video_feat = torch.randn(batch_size, video_time, video_dim)
    labels = torch.randint(0, 2, (batch_size, 1)).float()

    # 测试增强融合模块
    print("=" * 60)
    print("测试增强融合模块")
    print("=" * 60)

    fusion_module = EnhancedMultiModalFusion(
        audio_dim=audio_dim,
        video_dim=video_dim,
        fusion_dim=256,
        use_contrastive=True,
        use_multi_scale=True
    )

    fused, contrast_loss, attn_weights = fusion_module(audio_feat, video_feat)

    print(f"输入: audio {audio_feat.shape}, video {video_feat.shape}")
    print(f"输出: fused {fused.shape}")
    print(f"对比损失: {contrast_loss.item():.4f}")
    print(f"音频注意力权重: {attn_weights['audio'].shape}")
    print(f"视频注意力权重: {attn_weights['video'].shape}")

    # 测试损失函数
    classifier = nn.Linear(256, 1)
    logits = classifier(fused)

    total_loss, loss_dict = combined_loss(logits, labels, contrast_loss, lambda_contrast=0.1)

    print(f"\n损失统计:")
    for key, value in loss_dict.items():
        print(f"  {key}: {value:.4f}")

    print("\n✅ 所有模块测试通过!")
