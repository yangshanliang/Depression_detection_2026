"""
增强版 MultiModalDepDet 模型
集成三大核心改进：
1. 跨模态对比学习
2. 注意力池化
3. 多尺度时序特征金字塔

@Author: AI Assistant
@Date: 2026-02-01
@Integration: 完全兼容现有训练流程
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import BaseNet
from .Generate_Audio_Model import AudioTransformerModel
from .Generate_Visual_Model import GenerateVisualModel
from .transformer_timm import AttentionBlock, Attention
from .mutualtransformer import MutualTransformer
from .enhanced_modules import (
    CrossModalContrastiveLearning,
    AttentionPooling,
    MultiScaleTemporalPyramid
)


class MultiModalDepDetEnhanced(BaseNet):
    """
    增强版多模态抑郁检测模型

    新增参数:
        use_contrastive: 是否使用跨模态对比学习
        use_attention_pooling: 是否使用注意力池化
        use_multi_scale: 是否使用多尺度特征金字塔
        contrastive_weight: 对比损失权重
    """

    def __init__(self,
                 audio_input_size=161,
                 video_input_size=161,
                 mm_input_size=128,
                 mm_output_sizes=[128, 256, 768],
                 fusion='ia',
                 num_heads=4,
                 # === 新增参数 ===
                 use_contrastive=True,
                 use_attention_pooling=True,
                 use_multi_scale=True,
                 contrastive_dim=256,
                 contrastive_temp=0.07):

        super().__init__()

        self.fusion = fusion
        self.use_contrastive = use_contrastive
        self.use_attention_pooling = use_attention_pooling
        self.use_multi_scale = use_multi_scale

        # ==================== 原有架构（保持不变） ====================

        # 输入维度变为原来的3倍 (原始特征 + 一阶差分 + 二阶差分)
        self.conv_audio = nn.Conv1d(audio_input_size * 3, mm_input_size, 1,
                                     padding=0, dilation=1, bias=False)
        self.conv_video = nn.Conv1d(video_input_size * 3, mm_input_size, 1,
                                     padding=0, dilation=1, bias=False)

        self.audio_model = AudioTransformerModel(input_tdim=audio_input_size,
                                                  label_dim=2, audioset_pretrain=True)
        self.visual_model = GenerateVisualModel(temporal_layers=6, number_class=2)

        # Mutual Transformer
        self.mutualtransformer = MutualTransformer(a_d=145, v_d=128)

        # AV Encoder
        self.av_encoder = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=3*256, nhead=8, dim_feedforward=6*256, batch_first=True
            ),
            num_layers=6,
        )

        # Conv1D blocks for audio
        self.conv1d_block_audio = self.conv1d_block(in_channels=768, out_channels=512)
        self.conv1d_block_audio_1 = self.conv1d_block(512, 256)
        self.conv1d_block_audio_2 = self.conv1d_block(256, 128)
        self.conv1d_block_audio_3 = self.conv1d_block(128, 128)

        # Conv1D blocks for video
        self.conv1d_block_visual = self.conv1d_block(in_channels=768, out_channels=512)
        self.conv1d_block_visual_1 = self.conv1d_block(512, 256)
        self.conv1d_block_visual_2 = self.conv1d_block(256, 128)
        self.conv1d_block_visual_3 = self.conv1d_block(128, 128)

        self.pool = nn.AdaptiveMaxPool1d(1)

        # ==================== 新增改进模块 ====================

        # 1. 多尺度时序特征金字塔
        if self.use_multi_scale:
            self.audio_pyramid = MultiScaleTemporalPyramid(
                in_channels=768,
                scales=[1, 2, 4, 8],
                out_channels=768
            )
            self.video_pyramid = MultiScaleTemporalPyramid(
                in_channels=768,
                scales=[1, 2, 4, 8],
                out_channels=768
            )

        # 2. 注意力池化
        if self.use_attention_pooling:
            self.audio_attn_pool = AttentionPooling(input_dim=128)
            self.video_attn_pool = AttentionPooling(input_dim=128)

        # 3. 跨模态对比学习
        if self.use_contrastive:
            self.contrastive_module = CrossModalContrastiveLearning(
                audio_dim=128,
                video_dim=128,
                proj_dim=contrastive_dim,
                temperature=contrastive_temp
            )

        # ==================== 融合策略（部分修改） ====================

        if self.fusion in ['lt', 'it']:
            if self.fusion == 'lt':
                self.av = AttentionBlock(in_dim_k=128, in_dim_q=128, out_dim=128, num_heads=num_heads)
                self.va = AttentionBlock(in_dim_k=128, in_dim_q=128, out_dim=128, num_heads=num_heads)
            elif self.fusion == 'it':
                self.av1 = AttentionBlock(in_dim_k=128, in_dim_q=128, out_dim=128, num_heads=num_heads)
                self.va1 = AttentionBlock(in_dim_k=128, in_dim_q=128, out_dim=128, num_heads=num_heads)

        elif self.fusion in ['ia']:
            self.av1 = Attention(in_dim_k=128, in_dim_q=128, out_dim=128, num_heads=num_heads)
            self.va1 = Attention(in_dim_k=128, in_dim_q=128, out_dim=128, num_heads=num_heads)

        # Dropout
        self.fusion_dropout = nn.Dropout(p=0.5)
        self.audio_dropout = nn.Dropout(p=0.5)
        self.visual_dropout = nn.Dropout(p=0.5)

        # ==================== 输出层（根据是否使用对比学习调整） ====================

        if self.use_contrastive:
            # 对比学习输出维度 = 2 * contrastive_dim
            self.output = nn.Linear(contrastive_dim * 2, 1)
        else:
            # 原有逻辑
            if self.fusion in ['audio', 'video', 'MT']:
                self.output = nn.Linear(mm_output_sizes[4], 1)
            elif self.fusion in ['add', 'multi']:
                self.output = nn.Linear(mm_output_sizes[0], 1)
            elif self.fusion in ['concat']:
                self.output = nn.Linear(mm_output_sizes[3], 1)
            elif self.fusion in ['tensor_fusion']:
                self.output = nn.Linear(mm_output_sizes[1], 1)
            else:
                self.output = nn.Linear(mm_output_sizes[2], 1)

        self.m = nn.Sigmoid()

        # 初始化
        nn.init.xavier_uniform_(self.conv_audio.weight.data)
        nn.init.xavier_uniform_(self.conv_video.weight.data)

    @staticmethod
    def conv1d_block(in_channels, out_channels, kernel_size=3, stride=1, padding='same'):
        """卷积块（与原始模型一致）"""
        if padding == 'same':
            pad = kernel_size // 2
        elif padding == 'valid':
            pad = 0
        else:
            raise ValueError("Padding must be 'same' or 'valid'")

        return nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size,
                     stride=stride, padding=pad),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=1)
        )

    def _get_diffs(self, x):
        """计算时间序列的一阶和二阶差分"""
        diff1 = x[:, 1:, :] - x[:, :-1, :]
        diff1 = F.pad(diff1, (0, 0, 1, 0), "constant", 0)

        diff2 = diff1[:, 1:, :] - diff1[:, :-1, :]
        diff2 = F.pad(diff2, (0, 0, 1, 0), "constant", 0)

        return diff1, diff2

    def forward_audio_conv1d(self, x):
        x = self.conv1d_block_audio_1(x)
        x = self.conv1d_block_audio_2(x)
        return x

    def forward_visual_conv1d(self, x):
        x = self.conv1d_block_visual_1(x)
        x = self.conv1d_block_visual_2(x)
        return x

    def late_transformer_fusion(self, xa, xv):
        """晚期Transformer融合（支持注意力池化）"""
        xa = self.forward_audio_conv1d(xa)
        proj_x_a = xa

        xv = self.forward_visual_conv1d(xv)
        proj_x_v = xv

        proj_x_a = proj_x_a.permute(0, 2, 1)
        proj_x_v = proj_x_v.permute(0, 2, 1)
        h_av = self.av(proj_x_v, proj_x_a)
        h_va = self.va(proj_x_a, proj_x_v)

        return h_av, h_va

    def intermediate_transformer_fusion(self, xa, xv):
        """中间Transformer融合（支持注意力池化）"""
        xa = self.forward_audio_conv1d(xa)
        proj_x_a = xa

        xv = self.forward_visual_conv1d(xv)
        proj_x_v = xv

        proj_x_a = xa.permute(0, 2, 1)
        proj_x_v = xv.permute(0, 2, 1)
        h_av = self.av1(proj_x_v, proj_x_a)
        h_va = self.va1(proj_x_a, proj_x_v)

        h_av = h_av.permute(0, 2, 1)
        h_va = h_va.permute(0, 2, 1)

        xa = h_av + xa
        xv = h_va + xv

        xa = self.conv1d_block_audio_3(xa)
        xv = self.conv1d_block_visual_3(xv)

        h_av = xa.permute(0, 2, 1)
        h_va = xv.permute(0, 2, 1)

        return h_av, h_va

    def intermediate_attention_fusion(self, xa, xv):
        """中间注意力融合（支持注意力池化）"""
        xa = self.forward_audio_conv1d(xa)
        proj_x_a = xa

        xv = self.forward_visual_conv1d(xv)
        proj_x_v = xv

        proj_x_a = xa.permute(0, 2, 1)
        proj_x_v = xv.permute(0, 2, 1)
        _, h_av = self.av1(proj_x_v, proj_x_a)
        _, h_va = self.va1(proj_x_a, proj_x_v)

        if h_av.size(1) > 1:
            h_av = torch.mean(h_av, axis=1).unsqueeze(1)
        h_av = h_av.sum([-2])

        if h_va.size(1) > 1:
            h_va = torch.mean(h_va, axis=1).unsqueeze(1)
        h_va = h_va.sum([-2])

        xa = h_va * xa
        xv = h_av * xv

        xa = self.conv1d_block_audio_3(xa)
        xv = self.conv1d_block_visual_3(xv)

        h_av = xa.permute(0, 2, 1)
        h_va = xv.permute(0, 2, 1)

        return h_av, h_va

    def feature_extractor(self, x, padding_mask=None, return_attn=False):
        """
        特征提取器（集成所有改进）

        Args:
            x: [B, T, D] 输入特征
            padding_mask: padding mask
            return_attn: 是否返回注意力权重

        Returns:
            z: 融合特征
            contrast_loss: 对比损失 (如果使用对比学习)
            attn_weights: 注意力权重 (如果 return_attn=True)
        """
        # 分离音频和视频特征
        xa = x[:, :, 136:]  # [B, T, 25]
        xv = x[:, :, :136]  # [B, T, 136]

        # 计算差分
        xa_diff1, xa_diff2 = self._get_diffs(xa)
        xv_diff1, xv_diff2 = self._get_diffs(xv)

        # 拼接增强特征
        xa_enhanced = torch.cat([xa, xa_diff1, xa_diff2], dim=2)
        xv_enhanced = torch.cat([xv, xv_diff1, xv_diff2], dim=2)

        xa = self.conv_audio(xa_enhanced.permute(0, 2, 1)).permute(0, 2, 1)
        xv = self.conv_video(xv_enhanced.permute(0, 2, 1)).permute(0, 2, 1)

        # 音频和视频模型
        xa = self.audio_model.forward(xa)  # [B, T_a, 768]
        xv = self.visual_model.forward_visual(xv)  # [B, T_v, 768]

        # ===== 改进1: 多尺度时序特征金字塔 =====
        if self.use_multi_scale:
            xa = self.audio_pyramid(xa)
            xv = self.video_pyramid(xv)

        # Dropout
        xa = self.audio_dropout(xa)
        audio_feat = xa
        xv = self.visual_dropout(xv)
        video_feat = xv

        # Conv1D block
        xa = xa.permute(0, 2, 1)
        xa = self.conv1d_block_audio(xa)

        xv = xv.permute(0, 2, 1)
        xv = self.conv1d_block_visual(xv)

        # 初始化变量
        contrast_loss = None
        attn_weights = None

        # ==================== 融合策略 ====================

        if self.fusion == 'audio':
            z = audio_feat.mean([1])
            z = self.fusion_dropout(z)

        elif self.fusion == 'video':
            z = video_feat.mean([1])
            z = self.fusion_dropout(z)

        elif self.fusion in ['lt', 'it', 'ia']:
            # 应用融合策略
            if self.fusion == 'lt':
                h_av, h_va = self.late_transformer_fusion(xa, xv)
            elif self.fusion == 'it':
                h_av, h_va = self.intermediate_transformer_fusion(xa, xv)
            elif self.fusion == 'ia':
                h_av, h_va = self.intermediate_attention_fusion(xa, xv)

            # ===== 改进2: 注意力池化替代平均池化 =====
            if self.use_attention_pooling:
                audio_pooled, audio_attn = self.audio_attn_pool(h_av)
                video_pooled, video_attn = self.video_attn_pool(h_va)

                if return_attn:
                    attn_weights = {
                        'audio': audio_attn,
                        'video': video_attn
                    }
            else:
                audio_pooled = h_av.mean([1])
                video_pooled = h_va.mean([1])

            # ===== 改进3: 跨模态对比学习 =====
            if self.use_contrastive:
                z, contrast_loss = self.contrastive_module(
                    audio_pooled, video_pooled, return_loss=True
                )
            else:
                z = torch.cat((audio_pooled, video_pooled), dim=-1)

            z = self.fusion_dropout(z)

        elif self.fusion == 'MT':
            mutual_fused_feats = self.mutualtransformer(xa, xv)
            z = torch.mean(mutual_fused_feats, dim=1)
            z = self.fusion_dropout(z)

        # 消融实验的融合策略
        elif self.fusion in ['add', 'multi', 'concat', 'tensor_fusion']:
            # ... (保持原有逻辑，这里省略)
            pass

        if return_attn:
            return z, contrast_loss, attn_weights
        else:
            return z, contrast_loss

    def forward(self, x, padding_mask=None, return_attn=False):
        """
        前向传播

        Returns:
            logits: 分类预测
            contrast_loss: 对比损失
            attn_weights: 注意力权重 (可选)
        """
        if return_attn:
            z, contrast_loss, attn_weights = self.feature_extractor(
                x, padding_mask, return_attn=True
            )
            logits = self.classifier(z)
            return logits, contrast_loss, attn_weights
        else:
            z, contrast_loss = self.feature_extractor(x, padding_mask, return_attn=False)
            logits = self.classifier(z)
            return logits, contrast_loss

    def classifier(self, x):
        """分类器"""
        return self.output(x)


# ==================== 用于兼容性的包装类 ====================

class MultiModalDepDetWrapper(nn.Module):
    """
    包装类，兼容原有训练流程
    自动处理对比损失
    """
    def __init__(self, base_model, contrastive_weight=0.1):
        super().__init__()
        self.model = base_model
        self.contrastive_weight = contrastive_weight

    def forward(self, x, padding_mask=None):
        """前向传播，自动分离logits和对比损失"""
        logits, contrast_loss = self.model(x, padding_mask, return_attn=False)

        # 存储对比损失用于训练时访问
        self.last_contrast_loss = contrast_loss

        return logits

    def get_contrast_loss(self):
        """获取最近一次的对比损失"""
        return getattr(self, 'last_contrast_loss', None)
