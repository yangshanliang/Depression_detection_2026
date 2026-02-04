# MMFformer: 多模态融合Transformer网络用于抑郁症检测

## 项目概述

本项目是论文《MMFformer: Multimodal Fusion Transformer Network for Depression Detection》的代码实现。该研究提出了一种基于多模态融合的Transformer网络，通过分析社交媒体视频博客（Vlog）中的视频和音频信息来检测抑郁症。

**论文来源**: IEEE International Conference on Systems, Man, and Cybernetics (SMC) 2025
**作者单位**: University of Waterloo, Mohamed bin Zayed University of Artificial Intelligence
**代码仓库**: https://github.com/rezwanh001/Large-Scale-Multimodal-Depression-Detection

## 研究背景

- **问题重要性**: 全球超过2.8亿人患有抑郁症，预计到2030年将成为全球主要健康负担
- **传统诊断局限**: 依赖临床访谈和主观评估，缺乏客观性
- **新机遇**: 社交媒体（特别是Vlog）提供了丰富的面部、声音和语言信号，可自然地传达情绪状态

## 核心创新点

### 1. 视频特征提取 (Video Feature Extraction)
- **架构**: 基于视觉Transformer (ViT) + 残差连接
- **功能**: 从动态面部表情中提取复杂的空间特征
- **关键技术**:
  - 1D卷积进行时序下采样
  - 线性patch嵌入
  - 可学习的分类token和位置编码
  - 多层Transformer块，每层包含自注意力机制和MLP
  - 残差连接增强特征学习

### 2. 音频特征提取 (Audio Feature Extraction)
- **架构**: Transformer编码器
- **功能**: 有效保留语音中与抑郁相关的时序依赖关系
- **关键技术**:
  - 音频波形转换为时频表示
  - 可学习的线性投影确保输入维度一致
  - Patch + 位置嵌入
  - 分类token和蒸馏token
  - 多头自注意力 + 前馈网络

### 3. 融合模块 (Fusion Module)
提出三种融合策略来增强模态间的交互：

#### (1) 晚期Transformer融合 (Late Transformer Fusion, LT)
- 使用独立的Transformer块处理各模态特征
- 通过交叉模态注意力机制融合（V→A 和 A→V）
- 最终池化、拼接后进行分类

#### (2) 中间Transformer融合 (Intermediate Transformer Fusion, IT)
- 在中间阶段引入跨模态融合
- 允许更早的模态间交互
- 包含额外的Conv1D层进行特征细化

#### (3) 中间注意力融合 (Intermediate Attention Fusion, IA)
- 基于注意力的中间级融合
- 使用点积相似度突出互相关特征
- 不直接融合特征表示，而是通过注意力权重

## 实验结果

### 数据集

#### D-Vlog数据集
- **规模**: 961个视频，约160小时，816个不同个体
- **来源**: YouTube
- **特征**:
  - 音频: OpenSMILE提取的eGeMAPS特征
  - 视频: Dlib提取的面部关键点
  - 每秒采样一次

#### LMVD数据集
- **规模**: 1,823个视频，约214小时，1,475人
- **来源**: Bilibili, TikTok, 新浪微博, YouTube
- **特征**:
  - 音频: VGGish嵌入
  - 视频: 面部动作单元、面部关键点、眼睛注视、头部姿态

### 性能表现

#### D-Vlog数据集
- **准确率 (Accuracy)**: 81.08%
- **精确率 (Precision)**: 89.24%
- **召回率 (Recall)**: 93.80%
- **F1分数**: 90.92%
- **最佳融合策略**: IT (中间Transformer融合)

#### LMVD数据集
- **准确率**: 80.71%
- **精确率**: 90.13%
- **召回率**: 91.12%
- **F1分数**: 90.48%
- **最佳融合策略**: LT (晚期Transformer融合)

### 与现有方法对比

#### D-Vlog数据集
- 相比之前最佳方法，F1分数提升 **13.92%**
- 准确率提升 **5.54%**
- 召回率提升 **6.81%**

#### LMVD数据集
- 相比之前最佳方法，F1分数提升 **7.74%**
- 精确率提升 **7.26%**

### 消融实验

测试了四种常见融合策略：
- **加法融合 (Add)**: LMVD表现最佳 (F1: 89.98%)
- **乘法融合 (Multi)**: 表现较差
- **拼接融合 (Concat)**: D-Vlog表现次佳 (F1: 88.33%)
- **张量融合网络 (TF)**: 表现最差

**结论**: 提出的三种融合策略（LT, IT, IA）均优于传统融合方法

### 跨数据集验证

- **D-Vlog训练 → LMVD测试**: IA融合最佳 (F1: 87.15%)
- **LMVD训练 → D-Vlog测试**: IA融合表现良好 (F1: 85.62%)
- **发现**: D-Vlog数据在跨数据集测试中更稳健，可能由于内容更多样化和真实

## 实现细节

### 训练配置
- **框架**: PyTorch
- **验证方式**: 10折交叉验证
- **批量大小**: 16
- **最大训练轮次**: 225
- **优化器**: Adam
  - 学习率: 1e-5
  - 权重衰减: 0.1
  - Epsilon: 1e-8
- **早停机制**: 15个epoch
- **硬件**: 2块 NVIDIA RTX A6000 GPU (48GB)

### 评估指标
- 准确率 (Accuracy)
- 精确率 (Precision)
- 召回率 (Recall)
- F1分数 (F1-Score)
- 每个指标报告加权平均 (WA) 和非加权平均 (UA)

## 网络架构详解

### 视频处理流程
1. 输入视频 → 时序下采样 (1D Conv)
2. 线性Patch嵌入
3. 添加分类token + 位置编码
4. N层Transformer块（自注意力 + MLP + 残差连接）
5. 输出高级视觉特征表示

### 音频处理流程
1. 音频波形 → 时频表示
2. 线性投影到固定尺寸
3. 2D卷积生成Patch嵌入
4. 双线性插值调整位置编码
5. 添加分类token和蒸馏token
6. Transformer编码器处理
7. 输出时序声学特征表示

### 融合流程
1. 视频和音频特征分别通过Conv1D层
2. 应用对应的融合策略（LT/IT/IA）
3. 池化 + 拼接
4. 分类层输出抑郁检测结果

## 主要发现

1. **多模态优于单模态**: 音频+视频融合始终优于单独使用任一模态
2. **融合策略影响**: 最佳融合策略因数据集而异
   - D-Vlog: IT效果最佳
   - LMVD: LT效果最佳
3. **特征互补性**: 视觉特征捕捉面部表情，音频特征捕捉语音模式，两者结合提供更全面的抑郁指标
4. **泛化能力**: IA融合在跨数据集验证中表现出更好的泛化能力

## 未来工作方向

1. **真实环境评估**: 使用真实环境采集的原始数据评估性能
2. **更多模态**: 考虑整合文本和生理数据（如心率、EEG）
3. **大语言模型**: 部署LLM增强跨域抑郁检测的特征表示
4. **临床应用**: 与临床专业人员合作，验证系统在实际诊断中的辅助作用

## 引用

如果您使用本代码，请引用原论文：

```bibtex
@inproceedings{haque2025mmfformer,
  title={MMFformer: Multimodal Fusion Transformer Network for Depression Detection},
  author={Haque, Md Rezwanul and Islam, Md. Milon and Raju, S M Taslim Uddin and Altaheri, Hamdi and Nassar, Lobna and Karray, Fakhri},
  booktitle={Proceedings of the 2025 IEEE International Conference on Systems, Man, and Cybernetics (SMC)},
  year={2025},
  organization={IEEE}
}
```

## 相关资源

- **论文**: arXiv:2508.06701v1 [cs.CV]
- **代码仓库**: https://github.com/rezwanh001/Large-Scale-Multimodal-Depression-Detection
- **联系方式**: rezwan@uwaterloo.ca

## 许可证

请参考原仓库的许可证信息。

## 致谢

本研究由加拿大滑铁卢大学模式分析与机器智能中心和阿联酋穆罕默德·本·扎耶德人工智能大学共同完成。
