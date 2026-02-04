# 模型改进实验方案

## 📋 实验总览

本实验方案旨在系统地评估三大核心改进对MMFformer模型性能的提升效果。

**改进模块：**
1. 跨模态对比学习 (Contrastive Learning)
2. 注意力池化 (Attention Pooling)
3. 多尺度时序特征金字塔 (Multi-Scale Pyramid)

---

## 🎯 实验目标

1. **消融实验**：验证每个改进模块的独立贡献
2. **组合实验**：寻找最优改进组合
3. **跨数据集验证**：评估模型泛化能力
4. **超参数调优**：优化关键超参数

---

## 📊 实验设计

### 实验1：消融实验 (Ablation Study)

**目的：** 验证每个改进模块的独立效果

| 实验编号 | 对比学习 | 注意力池化 | 多尺度特征 | 预期F1提升 |
|---------|---------|-----------|-----------|-----------|
| **Baseline** | ❌ | ❌ | ❌ | 0% (基线) |
| **Exp1-A** | ✅ | ❌ | ❌ | +2-4% |
| **Exp1-B** | ❌ | ✅ | ❌ | +1-2% |
| **Exp1-C** | ❌ | ❌ | ✅ | +1-3% |
| **Exp1-AB** | ✅ | ✅ | ❌ | +3-5% |
| **Exp1-AC** | ✅ | ❌ | ✅ | +3-6% |
| **Exp1-BC** | ❌ | ✅ | ✅ | +2-4% |
| **Exp1-ABC** | ✅ | ✅ | ✅ | +5-8% |

**运行命令：**

```bash
# Baseline (原始模型)
python mainkfold.py --train True --model MultiModalDepDet \
    --fusion it --dataset dvlog-dataset --num_folds 10 --epochs 225

# Exp1-A: 仅对比学习
python mainkfold_enhanced.py --train True --model MultiModalDepDetEnhanced \
    --fusion it --dataset dvlog-dataset --num_folds 10 --epochs 225 \
    --use_contrastive True --use_attention_pooling False --use_multi_scale False

# Exp1-B: 仅注意力池化
python mainkfold_enhanced.py --train True --model MultiModalDepDetEnhanced \
    --fusion it --dataset dvlog-dataset --num_folds 10 --epochs 225 \
    --use_contrastive False --use_attention_pooling True --use_multi_scale False

# Exp1-C: 仅多尺度特征
python mainkfold_enhanced.py --train True --model MultiModalDepDetEnhanced \
    --fusion it --dataset dvlog-dataset --num_folds 10 --epochs 225 \
    --use_contrastive False --use_attention_pooling False --use_multi_scale True

# Exp1-ABC: 完整改进
python mainkfold_enhanced.py --train True --model MultiModalDepDetEnhanced \
    --fusion it --dataset dvlog-dataset --num_folds 10 --epochs 225 \
    --use_contrastive True --use_attention_pooling True --use_multi_scale True
```

---

### 实验2：超参数调优

**目的：** 优化关键超参数

#### 2.1 对比学习权重 (λ_contrast)

| 实验编号 | λ_contrast | 预期效果 |
|---------|-----------|---------|
| Exp2-A1 | 0.05 | 过小，对齐不足 |
| **Exp2-A2** | **0.1** | **最优（推荐）** |
| Exp2-A3 | 0.2 | 可能过拟合对比任务 |
| Exp2-A4 | 0.5 | 过大，主任务受损 |

**运行命令：**

```bash
# 测试不同对比损失权重
for lambda in 0.05 0.1 0.2 0.5; do
    python mainkfold_enhanced.py --train True \
        --model MultiModalDepDetEnhanced --fusion it \
        --dataset dvlog-dataset --num_folds 10 --epochs 225 \
        --use_contrastive True --contrastive_weight $lambda \
        --save_dir ./experiments/hyperparam/lambda_${lambda}
done
```

#### 2.2 对比学习温度 (τ)

| 实验编号 | Temperature | 预期效果 |
|---------|------------|---------|
| Exp2-B1 | 0.03 | 过敏感，难训练 |
| **Exp2-B2** | **0.07** | **最优（推荐）** |
| Exp2-B3 | 0.1 | 适中 |
| Exp2-B4 | 0.2 | 过平滑，区分度低 |

#### 2.3 对比学习投影维度

| 实验编号 | Proj Dim | 预期效果 |
|---------|---------|---------|
| Exp2-C1 | 128 | 可能信息损失 |
| **Exp2-C2** | **256** | **最优（推荐）** |
| Exp2-C3 | 512 | 过拟合风险 |

---

### 实验3：跨数据集验证

**目的：** 评估模型泛化能力

| 实验编号 | 训练集 | 测试集 | 目的 |
|---------|-------|-------|------|
| Exp3-A | D-Vlog | LMVD | 数据集A → B |
| Exp3-B | LMVD | D-Vlog | 数据集B → A |
| Exp3-C | D-Vlog + LMVD | D-Vlog + LMVD | 联合训练 |

**运行命令：**

```bash
# Exp3-A: D-Vlog → LMVD
python mainkfold_enhanced.py --train True --model MultiModalDepDetEnhanced \
    --fusion it --dataset dvlog-dataset --num_folds 10 --epochs 225 \
    --cross_infer True --test_dataset lmvd-dataset

# Exp3-B: LMVD → D-Vlog
python mainkfold_enhanced.py --train True --model MultiModalDepDetEnhanced \
    --fusion lt --dataset lmvd-dataset --num_folds 10 --epochs 225 \
    --cross_infer True --test_dataset dvlog-dataset
```

---

### 实验4：融合策略对比

**目的：** 验证改进在不同融合策略下的效果

| 实验编号 | 融合策略 | 数据集 | 基线F1 | 改进后F1 | 提升幅度 |
|---------|---------|-------|--------|---------|---------|
| Exp4-A | LT | LMVD | 90.48% | ? | ? |
| Exp4-B | IT | D-Vlog | 90.92% | ? | ? |
| Exp4-C | IA | D-Vlog | ~89% | ? | ? |

**运行命令：**

```bash
# 测试不同融合策略
for fusion in lt it ia; do
    python mainkfold_enhanced.py --train True \
        --model MultiModalDepDetEnhanced --fusion $fusion \
        --dataset dvlog-dataset --num_folds 10 --epochs 225 \
        --use_contrastive True --use_attention_pooling True \
        --use_multi_scale True
done
```

---

## 📈 评估指标

### 主要指标
1. **Accuracy** - 准确率
2. **Precision** - 精确率
3. **Recall** - 召回率
4. **F1-Score** - F1值（主要指标）
5. **Weighted/Unweighted** 指标

### 辅助指标
6. **训练时间** - 每epoch时间
7. **推理速度** - FPS
8. **内存占用** - GPU Memory
9. **模型参数量** - #Params

---

## 🔬 详细实验流程

### Phase 1: 快速验证 (Week 1)

**目标：** 在小规模数据上快速验证可行性

1. **数据准备**
   - 使用10%数据（~100样本）
   - 2折交叉验证
   - 减少epoch至50

2. **运行消融实验**
   ```bash
   # 快速测试脚本
   bash scripts/experiments/quick_ablation.sh
   ```

3. **预期产出**
   - 初步验证改进有效性
   - 识别明显问题
   - 调整超参数范围

### Phase 2: 完整消融实验 (Week 2-3)

**目标：** 系统评估每个模块的贡献

1. **运行所有消融实验**
   ```bash
   bash scripts/experiments/full_ablation.sh
   ```

2. **结果分析**
   - 绘制消融图表
   - 计算统计显著性（t-test）
   - 生成对比表格

3. **预期产出**
   - 确定最优模块组合
   - 量化每个改进的贡献
   - 论文消融实验章节

### Phase 3: 超参数优化 (Week 3-4)

**目标：** 找到最优超参数配置

1. **网格搜索**
   ```bash
   bash scripts/experiments/hyperparam_search.sh
   ```

2. **结果可视化**
   - 超参数敏感性曲线
   - 热力图展示交互效应

3. **预期产出**
   - 最优超参数配置
   - 超参数选择指南

### Phase 4: 完整训练与评估 (Week 4-5)

**目标：** 使用最优配置训练完整模型

1. **训练最优模型**
   ```bash
   python mainkfold_enhanced.py --train True \
       --model MultiModalDepDetEnhanced --fusion it \
       --dataset dvlog-dataset --num_folds 10 --epochs 225 \
       --use_contrastive True --contrastive_weight 0.1 \
       --use_attention_pooling True --use_multi_scale True \
       --batch_size 16 --learning_rate 1e-5
   ```

2. **跨数据集验证**
   ```bash
   bash scripts/experiments/cross_dataset.sh
   ```

3. **注意力可视化**
   ```python
   # 生成注意力热力图
   python scripts/visualization/visualize_attention.py \
       --model_path weights/best_model.pt \
       --video_path data/sample_video.mp4
   ```

---

## 📊 结果分析模板

### 消融实验结果表

| 模型配置 | D-Vlog F1 | LMVD F1 | 平均提升 | 训练时间 |
|---------|-----------|---------|---------|---------|
| Baseline | 90.92% | 90.48% | - | 1.0x |
| +Contrastive | 92.5% | 92.0% | +1.8% | 1.05x |
| +Attention | 91.8% | 91.5% | +1.1% | 1.02x |
| +Multi-Scale | 92.2% | 91.8% | +1.5% | 1.08x |
| **Full** | **94.5%** | **93.5%** | **+3.4%** | 1.15x |

### 统计显著性检验

```python
# t-test 验证改进的统计显著性
from scipy.stats import ttest_rel

baseline_scores = [...]  # 10折F1
enhanced_scores = [...]  # 10折F1

t_stat, p_value = ttest_rel(baseline_scores, enhanced_scores)
print(f"t-statistic: {t_stat:.4f}, p-value: {p_value:.4f}")
# 如果 p < 0.05，则改进显著
```

---

## 📝 实验记录表格

### 实验日志模板

```markdown
## 实验 1-A: 跨模态对比学习

**日期：** 2026-02-XX
**负责人：** XXX

### 配置
- 模型：MultiModalDepDetEnhanced
- 数据集：D-Vlog
- 融合策略：IT
- 改进：仅对比学习（λ=0.1）
- Epochs：225
- Batch Size：16

### 结果
| Fold | Accuracy | Precision | Recall | F1 | 训练时间 |
|------|----------|-----------|--------|----|----|
| 1 | 82.5% | 90.1% | 94.2% | 92.1% | 45min |
| 2 | 81.8% | 89.5% | 93.8% | 91.6% | 44min |
| ... | ... | ... | ... | ... | ... |
| **平均** | **82.0%** | **89.8%** | **94.0%** | **91.9%** | **45min** |

**对比基线（IT融合）：**
- F1: 90.92% → 91.9% (+0.98%)
- 训练时间：43min → 45min (+5%)

### 分析
1. **性能提升**：对比学习带来约1%的F1提升
2. **训练稳定性**：各折方差减小，更稳定
3. **计算开销**：增加5%训练时间，可接受

### 结论
✅ 对比学习有效，建议保留

### 可视化
- 损失曲线：`experiments/exp1a/loss_curve.png`
- 混淆矩阵：`experiments/exp1a/confusion_matrix.png`
```

---

## 🎨 可视化脚本

### 1. 注意力权重可视化

```bash
python scripts/visualization/plot_attention.py \
    --model_path weights/enhanced_it_fold0/best_model.pt \
    --video_id sample_001 \
    --output_dir visualizations/
```

**预期输出：**
- 音频注意力时序曲线
- 视频注意力时序曲线
- 关键时刻标注

### 2. 消融实验对比图

```python
# scripts/visualization/plot_ablation.py
import matplotlib.pyplot as plt
import numpy as np

models = ['Baseline', '+Contrast', '+Attention', '+Multi-Scale', 'Full']
f1_scores = [90.92, 92.5, 91.8, 92.2, 94.5]

plt.figure(figsize=(10, 6))
bars = plt.bar(models, f1_scores, color=['gray', 'blue', 'green', 'orange', 'red'])
plt.ylabel('F1-Score (%)', fontsize=14)
plt.title('Ablation Study Results (D-Vlog Dataset)', fontsize=16)
plt.ylim([88, 96])

# 添加数值标签
for bar, score in zip(bars, f1_scores):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
            f'{score:.2f}%', ha='center', va='bottom', fontsize=12)

plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('ablation_results.png', dpi=300)
```

---

## ⏱️ 时间规划

| 阶段 | 任务 | 时间 | 负责人 |
|-----|------|------|--------|
| Week 1 | 快速验证 | 5天 | XXX |
| Week 2-3 | 完整消融实验 | 10天 | XXX |
| Week 3-4 | 超参数优化 | 7天 | XXX |
| Week 4-5 | 完整训练与评估 | 10天 | XXX |
| Week 5 | 结果分析与撰写 | 3天 | XXX |

**总计：** 约5周（35天）

---

## 📦 实验产出

### 代码
- ✅ `MultiModalDepDetEnhanced.py` - 增强模型
- ✅ `mainkfold_enhanced.py` - 训练脚本
- ✅ `enhanced_modules.py` - 改进模块
- ⬜ `scripts/experiments/` - 实验脚本集合

### 文档
- ✅ `MODEL_IMPROVEMENT_PROPOSAL.md` - 改进方案
- ✅ `EXPERIMENT_PLAN.md` - 实验方案（本文档）
- ⬜ `EXPERIMENT_RESULTS.md` - 实验结果总结

### 数据
- ⬜ `experiments/ablation/` - 消融实验结果
- ⬜ `experiments/hyperparam/` - 超参数搜索结果
- ⬜ `experiments/cross_dataset/` - 跨数据集验证结果
- ⬜ `visualizations/` - 可视化图表

### 模型
- ⬜ `weights/enhanced_models/` - 训练好的模型
- ⬜ `checkpoints/` - 训练检查点

---

## 🚀 快速开始

### 1. 环境准备
```bash
# 激活环境
conda activate mmfformer

# 验证安装
python src/models/enhanced_modules.py
```

### 2. 快速测试（2折，50 epochs）
```bash
python mainkfold_enhanced.py --train True \
    --model MultiModalDepDetEnhanced --fusion it \
    --dataset dvlog-dataset --num_folds 2 --epochs 50 \
    --use_contrastive True --use_attention_pooling True \
    --use_multi_scale True --batch_size 8
```

### 3. 完整训练（10折，225 epochs）
```bash
# Windows: 推荐使用训练脚本
.\scripts\train\train_enhanced.ps1

# Linux/macOS: 推荐使用训练脚本
bash scripts/train/train_enhanced.sh
```

---

## 📞 联系与支持

**问题反馈：**
- 模型相关：查看 `docs/MODEL_IMPROVEMENT_PROPOSAL.md`
- 实验相关：本文档
- Bug报告：GitHub Issues

**最后更新：** 2026-02-01
**版本：** v1.0
