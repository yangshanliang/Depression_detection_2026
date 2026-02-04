# MMFformer 模型训练指南

## 目录
- [环境准备](#环境准备)
- [数据集准备](#数据集准备)
- [快速开始](#快速开始)
- [训练参数说明](#训练参数说明)
- [不同训练场景](#不同训练场景)
- [常见问题](#常见问题)

## 环境准备

### 1. 系统要求
- **操作系统**: Linux / Windows
- **Python**: 3.8+
- **GPU**: NVIDIA GPU（推荐 RTX A6000 或更高，至少 48GB 显存）
- **CUDA**: 11.0+

### 2. 安装依赖

虽然项目中没有提供 `requirements.txt`，但根据代码分析，需要以下依赖：

```bash
# 核心依赖
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 数据处理和训练
pip install numpy scikit-learn pyyaml tqdm

# 可选：用于实验追踪
pip install wandb

# 其他可能需要的库
pip install speechbrain transformers
```

### 3. 验证环境

```python
import torch
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")
print(f"CUDA版本: {torch.version.cuda}")
print(f"可用GPU数量: {torch.cuda.device_count()}")
```

## 数据集准备

### 支持的数据集

项目支持两个数据集：

1. **D-Vlog Dataset** (`dvlog-dataset`)
   - 961个视频样本
   - 约160小时
   - 音频特征: eGeMAPS (25维)
   - 视频特征: Dlib面部关键点 (136维)

2. **LMVD Dataset** (`lmvd-dataset`)
   - 1,823个视频样本
   - 约214小时
   - 音频特征: VGGish (128维)
   - 视频特征: 面部动作单元 + 关键点 (136维)

### 数据目录结构

```
data/
├── dvlog-dataset/
│   ├── 0/
│   │   ├── 0_acoustic.npy  # 音频特征
│   │   └── 0_visual.npy    # 视频特征
│   ├── 1/
│   │   ├── 1_acoustic.npy
│   │   └── 1_visual.npy
│   └── ...
└── lmvd-dataset/
    └── (同样结构)
```

**注意**: 您需要从官方渠道下载数据集并按上述格式组织。

## 快速开始

### 方法1: 使用提供的 Shell 脚本

项目提供了 `run.sh` 脚本，包含多个预配置的训练命令：

```bash
# 在 Linux/Mac 上
bash run.sh

# 在 Windows 上 (Git Bash 或 WSL)
bash run.sh
```

### 方法2: 手动运行 Python 脚本

#### 基础训练命令

```bash
# 在 D-Vlog 数据集上使用晚期Transformer融合(LT)训练
python mainkfold.py \
    --train True \
    --num_folds 10 \
    --epochs 125 \
    --batch_size 16 \
    --learning_rate 1e-5 \
    --model MultiModalDepDet \
    --fusion lt \
    --dataset dvlog-dataset
```

#### 在 LMVD 数据集上训练

```bash
python mainkfold.py \
    --train True \
    --num_folds 10 \
    --epochs 125 \
    --batch_size 16 \
    --learning_rate 1e-5 \
    --model MultiModalDepDet \
    --fusion lt \
    --dataset lmvd-dataset
```

## 训练参数说明

### 核心参数

| 参数 | 说明 | 默认值 | 可选值 |
|------|------|--------|--------|
| `--train` | 是否训练模式 | `False` | `True/False` |
| `--model` | 模型类型 | `MultiModalDepDet` | `MultiModalDepDet` |
| `--dataset` | 数据集名称 | `dvlog-dataset` | `dvlog-dataset`, `lmvd-dataset` |
| `--fusion` | 融合策略 | `lt` | `lt`, `it`, `ia`, `audio`, `video`, `no_fusion` |
| `--num_folds` | K折交叉验证的折数 | `10` | 任意整数 |
| `--epochs` | 训练轮数 | `125` | 任意整数 |
| `--batch_size` | 批次大小 | `16` | 根据GPU显存调整 |
| `--learning_rate` | 学习率 | `1e-5` | 浮点数 |

### 融合策略详解

- **`lt`** (Late Transformer Fusion): 晚期Transformer融合
  - 在LMVD数据集上表现最佳
  - F1分数: 90.48%

- **`it`** (Intermediate Transformer Fusion): 中间Transformer融合
  - 在D-Vlog数据集上表现最佳
  - F1分数: 90.92%

- **`ia`** (Intermediate Attention Fusion): 中间注意力融合
  - 跨数据集泛化能力最强

- **`audio`**: 仅使用音频模态
- **`video`**: 仅使用视频模态
- **`no_fusion`**: 不使用融合

### 优化器相关参数

| 参数 | 说明 | 默认值 | 可选值 |
|------|------|--------|--------|
| `--optimizer` | 优化器类型 | `Adam` | `Adam`, `AdamW`, `SGD`, `RMSProp` |
| `--lr_scheduler` | 学习率调度器 | `cos` | `cos`, `StepLR`, `Plateau` |
| `--weight_decay` | 权重衰减 | `1e-3` | 浮点数 |

### 其他参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--start_fold` | 从第几折开始训练 | `0` |
| `--resume_path` | 恢复训练的模型路径 | `''` |
| `--if_wandb` | 是否使用Wandb追踪 | `False` |
| `--device` | 计算设备 | `['cuda']` |
| `--num_heads` | 多头注意力的头数 | `8` |

## 不同训练场景

### 场景1: 完整的10折交叉验证训练

这是论文中使用的标准训练方式：

```bash
# D-Vlog 数据集 + IT融合（论文最佳）
python mainkfold.py \
    --train True \
    --num_folds 10 \
    --epochs 225 \
    --batch_size 16 \
    --learning_rate 1e-5 \
    --model MultiModalDepDet \
    --fusion it \
    --dataset dvlog-dataset

# LMVD 数据集 + LT融合（论文最佳）
python mainkfold.py \
    --train True \
    --num_folds 10 \
    --epochs 225 \
    --batch_size 16 \
    --learning_rate 1e-5 \
    --model MultiModalDepDet \
    --fusion lt \
    --dataset lmvd-dataset
```

### 场景2: 单模态训练（消融实验）

```bash
# 仅音频模态
python mainkfold.py \
    --train True \
    --num_folds 10 \
    --epochs 250 \
    --batch_size 16 \
    --learning_rate 1e-5 \
    --model MultiModalDepDet \
    --fusion audio \
    --dataset dvlog-dataset

# 仅视频模态
python mainkfold.py \
    --train True \
    --num_folds 10 \
    --epochs 250 \
    --batch_size 16 \
    --learning_rate 1e-5 \
    --model MultiModalDepDet \
    --fusion video \
    --dataset dvlog-dataset
```

### 场景3: 跨数据集验证

训练在一个数据集上，测试在另一个数据集上：

```bash
# 在 D-Vlog 上训练，在 LMVD 上测试
python mainkfold.py \
    --train True \
    --num_folds 10 \
    --epochs 225 \
    --batch_size 8 \
    --learning_rate 1e-5 \
    --model MultiModalDepDet \
    --fusion lt \
    --dataset lmvd-dataset \
    --cross_infer True
```

### 场景4: 从断点恢复训练

```bash
python mainkfold.py \
    --train True \
    --num_folds 10 \
    --epochs 225 \
    --batch_size 16 \
    --learning_rate 1e-5 \
    --model MultiModalDepDet \
    --fusion it \
    --dataset dvlog-dataset \
    --resume_path "./weights/dvlog-dataset_MultiModalDepDet_it_0/checkpoints/best_model.pt"
```

### 场景5: 从特定折开始训练

```bash
# 从第5折开始（跳过0-4折）
python mainkfold.py \
    --train True \
    --num_folds 10 \
    --start_fold 5 \
    --epochs 225 \
    --batch_size 16 \
    --learning_rate 1e-5 \
    --model MultiModalDepDet \
    --fusion lt \
    --dataset dvlog-dataset
```

### 场景6: 仅测试（不训练）

```bash
python mainkfold.py \
    --train False \
    --num_folds 10 \
    --batch_size 16 \
    --model MultiModalDepDet \
    --fusion lt \
    --dataset dvlog-dataset
```

### 场景7: 使用 Wandb 实验追踪

```bash
# 首先登录 Wandb
wandb login

# 训练时启用 Wandb
python mainkfold.py \
    --train True \
    --num_folds 10 \
    --epochs 225 \
    --batch_size 16 \
    --learning_rate 1e-5 \
    --model MultiModalDepDet \
    --fusion lt \
    --dataset dvlog-dataset \
    --if_wandb True
```

## 训练输出说明

### 目录结构

训练过程中会创建以下目录：

```
weights/
└── {dataset}_{model}_{fusion}_{fold}/
    ├── checkpoints/
    │   └── best_model.pt      # 最佳模型检查点
    └── samples/               # （未使用）

results/
└── {dataset}_{model}_{fusion}_{fold}.txt  # 测试结果
```

### 检查点内容

每个 `best_model.pt` 包含：
- `epoch`: 保存时的epoch
- `arch`: 模型架构名称
- `state_dict`: 模型权重
- `optimizer`: 优化器状态
- `best_val_acc`: 最佳验证准确率

### 结果文件

`results/` 目录下的文本文件包含完整的测试指标：
- Accuracy (准确率)
- Precision (精确率)
- Recall (召回率)
- F1-Score
- Weighted/Unweighted 各项指标

## 配置文件修改

如果您想修改默认配置，可以编辑 `configs/config.yaml`:

```yaml
# 基础配置
data_dir: "./data/"
model: MultiModalDepDet
dataset: dvlog-dataset
train: false
epochs: 120
batch_size: 16
learning_rate: 8e-5
optimizer: "Adam"
lr_scheduler: cos

# 设备配置
device:
  - "cuda"
# 多GPU: device: ["cuda:0", "cuda:1"]

# 融合配置
fusion: 'lt'
num_folds: 10
num_heads: 8

# D-Vlog 特征维度
dvlog:
  audio_input_size: 25
  video_input_size: 136
  mm_input_size: 256
  mm_output_sizes: [128, 129, 256, 273, 768]

# LMVD 特征维度
lmvd:
  audio_input_size: 128
  video_input_size: 136
  mm_input_size: 256
  mm_output_sizes: [128, 129, 256, 273, 768]
```

## 性能监控

### 训练过程监控

训练时会显示：
```
Fold 1/10
Epoch 1/225: Loss: 0.4523, Acc: 0.7234
Val: Loss: 0.3821, Acc: 0.7654, Precision: 0.7812, Recall: 0.8023, F1: 0.7916
```

### 早停机制

- **默认耐心值**: 15 epochs
- **监控指标**: 验证准确率
- **触发条件**: 连续15个epoch没有提升时停止

## 预期训练时间

根据论文配置：

| 数据集 | 融合策略 | Epochs | 预计时间（单GPU） |
|--------|----------|--------|-------------------|
| D-Vlog | IT | 225 | ~12-15小时/折 |
| LMVD | LT | 225 | ~15-18小时/折 |

**10折交叉验证总时间**: 约5-7天（单GPU）

## 常见问题

### 1. 显存不足 (CUDA Out of Memory)

**解决方案**:
```bash
# 减小批次大小
python mainkfold.py --batch_size 8 ...

# 或使用梯度累积（需修改代码）
```

### 2. 数据集找不到

**检查**:
```bash
# 确认数据目录结构
ls -la data/dvlog-dataset/
# 应该看到 0/, 1/, 2/, ... 等目录

# 每个目录应包含
ls data/dvlog-dataset/0/
# 0_acoustic.npy  0_visual.npy
```

### 3. 模块导入错误

**解决**:
```bash
# 确保在项目根目录运行
cd f:\vscode_projects\MFFFormer_study
python mainkfold.py ...

# 检查 __init__.py 文件是否存在
ls models/__init__.py
ls dataset/__init__.py
```

### 4. 如何使用多GPU训练

修改配置文件或命令行：
```bash
python mainkfold.py \
    --device cuda:0 cuda:1 \
    ...
```

或在代码中（已实现 DataParallel）：
```python
# 自动使用所有可用GPU
net = torch.nn.DataParallel(net)
```

### 5. 如何查看训练日志

训练日志直接输出到终端。如需保存：
```bash
python mainkfold.py ... 2>&1 | tee training.log
```

### 6. 最佳超参数是什么？

根据论文的消融实验：

**D-Vlog 数据集**:
- 融合策略: `it` (Intermediate Transformer)
- 学习率: `1e-5`
- 批次大小: `16`
- Epochs: `225`

**LMVD 数据集**:
- 融合策略: `lt` (Late Transformer)
- 学习率: `1e-5`
- 批次大小: `16`
- Epochs: `225`

## 复现论文结果

要完整复现论文中的结果，需要运行以下三种融合策略：

```bash
# 1. Late Transformer Fusion
python mainkfold.py --train True --num_folds 10 --epochs 225 \
    --batch_size 16 --learning_rate 1e-5 --model MultiModalDepDet \
    --fusion lt --dataset dvlog-dataset

python mainkfold.py --train True --num_folds 10 --epochs 225 \
    --batch_size 16 --learning_rate 1e-5 --model MultiModalDepDet \
    --fusion lt --dataset lmvd-dataset

# 2. Intermediate Transformer Fusion
python mainkfold.py --train True --num_folds 10 --epochs 225 \
    --batch_size 16 --learning_rate 1e-5 --model MultiModalDepDet \
    --fusion it --dataset dvlog-dataset

python mainkfold.py --train True --num_folds 10 --epochs 225 \
    --batch_size 16 --learning_rate 1e-5 --model MultiModalDepDet \
    --fusion it --dataset lmvd-dataset

# 3. Intermediate Attention Fusion
python mainkfold.py --train True --num_folds 10 --epochs 225 \
    --batch_size 16 --learning_rate 1e-5 --model MultiModalDepDet \
    --fusion ia --dataset dvlog-dataset

python mainkfold.py --train True --num_folds 10 --epochs 225 \
    --batch_size 16 --learning_rate 1e-5 --model MultiModalDepDet \
    --fusion ia --dataset lmvd-dataset
```

### 预期结果

**D-Vlog 数据集** (IT融合):
- 准确率: ~81.08%
- 精确率: ~89.24%
- 召回率: ~93.80%
- F1分数: ~90.92%

**LMVD 数据集** (LT融合):
- 准确率: ~80.71%
- 精确率: ~90.13%
- 召回率: ~91.12%
- F1分数: ~90.48%

## 进阶技巧

### 1. 调整早停策略

在 `mainkfold.py` 中修改：
```python
early_stopping = EarlyStopping(
    patience=15,  # 修改耐心值
    delta=0.0,    # 最小改进阈值
    mode='max'    # 'max' for accuracy, 'min' for loss
)
```

### 2. 自定义学习率调度

```python
# 余弦退火
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=args.epochs // 5, eta_min=args.learning_rate / 20
)

# 阶梯式衰减
lr_scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer, step_size=3, gamma=0.00001
)

# 基于plateau的自适应
lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, 'min', patience=10
)
```

### 3. 混合精度训练（需修改代码）

可以添加 AMP (Automatic Mixed Precision) 以加速训练：
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

# 在训练循环中
with autocast():
    outputs = model(inputs)
    loss = criterion(outputs, labels)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

## 总结

本指南涵盖了 MMFformer 项目的完整训练流程。关键步骤：

1. ✅ 准备Python环境和依赖
2. ✅ 下载并组织数据集
3. ✅ 选择合适的融合策略和超参数
4. ✅ 运行训练脚本
5. ✅ 监控训练进度和结果
6. ✅ 分析输出结果

祝您训练顺利！如有问题，请参考论文原文或提交Issue到GitHub仓库。
