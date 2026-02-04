# MMFformer 项目结构说明

## 📁 目录结构

```
MFFFormer_study/
│
├── 📚 docs/                          # 📖 文档目录
│   ├── README.md                     # 项目说明
│   ├── TRAINING_GUIDE.md             # 训练指南
│   ├── QUICK_START.md                # 快速开始
│   ├── PROJECT_STRUCTURE.md          # 本文件：项目结构说明
│   ├── EXPERIMENT_LOG.md             # 实验记录模板
│   └── API_REFERENCE.md              # API参考文档
│
├── 🔧 scripts/                       # 🛠️ 脚本目录
│   ├── setup/                        # 环境配置脚本
│   │   ├── setup_env.sh             # Linux/Mac环境配置
│   │   └── setup_env_windows.bat    # Windows环境配置
│   ├── train/                        # 训练脚本
│   │   ├── train.sh                 # Linux/Mac训练脚本
│   │   ├── train.bat                # Windows训练脚本
│   │   └── run_all.sh               # 批量训练所有配置
│   ├── test/                         # 测试脚本
│   │   └── test_run.bat             # 快速测试
│   └── experiments/                  # 实验脚本
│       ├── ablation_study.sh        # 消融实验脚本
│       ├── comparison_study.sh      # 对比实验脚本
│       └── cross_dataset.sh         # 跨数据集验证
│
├── 💻 src/                           # 📦 源代码
│   ├── models/                       # 模型定义
│   │   ├── __init__.py
│   │   ├── MMFformer/               # MMFformer模型（原MultiModalDepDet）
│   │   │   ├── __init__.py
│   │   │   ├── multimodal_depdet.py
│   │   │   ├── video_encoder.py
│   │   │   ├── audio_encoder.py
│   │   │   └── fusion_module.py
│   │   └── baselines/               # 基线模型
│   │       ├── __init__.py
│   │       ├── DepMamba.py
│   │       └── other_baselines.py
│   ├── dataset/                      # 数据集加载
│   │   ├── __init__.py
│   │   ├── dvlog.py
│   │   ├── lmvd.py
│   │   └── transforms.py
│   ├── trainer/                      # 训练器
│   │   ├── __init__.py
│   │   ├── train_val.py
│   │   └── metrics.py
│   └── utils/                        # 工具函数
│       ├── __init__.py
│       ├── utils.py
│       ├── losses.py
│       └── visualization.py
│
├── ⚙️ configs/                       # 🔧 配置文件
│   ├── config.yaml                   # 基础配置
│   ├── model_configs/                # 模型配置
│   │   ├── mmfformer.yaml
│   │   └── baselines.yaml
│   └── experiments/                  # 实验配置
│       ├── ablation/                 # 消融实验配置
│       │   ├── fusion_ablation.yaml
│       │   ├── modality_ablation.yaml
│       │   └── architecture_ablation.yaml
│       └── comparison/               # 对比实验配置
│           ├── baseline_comparison.yaml
│           └── cross_dataset.yaml
│
├── 📊 data/                          # 💾 数据目录
│   ├── dvlog-dataset/                # D-Vlog数据集
│   ├── lmvd-dataset/                 # LMVD数据集
│   └── preprocessed/                 # 预处理后的数据
│
├── 🧪 experiments/                   # 📈 实验结果
│   ├── MMFformer/                    # 主模型实验
│   │   ├── dvlog/                    # D-Vlog数据集结果
│   │   │   ├── lt_fusion/           # Late Transformer融合
│   │   │   ├── it_fusion/           # Intermediate Transformer融合
│   │   │   └── ia_fusion/           # Intermediate Attention融合
│   │   └── lmvd/                     # LMVD数据集结果
│   │       ├── lt_fusion/
│   │       ├── it_fusion/
│   │       └── ia_fusion/
│   ├── ablation/                     # 消融实验结果
│   │   ├── fusion_strategies/       # 融合策略消融
│   │   ├── modality_ablation/       # 模态消融
│   │   └── architecture_ablation/   # 架构消融
│   └── comparison/                   # 对比实验结果
│       ├── baselines/               # 基线模型结果
│       └── cross_dataset/           # 跨数据集结果
│
├── 🏋️ pretrained_models/            # 📥 预训练模型
│   ├── vit_pretrained/
│   └── audio_pretrained/
│
├── 📄 requirements.txt               # Python依赖
├── 🚀 main.py                        # 主入口脚本
└── 📝 .gitignore                     # Git忽略文件

```

## 📖 各目录详细说明

### 1. 📚 `docs/` - 文档目录

存放所有项目文档，包括：
- **README.md**: 项目整体介绍
- **TRAINING_GUIDE.md**: 详细训练指南
- **QUICK_START.md**: 快速开始教程
- **PROJECT_STRUCTURE.md**: 项目结构说明（本文件）
- **EXPERIMENT_LOG.md**: 实验记录模板
- **API_REFERENCE.md**: 代码API文档

### 2. 🔧 `scripts/` - 脚本目录

所有可执行脚本集中管理：

#### `scripts/setup/` - 环境配置
- 一键配置conda环境
- 支持Windows和Linux/Mac

#### `scripts/train/` - 训练脚本
- 单次训练脚本
- 批量训练所有配置
- 支持断点续训

#### `scripts/test/` - 测试脚本
- 快速验证环境
- 模型推理测试

#### `scripts/experiments/` - 实验脚本
- **消融实验**: 测试不同组件的影响
- **对比实验**: 与基线模型对比
- **跨数据集**: 泛化能力测试

### 3. 💻 `src/` - 源代码目录

#### `src/models/` - 模型定义
- **MMFformer/**: 主要模型（原MultiModalDepDet）
  - `video_encoder.py`: 视频特征提取器
  - `audio_encoder.py`: 音频特征提取器
  - `fusion_module.py`: 融合模块
- **baselines/**: 基线模型集合
  - DepMamba
  - 其他对比模型

#### `src/dataset/` - 数据集加载
- `dvlog.py`: D-Vlog数据集加载器
- `lmvd.py`: LMVD数据集加载器
- `transforms.py`: 数据增强

#### `src/trainer/` - 训练逻辑
- `train_val.py`: 训练和验证函数
- `metrics.py`: 评估指标

#### `src/utils/` - 工具函数
- `utils.py`: 通用工具
- `losses.py`: 损失函数
- `visualization.py`: 可视化工具

### 4. ⚙️ `configs/` - 配置文件

#### `configs/model_configs/` - 模型配置
- 不同模型的超参数配置

#### `configs/experiments/` - 实验配置
- **ablation/**: 消融实验配置
  - 融合策略消融
  - 模态消融（仅音频/仅视频）
  - 架构消融
- **comparison/**: 对比实验配置
  - 基线模型配置
  - 跨数据集配置

### 5. 📊 `data/` - 数据目录

- `dvlog-dataset/`: D-Vlog原始数据
- `lmvd-dataset/`: LMVD原始数据
- `preprocessed/`: 预处理缓存

### 6. 🧪 `experiments/` - 实验结果

所有实验结果统一管理：

```
experiments/
├── MMFformer/
│   └── dvlog/
│       └── it_fusion/
│           ├── fold_0/
│           │   ├── checkpoints/
│           │   │   └── best_model.pt
│           │   ├── logs/
│           │   │   └── training.log
│           │   └── results.json
│           ├── fold_1/
│           └── summary.json          # 汇总所有fold结果
```

**结果文件格式**:
- `checkpoints/`: 模型权重
- `logs/`: 训练日志
- `results.json`: 详细指标
- `summary.json`: 汇总统计

## 🔄 典型工作流程

### 1. 环境配置
```bash
cd scripts/setup
bash setup_env.sh  # 或 setup_env_windows.bat
```

### 2. 运行单个实验
```bash
cd scripts/train
bash train.sh
```

### 3. 运行消融实验
```bash
cd scripts/experiments
bash ablation_study.sh
```

### 4. 查看结果
```bash
cd experiments/MMFformer/dvlog/it_fusion
cat summary.json
```

## 📝 添加新模型的步骤

### Step 1: 创建模型文件
```bash
# 在 src/models/ 下创建新模型
src/models/
└── YourNewModel/
    ├── __init__.py
    ├── model.py
    └── components.py
```

### Step 2: 创建配置文件
```bash
# 在 configs/model_configs/ 创建配置
configs/model_configs/
└── your_model.yaml
```

### Step 3: 在main.py中注册
```python
# main.py
if args.model == "YourNewModel":
    from src.models.YourNewModel import YourNewModel
    net = YourNewModel(**config)
```

### Step 4: 创建实验目录
```bash
mkdir -p experiments/YourNewModel/dvlog
mkdir -p experiments/YourNewModel/lmvd
```

### Step 5: 运行实验
```bash
python main.py --model YourNewModel --config configs/model_configs/your_model.yaml
```

## 🧪 运行消融实验

### 融合策略消融
```bash
# 测试不同融合策略：lt, it, ia
bash scripts/experiments/ablation_study.sh --type fusion
```

### 模态消融
```bash
# 测试单模态：audio, video
bash scripts/experiments/ablation_study.sh --type modality
```

### 架构消融
```bash
# 测试不同架构组件
bash scripts/experiments/ablation_study.sh --type architecture
```

## 📊 实验结果管理

### 自动生成实验报告
```bash
python src/utils/generate_report.py --experiment experiments/MMFformer/dvlog/it_fusion
```

### 对比多个实验
```bash
python src/utils/compare_experiments.py \
    --exp1 experiments/MMFformer/dvlog/it_fusion \
    --exp2 experiments/MMFformer/dvlog/lt_fusion
```

## 🔖 版本控制建议

### `.gitignore` 应包含：
```
# 数据和结果
data/
experiments/*/checkpoints/
pretrained_models/

# 环境
__pycache__/
*.pyc
.conda/

# 临时文件
*.log
.DS_Store
```

### 建议跟踪的文件：
- 所有源代码 (`src/`)
- 配置文件 (`configs/`)
- 脚本文件 (`scripts/`)
- 文档 (`docs/`)
- 实验结果摘要 (`experiments/*/summary.json`)

## 📈 实验记录规范

每次实验应记录：
1. **实验目的**: 要验证什么假设
2. **配置参数**: 完整的超参数
3. **数据集**: 使用的数据集版本
4. **结果**: 详细的评估指标
5. **分析**: 结果分析和结论
6. **代码版本**: Git commit hash

使用 `docs/EXPERIMENT_LOG.md` 模板记录。

## 🚀 快速命令参考

```bash
# 环境配置
bash scripts/setup/setup_env.sh

# 快速测试
bash scripts/test/test_run.bat

# 完整训练（D-Vlog + IT融合）
python main.py --train True --dataset dvlog-dataset --fusion it

# 运行所有融合策略
bash scripts/train/run_all.sh

# 消融实验
bash scripts/experiments/ablation_study.sh

# 对比实验
bash scripts/experiments/comparison_study.sh

# 跨数据集验证
bash scripts/experiments/cross_dataset.sh
```

## 📞 获取帮助

- 查看文档: `docs/`
- 查看示例: `scripts/experiments/`
- 提交Issue: [GitHub仓库](https://github.com/rezwanh001/Large-Scale-Multimodal-Depression-Detection)

## 📄 许可证

请参考项目LICENSE文件。

---

**最后更新**: 2026-02-01
**维护者**: Research Team
