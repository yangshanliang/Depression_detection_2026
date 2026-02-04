<<<<<<< HEAD
# MMFformer: 多模态融合Transformer用于抑郁症检测

<div align="center">

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/paper-arXiv-red.svg)](https://arxiv.org/abs/2508.06701)

[论文](https://arxiv.org/abs/2508.06701) | [文档](docs/) | [快速开始](docs/QUICK_START.md)

</div>

---

## 📋 项目简介

本项目是论文《MMFformer: Multimodal Fusion Transformer Network for Depression Detection》的官方代码实现。MMFformer 通过融合视频和音频模态信息，实现了高精度的抑郁症检测，在两个大规模数据集上均超过现有SOTA方法。

### 🌟 主要特点

- **多模态融合**: 创新的融合策略（LT, IT, IA）有效整合视频和音频信息
- **SOTA性能**: D-Vlog数据集F1=90.92%，LMVD数据集F1=90.48%
- **规范化科研项目**: 清晰的目录结构，便于复现和扩展
- **完整实验支持**: 消融实验、对比实验、跨数据集验证

### 📊 性能表现

| 数据集 | 融合策略 | Accuracy | Precision | Recall | F1-Score |
|--------|---------|----------|-----------|--------|----------|
| **D-Vlog** | IT | 81.08% | 89.24% | 93.80% | **90.92%** |
| **LMVD** | LT | 80.71% | 90.13% | 91.12% | **90.48%** |

相比现有方法，D-Vlog数据集提升 **13.92%**，LMVD数据集提升 **7.74%**。

---

## 🚀 快速开始

### 1️⃣ 环境配置

#### 自动配置（推荐）

```bash
# Windows用户（在Anaconda Prompt中运行）
cd scripts/setup
setup_env_windows.bat

# Linux/Mac用户
cd scripts/setup
bash setup_env.sh
```

#### 手动配置

```bash
# 创建conda环境
conda create -n mmfformer python=3.9 -y
conda activate mmfformer

# 安装PyTorch (CUDA 11.8)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

# 安装依赖
pip install -r requirements.txt
```

### 2️⃣ 数据准备

将数据集放置在 `data/` 目录：

```
data/
├── dvlog-dataset/
│   ├── 0/
│   │   ├── 0_acoustic.npy
│   │   └── 0_visual.npy
│   └── ...
└── lmvd-dataset/
    └── ...
```

### 3️⃣ 下载预训练模型

**⚠️ 重要**: 训练前需要下载预训练模型。

```bash
# 检查预训练模型状态
python scripts/setup/check_pretrained.py
```

**需要的模型**:
- ✅ `audioset_10_10_0.4593.pth` - 音频模型（会自动下载）
- ❗ `visualmae_pretrained.pth` - 视觉模型（需要手动获取）

**获取视觉预训练模型**:
1. 访问 [GitHub仓库](https://github.com/rezwanh001/Large-Scale-Multimodal-Depression-Detection)
2. 查找 releases 或联系作者获取下载链接
3. 放置到 `pretrained_models/` 目录

详细说明: [预训练模型指南](docs/PRETRAINED_MODELS.md)

### 4️⃣ 开始训练

```bash
# 快速测试（验证环境）
cd scripts/test
bash test_run.bat

# 完整训练 - D-Vlog数据集（IT融合）
python main.py \
    --train True \
    --num_folds 10 \
    --epochs 225 \
    --batch_size 16 \
    --learning_rate 1e-5 \
    --model MultiModalDepDet \
    --fusion it \
    --dataset dvlog-dataset

# 完整训练 - LMVD数据集（LT融合）
python main.py \
    --train True \
    --num_folds 10 \
    --epochs 225 \
    --batch_size 16 \
    --learning_rate 1e-5 \
    --model MultiModalDepDet \
    --fusion lt \
    --dataset lmvd-dataset
```

---

## 📁 项目结构

```
MFFFormer_study/
├── 📚 docs/                     # 文档
│   ├── README.md                # 项目说明
│   ├── TRAINING_GUIDE.md        # 训练指南
│   ├── QUICK_START.md           # 快速开始
│   ├── PROJECT_STRUCTURE.md     # 项目结构详解
│   └── EXPERIMENT_LOG.md        # 实验记录模板
├── 🔧 scripts/                  # 脚本
│   ├── setup/                   # 环境配置
│   ├── train/                   # 训练脚本
│   ├── test/                    # 测试脚本
│   └── experiments/             # 实验脚本
│       ├── ablation_study.sh    # 消融实验
│       ├── comparison_study.sh  # 对比实验
│       └── cross_dataset.sh     # 跨数据集验证
├── 💻 src/                      # 源代码
│   ├── models/                  # 模型
│   │   ├── MMFformer/          # 主模型
│   │   └── baselines/          # 基线模型
│   ├── dataset/                 # 数据加载
│   ├── trainer/                 # 训练逻辑
│   └── utils/                   # 工具函数
├── ⚙️ configs/                  # 配置文件
│   ├── config.yaml              # 基础配置
│   └── experiments/             # 实验配置
├── 📊 data/                     # 数据目录
├── 🧪 experiments/              # 实验结果
├── 🏋️ pretrained_models/        # 预训练模型
├── 📄 requirements.txt          # 依赖
└── 🚀 main.py                   # 主入口
```

详细说明请参考 [PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md)

---

## 🧪 运行实验

### 消融实验

```bash
# 融合策略消融
cd scripts/experiments
bash ablation_study.sh --type fusion --dataset dvlog-dataset

# 模态消融
bash ablation_study.sh --type modality --dataset dvlog-dataset

# 架构消融
bash ablation_study.sh --type architecture --dataset dvlog-dataset
```

### 对比实验

```bash
# 与基线模型对比
cd scripts/experiments
bash comparison_study.sh --dataset dvlog-dataset
```

### 跨数据集验证

```bash
# 测试泛化能力
cd scripts/experiments
bash cross_dataset.sh
```

---

## 📖 核心架构

### 视频特征提取
- Vision Transformer (ViT) + 残差连接
- 捕捉面部表情的空间特征

### 音频特征提取
- Transformer编码器
- 保留语音的时序依赖关系

### 融合模块
1. **Late Transformer (LT)**: 晚期融合，LMVD最佳
2. **Intermediate Transformer (IT)**: 中间融合，D-Vlog最佳
3. **Intermediate Attention (IA)**: 注意力融合，泛化最好

---

## 📈 实验管理

### 记录实验

每次实验后，填写实验记录：

```bash
# 使用模板
cp docs/EXPERIMENT_LOG.md experiments/your_experiment/exp_log_$(date +%Y%m%d).md
```

### 查看结果

```bash
# 查看特定实验结果
cat experiments/MMFformer/dvlog/it_fusion/summary.json

# 对比多个实验
python src/utils/compare_experiments.py \
    --exp1 experiments/MMFformer/dvlog/it_fusion \
    --exp2 experiments/MMFformer/dvlog/lt_fusion
```

---

## 🔧 添加新模型

1. **创建模型文件**
   ```bash
   mkdir src/models/YourModel
   touch src/models/YourModel/model.py
   ```

2. **创建配置**
   ```yaml
   # configs/model_configs/your_model.yaml
   model_params:
     input_size: 256
     hidden_size: 512
   ```

3. **注册模型**
   ```python
   # main.py
   if args.model == "YourModel":
       from src.models.YourModel import YourModel
       net = YourModel(**config)
   ```

4. **运行实验**
   ```bash
   python main.py --model YourModel --config configs/model_configs/your_model.yaml
   ```

详细步骤参考 [PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md#-添加新模型的步骤)

---

## 📚 文档

- [📖 训练指南](docs/TRAINING_GUIDE.md) - 完整的训练教程
- [🚀 快速开始](docs/QUICK_START.md) - 环境配置和基础使用
- [📁 项目结构](docs/PROJECT_STRUCTURE.md) - 详细的目录说明
- [📝 实验记录](docs/EXPERIMENT_LOG.md) - 实验记录模板

---

## 📊 数据集

### D-Vlog Dataset
- **规模**: 961个视频，约160小时
- **来源**: YouTube
- **特征**: eGeMAPS音频特征 + Dlib面部关键点

### LMVD Dataset
- **规模**: 1,823个视频，约214小时
- **来源**: Bilibili, TikTok, 新浪微博, YouTube
- **特征**: VGGish音频嵌入 + 面部动作单元

---

## 🎓 引用

如果您使用了本代码，请引用我们的论文：

```bibtex
@inproceedings{haque2025mmfformer,
  title={MMFformer: Multimodal Fusion Transformer Network for Depression Detection},
  author={Haque, Md Rezwanul and Islam, Md. Milon and Raju, S M Taslim Uddin and Altaheri, Hamdi and Nassar, Lobna and Karray, Fakhri},
  booktitle={Proceedings of the 2025 IEEE International Conference on Systems, Man, and Cybernetics (SMC)},
  year={2025},
  organization={IEEE}
}
```

---

## 🤝 贡献

欢迎提交Issue和Pull Request！

1. Fork本项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启Pull Request

---

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

---

## 📧 联系方式

- **作者**: Md Rezwanul Haque
- **邮箱**: rezwan@uwaterloo.ca
- **机构**: University of Waterloo, Mohamed bin Zayed University of Artificial Intelligence
- **GitHub**: [https://github.com/rezwanh001/Large-Scale-Multimodal-Depression-Detection](https://github.com/rezwanh001/Large-Scale-Multimodal-Depression-Detection)

---

## 🙏 致谢

感谢以下项目和资源：

- [PyTorch](https://pytorch.org/)
- [Transformers](https://huggingface.co/transformers/)
- [SpeechBrain](https://speechbrain.github.io/)
- D-Vlog和LMVD数据集的创建者

---

## ⭐ Star History

如果这个项目对您有帮助，请给个Star ⭐️

---

**最后更新**: 2026-02-01
**版本**: v1.0
=======
# Depression_detection_2026
抑郁症检测项目代码
>>>>>>> 585bd3074ec728df4658c3493cdbef6a62cc7991
