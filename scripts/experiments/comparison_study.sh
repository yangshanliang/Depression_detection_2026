#!/bin/bash
# 对比实验脚本 - 与基线模型进行对比
# 使用方法: bash comparison_study.sh --dataset [dvlog-dataset|lmvd-dataset]

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# 默认参数
DATASET="dvlog-dataset"
NUM_FOLDS=10
EPOCHS=225
BATCH_SIZE=16

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --dataset)
            DATASET="$2"
            shift 2
            ;;
        --folds)
            NUM_FOLDS="$2"
            shift 2
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}MMFformer 对比实验${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "数据集: $DATASET"
echo "折数: $NUM_FOLDS"
echo ""

# 创建实验结果目录
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
EXP_BASE_DIR="../../experiments/comparison/${DATASET}_${TIMESTAMP}"
mkdir -p "$EXP_BASE_DIR"

# 保存实验配置
cat > "$EXP_BASE_DIR/config.txt" <<EOF
实验类型: Comparison Study
数据集: $DATASET
时间: $(date)
K折数: $NUM_FOLDS
Epochs: $EPOCHS
Batch Size: $BATCH_SIZE
Git Commit: $(git rev-parse HEAD 2>/dev/null || echo "N/A")

对比模型:
1. MMFformer (IT融合) - 本研究提出
2. MMFformer (LT融合) - 本研究提出
3. DepMamba - 基线模型
EOF

# 激活conda环境
source $(conda info --base)/etc/profile.d/conda.sh
conda activate mmfformer

# ===========================================
# 1. MMFformer (IT融合)
# ===========================================
echo -e "${BLUE}[1/3] 运行 MMFformer (IT融合)...${NC}"
echo ""

python ../../main.py \
    --train True \
    --num_folds $NUM_FOLDS \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --learning_rate 1e-5 \
    --model MultiModalDepDet \
    --fusion it \
    --dataset $DATASET \
    --save_dir "$EXP_BASE_DIR/MMFformer_IT" \
    2>&1 | tee "$EXP_BASE_DIR/MMFformer_IT.log"

echo -e "${GREEN}✓ MMFformer (IT) 完成${NC}"
echo ""

# ===========================================
# 2. MMFformer (LT融合)
# ===========================================
echo -e "${BLUE}[2/3] 运行 MMFformer (LT融合)...${NC}"
echo ""

python ../../main.py \
    --train True \
    --num_folds $NUM_FOLDS \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --learning_rate 1e-5 \
    --model MultiModalDepDet \
    --fusion lt \
    --dataset $DATASET \
    --save_dir "$EXP_BASE_DIR/MMFformer_LT" \
    2>&1 | tee "$EXP_BASE_DIR/MMFformer_LT.log"

echo -e "${GREEN}✓ MMFformer (LT) 完成${NC}"
echo ""

# ===========================================
# 3. 基线模型 (DepMamba)
# ===========================================
echo -e "${BLUE}[3/3] 运行 DepMamba 基线模型...${NC}"
echo ""

# 注意: 需要先实现DepMamba模型
if [ -f "../../src/models/baselines/DepMamba.py" ]; then
    python ../../main.py \
        --train True \
        --num_folds $NUM_FOLDS \
        --epochs $EPOCHS \
        --batch_size $BATCH_SIZE \
        --learning_rate 1e-4 \
        --model DepMamba \
        --fusion no_fusion \
        --dataset $DATASET \
        --save_dir "$EXP_BASE_DIR/DepMamba" \
        2>&1 | tee "$EXP_BASE_DIR/DepMamba.log"

    echo -e "${GREEN}✓ DepMamba 完成${NC}"
else
    echo -e "${YELLOW}⚠ DepMamba模型未实现，跳过${NC}"
fi

echo ""

# ===========================================
# 生成对比报告
# ===========================================
echo -e "${YELLOW}生成对比实验报告...${NC}"

# 创建简单的对比报告
cat > "$EXP_BASE_DIR/comparison_report.md" <<EOF
# 对比实验报告

## 实验配置

- **数据集**: $DATASET
- **时间**: $(date)
- **K折数**: $NUM_FOLDS
- **Epochs**: $EPOCHS

## 模型对比

### 1. MMFformer (IT融合)

- **配置**: Intermediate Transformer Fusion
- **学习率**: 1e-5
- **结果**: 见 \`MMFformer_IT/summary.json\`

### 2. MMFformer (LT融合)

- **配置**: Late Transformer Fusion
- **学习率**: 1e-5
- **结果**: 见 \`MMFformer_LT/summary.json\`

### 3. DepMamba (基线)

- **配置**: State Space Model
- **学习率**: 1e-4
- **结果**: 见 \`DepMamba/summary.json\`

## 性能对比表

| 模型 | Accuracy | Precision | Recall | F1-Score |
|------|----------|-----------|--------|----------|
| MMFformer (IT) | - | - | - | - |
| MMFformer (LT) | - | - | - | - |
| DepMamba | - | - | - | - |

**注**: 请运行结果分析脚本填充具体数值

## 分析命令

\`\`\`bash
# 自动填充结果
python ../../src/utils/compare_experiments.py \\
    --exps MMFformer_IT MMFformer_LT DepMamba \\
    --output comparison_table.md
\`\`\`

## 结论

（待填写）

EOF

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}对比实验完成！${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "结果保存在: $EXP_BASE_DIR"
echo "报告文件: $EXP_BASE_DIR/comparison_report.md"
echo ""
echo "下一步:"
echo "1. 查看各模型的详细结果"
echo "2. 运行结果分析脚本生成对比表"
echo "3. 完善实验报告"
echo ""
