#!/bin/bash
# 跨数据集验证脚本 - 测试模型泛化能力
# 使用方法: bash cross_dataset.sh

set -e

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}跨数据集验证实验${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
EXP_BASE_DIR="../../experiments/cross_dataset/${TIMESTAMP}"
mkdir -p "$EXP_BASE_DIR"

# 激活环境
source $(conda info --base)/etc/profile.d/conda.sh
conda activate mmfformer

# ===========================================
# 场景1: 在D-Vlog训练，在LMVD测试
# ===========================================
echo -e "${BLUE}[1/2] 场景1: D-Vlog训练 → LMVD测试${NC}"
echo ""

python ../../main.py \
    --train True \
    --num_folds 10 \
    --epochs 225 \
    --batch_size 8 \
    --learning_rate 1e-5 \
    --model MultiModalDepDet \
    --fusion lt \
    --dataset lmvd-dataset \
    --cross_infer True \
    --save_dir "$EXP_BASE_DIR/dvlog_to_lmvd" \
    2>&1 | tee "$EXP_BASE_DIR/dvlog_to_lmvd.log"

echo -e "${GREEN}✓ 场景1完成${NC}"
echo ""

# ===========================================
# 场景2: 在LMVD训练，在D-Vlog测试
# ===========================================
echo -e "${BLUE}[2/2] 场景2: LMVD训练 → D-Vlog测试${NC}"
echo ""

python ../../main.py \
    --train True \
    --num_folds 10 \
    --epochs 225 \
    --batch_size 8 \
    --learning_rate 1e-5 \
    --model MultiModalDepDet \
    --fusion lt \
    --dataset dvlog-dataset \
    --cross_infer True \
    --save_dir "$EXP_BASE_DIR/lmvd_to_dvlog" \
    2>&1 | tee "$EXP_BASE_DIR/lmvd_to_dvlog.log"

echo -e "${GREEN}✓ 场景2完成${NC}"
echo ""

# 生成报告
cat > "$EXP_BASE_DIR/cross_dataset_report.md" <<EOF
# 跨数据集验证报告

## 实验目的

测试MMFformer模型在不同数据集间的泛化能力。

## 实验场景

### 场景1: D-Vlog训练 → LMVD测试

- **训练集**: D-Vlog (961 samples)
- **测试集**: LMVD (1,823 samples)
- **结果**: 见 \`dvlog_to_lmvd/summary.json\`

### 场景2: LMVD训练 → D-Vlog测试

- **训练集**: LMVD (1,823 samples)
- **测试集**: D-Vlog (961 samples)
- **结果**: 见 \`lmvd_to_dvlog/summary.json\`

## 结果对比

| 训练→测试 | Accuracy | Precision | Recall | F1-Score |
|----------|----------|-----------|--------|----------|
| D-Vlog → LMVD | - | - | - | - |
| LMVD → D-Vlog | - | - | - | - |

## 分析

（待填写）

EOF

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}跨数据集验证完成！${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "结果保存在: $EXP_BASE_DIR"
echo ""
