#!/bin/bash
# 消融实验脚本 - 系统性测试各个组件的贡献
# 使用方法: bash ablation_study.sh --type [fusion|modality|architecture]

set -e  # 遇到错误立即退出

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 默认参数
DATASET="dvlog-dataset"
NUM_FOLDS=10
EPOCHS=225
BATCH_SIZE=16
LR=1e-5
ABLATION_TYPE="fusion"

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --type)
            ABLATION_TYPE="$2"
            shift 2
            ;;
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
echo -e "${GREEN}MMFformer 消融实验${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "实验类型: $ABLATION_TYPE"
echo "数据集: $DATASET"
echo "折数: $NUM_FOLDS"
echo ""

# 创建实验结果目录
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
EXP_BASE_DIR="../../experiments/ablation/${ABLATION_TYPE}_${TIMESTAMP}"
mkdir -p "$EXP_BASE_DIR"

# 保存实验配置
cat > "$EXP_BASE_DIR/config.txt" <<EOF
实验类型: $ABLATION_TYPE
数据集: $DATASET
时间: $(date)
K折数: $NUM_FOLDS
Epochs: $EPOCHS
Batch Size: $BATCH_SIZE
Learning Rate: $LR
Git Commit: $(git rev-parse HEAD 2>/dev/null || echo "N/A")
EOF

# 激活conda环境
source $(conda info --base)/etc/profile.d/conda.sh
conda activate mmfformer

# ===========================================
# 1. 融合策略消融实验
# ===========================================
if [ "$ABLATION_TYPE" == "fusion" ]; then
    echo -e "${YELLOW}[1/3] 运行融合策略消融实验...${NC}"
    echo ""

    FUSION_STRATEGIES=("lt" "it" "ia")

    for fusion in "${FUSION_STRATEGIES[@]}"; do
        echo -e "${GREEN}测试融合策略: $fusion${NC}"

        python ../../main.py \
            --train True \
            --num_folds $NUM_FOLDS \
            --epochs $EPOCHS \
            --batch_size $BATCH_SIZE \
            --learning_rate $LR \
            --model MultiModalDepDet \
            --fusion $fusion \
            --dataset $DATASET \
            --save_dir "$EXP_BASE_DIR/$fusion" \
            2>&1 | tee "$EXP_BASE_DIR/${fusion}_training.log"

        echo -e "${GREEN}✓ $fusion 融合完成${NC}"
        echo ""
    done

# ===========================================
# 2. 模态消融实验
# ===========================================
elif [ "$ABLATION_TYPE" == "modality" ]; then
    echo -e "${YELLOW}[2/3] 运行模态消融实验...${NC}"
    echo ""

    MODALITIES=("audio" "video" "it")  # it = audio+video

    for modality in "${MODALITIES[@]}"; do
        echo -e "${GREEN}测试模态: $modality${NC}"

        python ../../main.py \
            --train True \
            --num_folds $NUM_FOLDS \
            --epochs $EPOCHS \
            --batch_size $BATCH_SIZE \
            --learning_rate $LR \
            --model MultiModalDepDet \
            --fusion $modality \
            --dataset $DATASET \
            --save_dir "$EXP_BASE_DIR/$modality" \
            2>&1 | tee "$EXP_BASE_DIR/${modality}_training.log"

        echo -e "${GREEN}✓ $modality 模态完成${NC}"
        echo ""
    done

# ===========================================
# 3. 架构消融实验
# ===========================================
elif [ "$ABLATION_TYPE" == "architecture" ]; then
    echo -e "${YELLOW}[3/3] 运行架构消融实验...${NC}"
    echo ""

    echo "架构消融实验需要修改代码，请参考文档手动运行"
    echo "可测试的配置:"
    echo "  - 不同的transformer层数"
    echo "  - 不同的注意力头数"
    echo "  - 不同的隐藏层维度"

    # 示例：测试不同注意力头数
    NUM_HEADS_LIST=(1 4 8 16)

    for num_heads in "${NUM_HEADS_LIST[@]}"; do
        echo -e "${GREEN}测试注意力头数: $num_heads${NC}"

        python ../../main.py \
            --train True \
            --num_folds $NUM_FOLDS \
            --epochs $EPOCHS \
            --batch_size $BATCH_SIZE \
            --learning_rate $LR \
            --model MultiModalDepDet \
            --fusion it \
            --num_heads $num_heads \
            --dataset $DATASET \
            --save_dir "$EXP_BASE_DIR/heads_$num_heads" \
            2>&1 | tee "$EXP_BASE_DIR/heads_${num_heads}_training.log"

        echo -e "${GREEN}✓ 头数 $num_heads 完成${NC}"
        echo ""
    done

else
    echo -e "${RED}错误: 未知的消融类型 '$ABLATION_TYPE'${NC}"
    echo "支持的类型: fusion, modality, architecture"
    exit 1
fi

# ===========================================
# 生成对比报告
# ===========================================
echo -e "${YELLOW}生成消融实验报告...${NC}"

python ../../src/utils/generate_ablation_report.py \
    --exp_dir "$EXP_BASE_DIR" \
    --type $ABLATION_TYPE \
    --output "$EXP_BASE_DIR/ablation_report.md"

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}消融实验完成！${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "结果保存在: $EXP_BASE_DIR"
echo "报告文件: $EXP_BASE_DIR/ablation_report.md"
echo ""
echo "快速查看结果:"
echo "  cat $EXP_BASE_DIR/ablation_report.md"
echo ""
