#!/bin/bash
# 增强模型训练启动脚本 (Bash)
# 使用方法: bash scripts/train/train_enhanced.sh 或 ./scripts/train/train_enhanced.sh

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
MAGENTA='\033[0;35m'
GRAY='\033[0;90m'
NC='\033[0m' # No Color

echo "========================================"
echo "MMFformer 增强模型训练"
echo "========================================"

# 激活conda环境
echo -e "\n正在激活 conda 环境..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate mmfformer

if [ $? -ne 0 ]; then
    echo -e "${RED}[错误] conda环境激活失败!${NC}"
    echo "请先运行 bash scripts/setup/setup_env.sh 创建环境"
    read -p "按 Enter 键退出"
    exit 1
fi

echo -e "\n${GREEN}当前环境: mmfformer${NC}"
echo "Python版本:"
python --version

echo -e "\n验证PyTorch安装..."
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}')"

echo -e "\n========================================"
echo "训练配置"
echo "========================================"
echo -e "\n模型: MultiModalDepDetEnhanced"
echo "数据集: D-Vlog"
echo "融合策略: IT (Intermediate Transformer)"
echo -e "\n核心改进:"
echo -e "  ${CYAN}[✓] 跨模态对比学习 (lambda=0.1)${NC}"
echo -e "  ${CYAN}[✓] 注意力池化${NC}"
echo -e "  ${CYAN}[✓] 多尺度时序特征金字塔${NC}"
echo -e "\n训练参数:"
echo "  - K折交叉验证: 10"
echo "  - Epochs: 225"
echo "  - Batch Size: 16"
echo "  - Learning Rate: 1e-5"
echo "  - 对比损失权重: 0.1"
echo -e "\n${GREEN}预期提升: +5-8% F1${NC}"
echo -e "${YELLOW}预计训练时间: 约 6-8 天 (比基线增加15%)${NC}"
echo ""

# 询问用户选择
echo -e "${CYAN}选择训练模式:${NC}"
echo -e "  ${YELLOW}[1] 快速测试 (2折, 50 epochs, ~4小时)${NC}"
echo -e "  ${GREEN}[2] 完整训练 (10折, 225 epochs, ~6-8天)${NC}"
echo -e "  ${MAGENTA}[3] 消融实验 - 仅对比学习${NC}"
echo -e "  ${MAGENTA}[4] 消融实验 - 仅注意力池化${NC}"
echo -e "  ${MAGENTA}[5] 消融实验 - 仅多尺度特征${NC}"
echo -e "  ${RED}[0] 取消${NC}"
echo ""

read -p "请选择 (0-5): " choice

# 切换到项目根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"
echo -e "\n${GRAY}工作目录: $PROJECT_ROOT${NC}"

# 根据选择执行
case $choice in
    1)
        echo -e "\n${CYAN}[启动快速测试...]${NC}"
        echo "配置: 2折, 50 epochs, batch_size=8"
        echo ""

        python mainkfold_enhanced.py \
            --train True \
            --model MultiModalDepDetEnhanced \
            --num_folds 2 \
            --epochs 50 \
            --batch_size 8 \
            --learning_rate 1e-5 \
            --fusion it \
            --dataset dvlog-dataset \
            --use_contrastive True \
            --use_attention_pooling True \
            --use_multi_scale True \
            --contrastive_weight 0.1
        ;;

    2)
        echo -e "\n${CYAN}[启动完整训练...]${NC}"
        echo -e "${YELLOW}警告: 这将需要 6-8 天时间，请确保:${NC}"
        echo "  1. GPU可用且稳定供电"
        echo "  2. 数据集完整放置在 data/dvlog-dataset/"
        echo "  3. 预训练模型已下载到 pretrained_models/"
        echo ""

        read -p "确认开始完整训练? (y/n): " confirm
        if [ "$confirm" != "y" ] && [ "$confirm" != "Y" ]; then
            echo "训练已取消"
            exit 0
        fi

        echo ""
        python mainkfold_enhanced.py \
            --train True \
            --model MultiModalDepDetEnhanced \
            --num_folds 10 \
            --epochs 100 \
            --batch_size 16 \
            --learning_rate 1e-5 \
            --fusion it \
            --dataset dvlog-dataset \
            --use_contrastive True \
            --use_attention_pooling True \
            --use_multi_scale True \
            --contrastive_weight 0.1
        ;;

    3)
        echo -e "\n${MAGENTA}[消融实验: 仅对比学习]${NC}"
        echo ""

        python mainkfold_enhanced.py \
            --train True \
            --model MultiModalDepDetEnhanced \
            --num_folds 10 \
            --epochs 100 \
            --batch_size 16 \
            --learning_rate 1e-5 \
            --fusion it \
            --dataset dvlog-dataset \
            --use_contrastive True \
            --use_attention_pooling False \
            --use_multi_scale False \
            --contrastive_weight 0.1
        ;;

    4)
        echo -e "\n${MAGENTA}[消融实验: 仅注意力池化]${NC}"
        echo ""

        python mainkfold_enhanced.py \
            --train True \
            --model MultiModalDepDetEnhanced \
            --num_folds 10 \
            --epochs 100 \
            --batch_size 16 \
            --learning_rate 1e-5 \
            --fusion it \
            --dataset dvlog-dataset \
            --use_contrastive False \
            --use_attention_pooling True \
            --use_multi_scale False
        ;;

    5)
        echo -e "\n${MAGENTA}[消融实验: 仅多尺度特征]${NC}"
        echo ""

        python mainkfold_enhanced.py \
            --train True \
            --model MultiModalDepDetEnhanced \
            --num_folds 10 \
            --epochs 100 \
            --batch_size 16 \
            --learning_rate 1e-5 \
            --fusion it \
            --dataset dvlog-dataset \
            --use_contrastive False \
            --use_attention_pooling False \
            --use_multi_scale True
        ;;

    0)
        echo -e "${RED}训练已取消${NC}"
        exit 0
        ;;

    *)
        echo -e "${RED}无效选择!${NC}"
        exit 1
        ;;
esac

# 检查训练结果
if [ $? -eq 0 ]; then
    echo -e "\n========================================"
    echo -e "${GREEN}训练完成!${NC}"
    echo -e "========================================"
    echo -e "\n结果保存在:"
    echo "- 模型: weights/dvlog-dataset_MultiModalDepDetEnhanced_it_*/checkpoints/"
    echo "- 日志: results/dvlog-dataset_MultiModalDepDetEnhanced_it_*.txt"
    echo ""

    echo -e "${CYAN}下一步:${NC}"
    echo "1. 查看训练日志分析性能提升"
    echo "2. 可视化注意力权重: python scripts/visualization/plot_attention.py"
    echo "3. 对比基线模型: python scripts/experiments/compare_results.py"
    echo ""
else
    echo -e "\n========================================"
    echo -e "${RED}训练出错!${NC}"
    echo -e "========================================"
    echo "常见问题排查:"
    echo "1. 检查 CUDA 是否可用"
    echo "2. 检查数据集路径是否正确"
    echo "3. 检查预训练模型是否下载"
    echo "4. 查看详细错误日志"
    echo ""
fi

read -p "按 Enter 键退出"
