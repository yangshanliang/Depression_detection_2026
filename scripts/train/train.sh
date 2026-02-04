#!/bin/bash
# MMFformer 训练启动脚本 (Bash)
# 使用方法: bash scripts/train/train.sh 或 ./scripts/train/train.sh

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
GRAY='\033[0;90m'
NC='\033[0m' # No Color

echo "========================================"
echo "MMFformer 模型训练"
echo "========================================"

# 激活conda环境
echo -e "\n正在激活 conda 环境..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate mmfformer

# 检查环境是否激活成功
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
echo "开始训练"
echo "========================================"
echo -e "\n配置信息:"
echo "- 数据集: D-Vlog"
echo "- 融合策略: IT (Intermediate Transformer)"
echo "- K折数: 10"
echo "- Epochs: 225"
echo "- Batch Size: 16"
echo "- 学习率: 1e-5"
echo -e "\n${YELLOW}预计训练时间: 约 5-7 天 (10折交叉验证)${NC}"
echo ""

read -p "确认开始训练? (y/n): " confirm
if [ "$confirm" != "y" ] && [ "$confirm" != "Y" ]; then
    echo "训练已取消"
    read -p "按 Enter 键退出"
    exit 0
fi

echo -e "\n${CYAN}[启动训练...]${NC}"
echo ""

# 切换到项目根目录（脚本在 scripts/train/ 下，需要向上两级）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"
echo -e "${GRAY}工作目录: $PROJECT_ROOT${NC}"
echo ""

# 开始训练
python mainkfold.py \
    --train True \
    --num_folds 10 \
    --epochs 100 \
    --batch_size 16 \
    --learning_rate 1e-5 \
    --model MultiModalDepDet \
    --fusion it \
    --dataset dvlog-dataset

if [ $? -eq 0 ]; then
    echo -e "\n========================================"
    echo -e "${GREEN}训练完成！${NC}"
    echo -e "========================================"
    echo -e "\n结果保存在:"
    echo "- 模型: weights/dvlog-dataset_MultiModalDepDet_it_*/checkpoints/"
    echo "- 结果: results/dvlog-dataset_MultiModalDepDet_it_*.txt"
    echo ""
else
    echo -e "\n========================================"
    echo -e "${RED}训练出错！${NC}"
    echo -e "========================================"
    echo "请检查错误信息并修复问题"
    echo ""
fi

read -p "按 Enter 键退出"
