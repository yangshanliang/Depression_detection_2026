#!/bin/bash
# MMFformer 环境配置脚本 (Linux/Mac)
# 使用方法: bash setup_env.sh

echo "========================================"
echo "MMFformer 环境配置开始"
echo "========================================"

# 配置镜像源加速下载
echo ""
echo "[0/7] 配置镜像源..."
echo "配置 conda 清华镜像源..."
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/pytorch
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
conda config --set show_channel_urls yes
echo "镜像源配置完成！"

# 检查环境是否已存在
echo ""
echo "[1/7] 检查 conda 环境是否已存在..."
if conda env list | grep -q "^mmfformer "; then
    echo "⚠️  检测到环境 'mmfformer' 已存在"
    read -p "是否删除并重新创建? (y/n): " choice
    if [ "$choice" = "y" ] || [ "$choice" = "Y" ]; then
        echo "正在删除旧环境..."
        conda env remove -n mmfformer -y
        echo "旧环境已删除"
        CREATE_ENV=true
    else
        echo "跳过环境创建，使用现有环境"
        CREATE_ENV=false
    fi
else
    echo "环境不存在，将创建新环境"
    CREATE_ENV=true
fi

# 创建conda环境
if [ "$CREATE_ENV" = true ]; then
    echo ""
    echo "[2/7] 创建 conda 环境 (mmfformer)..."
    echo "注意: 以下过程会显示详细的下载和安装信息"
    conda create -n mmfformer python=3.9 -y
else
    echo ""
    echo "[2/7] 跳过环境创建 (使用现有环境)"
fi

# 激活环境
echo ""
echo "[3/7] 激活环境..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate mmfformer

# 配置 pip 镜像源
echo ""
echo "[4/7] 配置 pip 清华镜像源..."
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip config set install.trusted-host pypi.tuna.tsinghua.edu.cn
echo "pip 镜像源配置完成！"

# 安装PyTorch (CUDA 11.8版本)
echo ""
echo "[5/7] 安装 PyTorch (CUDA 11.8) - 使用清华镜像..."
echo "注意: 以下过程会显示详细的下载和安装信息"
echo "========================================"
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y -v

# 安装其他依赖
echo ""
echo "[6/7] 安装其他依赖包 - 使用清华 pip 镜像..."
echo "注意: 以下过程会显示详细的下载和安装信息"
echo "========================================"
pip install -v numpy scipy scikit-learn pyyaml tqdm speechbrain transformers wandb matplotlib pandas -i https://pypi.tuna.tsinghua.edu.cn/simple

# 验证安装
echo ""
echo "[7/7] 验证安装..."
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}'); print(f'CUDA版本: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

echo ""
echo "========================================"
echo "环境配置完成！"
echo "========================================"
echo ""
echo "下一步："
echo "1. 激活环境: conda activate mmfformer"
echo "2. 确保数据集已放置在 data/dvlog-dataset/ 或 data/lmvd-dataset/"
echo "3. 运行训练: python mainkfold.py --train True --num_folds 10 --epochs 225 --batch_size 16 --learning_rate 1e-5 --model MultiModalDepDet --fusion it --dataset dvlog-dataset"
echo ""
