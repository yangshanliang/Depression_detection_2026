# MMFformer 环境配置脚本 (PowerShell)
# 使用方法: 在 PowerShell 或 Anaconda PowerShell Prompt 中运行此脚本

Write-Host "========================================"
Write-Host "MMFformer 环境配置开始"
Write-Host "========================================"

# 配置镜像源加速下载
Write-Host "`n[0/7] 配置镜像源..."
Write-Host "配置 conda 清华镜像源..." -ForegroundColor Cyan
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/pytorch
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
conda config --set show_channel_urls yes
Write-Host "镜像源配置完成！" -ForegroundColor Green

# 检查环境是否已存在
Write-Host "`n[1/7] 检查 conda 环境是否已存在..."
$envExists = conda env list | Select-String -Pattern "^mmfformer\s"

if ($envExists) {
    Write-Host "警告: 检测到环境 'mmfformer' 已存在" -ForegroundColor Yellow
    $choice = Read-Host "是否删除并重新创建? (y/n)"
    if ($choice -eq "y" -or $choice -eq "Y") {
        Write-Host "正在删除旧环境..." -ForegroundColor Yellow
        conda env remove -n mmfformer -y
        Write-Host "旧环境已删除" -ForegroundColor Green
        $createEnv = $true
    } else {
        Write-Host "跳过环境创建，使用现有环境" -ForegroundColor Yellow
        $createEnv = $false
    }
} else {
    Write-Host "环境不存在，将创建新环境" -ForegroundColor Cyan
    $createEnv = $true
}

# 创建conda环境
Write-Host "`n[2/7] 创建 conda 环境 (mmfformer)..."
if ($createEnv) {
    Write-Host "注意: 以下过程会显示详细的下载和安装信息" -ForegroundColor Yellow
    conda create -n mmfformer python=3.9 -y

    if ($LASTEXITCODE -ne 0) {
        Write-Host "[错误] conda 环境创建失败！" -ForegroundColor Red
        Read-Host -Prompt "按 Enter 键退出"
        exit 1
    }
} else {
    Write-Host "跳过环境创建 (使用现有环境)" -ForegroundColor Yellow
}

# 激活环境
Write-Host "`n[3/7] 激活环境..."
conda activate mmfformer

if ($LASTEXITCODE -ne 0) {
    Write-Host "[错误] 环境激活失败！" -ForegroundColor Red
    Read-Host -Prompt "按 Enter 键退出"
    exit 1
}

# 配置 pip 镜像源
Write-Host "`n[4/7] 配置 pip 清华镜像源..." -ForegroundColor Cyan
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip config set install.trusted-host pypi.tuna.tsinghua.edu.cn
Write-Host "pip 镜像源配置完成！" -ForegroundColor Green

# 安装PyTorch (CUDA 11.8版本)
Write-Host "`n[5/7] 安装 PyTorch (CUDA 11.8) - 使用清华镜像..." -ForegroundColor Cyan
Write-Host "注意: 以下过程会显示详细的下载和安装信息" -ForegroundColor Yellow
Write-Host "========================================"
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y -v

if ($LASTEXITCODE -ne 0) {
    Write-Host "[警告] PyTorch 安装可能遇到问题" -ForegroundColor Yellow
}

# 安装其他依赖
Write-Host "`n[6/7] 安装其他依赖包 - 使用清华 pip 镜像..." -ForegroundColor Cyan
Write-Host "注意: 以下过程会显示详细的下载和安装信息" -ForegroundColor Yellow
Write-Host "========================================"
pip install -v numpy scipy scikit-learn pyyaml tqdm speechbrain transformers wandb matplotlib pandas -i https://pypi.tuna.tsinghua.edu.cn/simple

if ($LASTEXITCODE -ne 0) {
    Write-Host "[警告] 部分依赖包安装可能遇到问题" -ForegroundColor Yellow
}

# 验证安装
Write-Host "`n[7/7] 验证安装..." -ForegroundColor Cyan
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}'); print(f'CUDA版本: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

Write-Host "`n========================================"
Write-Host "环境配置完成！" -ForegroundColor Green
Write-Host "========================================"
Write-Host "`n下一步："
Write-Host "1. 确保数据集已放置在 data/dvlog-dataset/ 或 data/lmvd-dataset/"
Write-Host "2. 运行训练脚本: .\scripts\train\train.ps1"
Write-Host "   或直接运行: python mainkfold.py --train True --num_folds 10 --epochs 225 --batch_size 16 --learning_rate 1e-5 --model MultiModalDepDet --fusion it --dataset dvlog-dataset"
Write-Host ""

Read-Host -Prompt "按 Enter 键退出"
