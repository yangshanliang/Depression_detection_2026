# MMFformer 训练启动脚本 (PowerShell)
# 使用方法: 在 PowerShell 或 Anaconda PowerShell Prompt 中运行此脚本

Write-Host "========================================"
Write-Host "MMFformer 模型训练"
Write-Host "========================================"

# 激活conda环境
Write-Host "`n正在激活 conda 环境..."
conda activate mmfformer

# 检查环境是否激活成功y
if ($LASTEXITCODE -ne 0) {
    Write-Host "[错误] conda环境激活失败！" -ForegroundColor Red
    Write-Host "请先运行 setup_env_windows.bat 创建环境"
    Read-Host -Prompt "按 Enter 键退出"
    exit 1
}

Write-Host "`n当前环境: mmfformer" -ForegroundColor Green
Write-Host "Python版本:"
python --version

Write-Host "`n验证PyTorch安装..."
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}')"

Write-Host "`n========================================"
Write-Host "开始训练"
Write-Host "========================================"
Write-Host "`n配置信息:"
Write-Host "- 数据集: D-Vlog"
Write-Host "- 融合策略: IT (Intermediate Transformer)"
Write-Host "- K折数: 10"
Write-Host "- Epochs: 225"
Write-Host "- Batch Size: 16"
Write-Host "- 学习率: 1e-5"
Write-Host "`n预计训练时间: 约 5-7 天 (10折交叉验证)" -ForegroundColor Yellow
Write-Host ""

$confirm = Read-Host "确认开始训练? (y/n)"
if ($confirm -ne "y" -and $confirm -ne "Y") {
    Write-Host "训练已取消"
    Read-Host -Prompt "按 Enter 键退出"
    exit 0
}

Write-Host "`n[启动训练...]" -ForegroundColor Cyan
Write-Host ""

# 切换到项目根目录（脚本在 scripts/train/ 下，需要向上两级）
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $ProjectRoot
Write-Host "工作目录: $ProjectRoot" -ForegroundColor Gray
Write-Host ""

# 开始训练
& python mainkfold.py --train True --num_folds 10 --epochs 225 --batch_size 16 --learning_rate 1e-5 --model MultiModalDepDet --fusion it --dataset dvlog-dataset

if ($LASTEXITCODE -eq 0) {
    Write-Host "`n========================================"
    Write-Host "训练完成！" -ForegroundColor Green
    Write-Host "========================================"
    Write-Host "`n结果保存在:"
    Write-Host "- 模型: weights/dvlog-dataset_MultiModalDepDet_it_*/checkpoints/"
    Write-Host "- 结果: results/dvlog-dataset_MultiModalDepDet_it_*.txt"
    Write-Host ""
} else {
    Write-Host "`n========================================"
    Write-Host "训练出错！" -ForegroundColor Red
    Write-Host "========================================"
    Write-Host "请检查错误信息并修复问题"
    Write-Host ""
}

Read-Host -Prompt "按 Enter 键退出"
