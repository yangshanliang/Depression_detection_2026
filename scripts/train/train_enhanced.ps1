# 增强模型训练启动脚本 (PowerShell)
# 使用方法: .\scripts\train\train_enhanced.ps1

Write-Host "========================================"
Write-Host "MMFformer 增强模型训练"
Write-Host "========================================"

# 激活conda环境
Write-Host "`n正在激活 conda 环境..."
conda activate mmfformer

if ($LASTEXITCODE -ne 0) {
    Write-Host "[错误] conda环境激活失败!" -ForegroundColor Red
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
Write-Host "训练配置"
Write-Host "========================================"
Write-Host "`n模型: MultiModalDepDetEnhanced"
Write-Host "数据集: D-Vlog"
Write-Host "融合策略: IT (Intermediate Transformer)"
Write-Host "`n核心改进:"
Write-Host "  [✓] 跨模态对比学习 (lambda=0.1)" -ForegroundColor Cyan
Write-Host "  [✓] 注意力池化" -ForegroundColor Cyan
Write-Host "  [✓] 多尺度时序特征金字塔" -ForegroundColor Cyan
Write-Host "`n训练参数:"
Write-Host "  - K折交叉验证: 10"
Write-Host "  - Epochs: 225"
Write-Host "  - Batch Size: 16"
Write-Host "  - Learning Rate: 1e-5"
Write-Host "  - 对比损失权重: 0.1"
Write-Host "`n预期提升: +5-8% F1" -ForegroundColor Green
Write-Host "预计训练时间: 约 6-8 天 (比基线增加15%)" -ForegroundColor Yellow
Write-Host ""

# 询问用户选择
Write-Host "选择训练模式:" -ForegroundColor Cyan
Write-Host "  [1] 快速测试 (2折, 50 epochs, ~4小时)" -ForegroundColor Yellow
Write-Host "  [2] 完整训练 (10折, 225 epochs, ~6-8天)" -ForegroundColor Green
Write-Host "  [3] 消融实验 - 仅对比学习" -ForegroundColor Magenta
Write-Host "  [4] 消融实验 - 仅注意力池化" -ForegroundColor Magenta
Write-Host "  [5] 消融实验 - 仅多尺度特征" -ForegroundColor Magenta
Write-Host "  [0] 取消" -ForegroundColor Red
Write-Host ""

$choice = Read-Host "请选择 (0-5)"

# 切换到项目根目录
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $ProjectRoot
Write-Host "`n工作目录: $ProjectRoot" -ForegroundColor Gray

# 根据选择执行
switch ($choice) {
    "1" {
        Write-Host "`n[启动快速测试...]" -ForegroundColor Cyan
        Write-Host "配置: 2折, 50 epochs, batch_size=8"
        Write-Host ""

        & python mainkfold_enhanced.py `
            --train True `
            --model MultiModalDepDetEnhanced `
            --num_folds 2 `
            --epochs 50 `
            --batch_size 8 `
            --learning_rate 1e-5 `
            --fusion it `
            --dataset dvlog-dataset `
            --use_contrastive True `
            --use_attention_pooling True `
            --use_multi_scale True `
            --contrastive_weight 0.1
    }

    "2" {
        Write-Host "`n[启动完整训练...]" -ForegroundColor Cyan
        Write-Host "警告: 这将需要 6-8 天时间，请确保:" -ForegroundColor Yellow
        Write-Host "  1. GPU可用且稳定供电"
        Write-Host "  2. 数据集完整放置在 data/dvlog-dataset/"
        Write-Host "  3. 预训练模型已下载到 pretrained_models/"
        Write-Host ""

        $confirm = Read-Host "确认开始完整训练? (y/n)"
        if ($confirm -ne "y" -and $confirm -ne "Y") {
            Write-Host "训练已取消"
            exit 0
        }

        Write-Host ""
        & python mainkfold_enhanced.py `
            --train True `
            --model MultiModalDepDetEnhanced `
            --num_folds 10 `
            --epochs 225 `
            --batch_size 16 `
            --learning_rate 1e-5 `
            --fusion it `
            --dataset dvlog-dataset `
            --use_contrastive True `
            --use_attention_pooling True `
            --use_multi_scale True `
            --contrastive_weight 0.1
    }

    "3" {
        Write-Host "`n[消融实验: 仅对比学习]" -ForegroundColor Magenta
        Write-Host ""

        & python mainkfold_enhanced.py `
            --train True `
            --model MultiModalDepDetEnhanced `
            --num_folds 10 `
            --epochs 225 `
            --batch_size 16 `
            --learning_rate 1e-5 `
            --fusion it `
            --dataset dvlog-dataset `
            --use_contrastive True `
            --use_attention_pooling False `
            --use_multi_scale False `
            --contrastive_weight 0.1
    }

    "4" {
        Write-Host "`n[消融实验: 仅注意力池化]" -ForegroundColor Magenta
        Write-Host ""

        & python mainkfold_enhanced.py `
            --train True `
            --model MultiModalDepDetEnhanced `
            --num_folds 10 `
            --epochs 225 `
            --batch_size 16 `
            --learning_rate 1e-5 `
            --fusion it `
            --dataset dvlog-dataset `
            --use_contrastive False `
            --use_attention_pooling True `
            --use_multi_scale False
    }

    "5" {
        Write-Host "`n[消融实验: 仅多尺度特征]" -ForegroundColor Magenta
        Write-Host ""

        & python mainkfold_enhanced.py `
            --train True `
            --model MultiModalDepDetEnhanced `
            --num_folds 10 `
            --epochs 225 `
            --batch_size 16 `
            --learning_rate 1e-5 `
            --fusion it `
            --dataset dvlog-dataset `
            --use_contrastive False `
            --use_attention_pooling False `
            --use_multi_scale True
    }

    "0" {
        Write-Host "训练已取消" -ForegroundColor Red
        exit 0
    }

    default {
        Write-Host "无效选择!" -ForegroundColor Red
        exit 1
    }
}

# 检查训练结果
if ($LASTEXITCODE -eq 0) {
    Write-Host "`n========================================"
    Write-Host "训练完成!" -ForegroundColor Green
    Write-Host "========================================"
    Write-Host "`n结果保存在:"
    Write-Host "- 模型: weights/dvlog-dataset_MultiModalDepDetEnhanced_it_*/checkpoints/"
    Write-Host "- 日志: results/dvlog-dataset_MultiModalDepDetEnhanced_it_*.txt"
    Write-Host ""

    Write-Host "下一步:" -ForegroundColor Cyan
    Write-Host "1. 查看训练日志分析性能提升"
    Write-Host "2. 可视化注意力权重: python scripts/visualization/plot_attention.py"
    Write-Host "3. 对比基线模型: python scripts/experiments/compare_results.py"
    Write-Host ""
} else {
    Write-Host "`n========================================"
    Write-Host "训练出错!" -ForegroundColor Red
    Write-Host "========================================"
    Write-Host "常见问题排查:"
    Write-Host "1. 检查 CUDA 是否可用"
    Write-Host "2. 检查数据集路径是否正确"
    Write-Host "3. 检查预训练模型是否下载"
    Write-Host "4. 查看详细错误日志"
    Write-Host ""
}

Read-Host -Prompt "按 Enter 键退出"
