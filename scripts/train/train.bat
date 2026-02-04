@echo off
REM MMFformer 训练启动脚本 (Windows)
REM 使用方法: 在 Anaconda Prompt 中运行此脚本

echo ========================================
echo MMFformer 模型训练
echo ========================================

REM 激活conda环境
call conda activate mmfformer

REM 检查环境是否激活成功
if %ERRORLEVEL% NEQ 0 (
    echo [错误] conda环境激活失败！
    echo 请先运行 setup_env_windows.bat 创建环境
    pause
    exit /b 1
)

echo.
echo 当前环境: mmfformer
echo Python版本:
python --version

echo.
echo 验证PyTorch安装...
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}')"

echo.
echo ========================================
echo 开始训练
echo ========================================
echo.
echo 配置信息:
echo - 数据集: D-Vlog
echo - 融合策略: IT (Intermediate Transformer)
echo - K折数: 10
echo - Epochs: 225
echo - Batch Size: 16
echo - 学习率: 1e-5
echo.
echo 预计训练时间: 约 5-7 天 (10折交叉验证)
echo.

set /p confirm="确认开始训练? (y/n): "
if /i not "%confirm%"=="y" (
    echo 训练已取消
    pause
    exit /b 0
)

echo.
echo [启动训练...]
echo.

REM 开始训练
python mainkfold.py ^
    --train True ^
    --num_folds 10 ^
    --epochs 225 ^
    --batch_size 16 ^
    --learning_rate 1e-5 ^
    --model MultiModalDepDet ^
    --fusion it ^
    --dataset dvlog-dataset

if %ERRORLEVEL% EQU 0 (
    echo.
    echo ========================================
    echo 训练完成！
    echo ========================================
    echo.
    echo 结果保存在:
    echo - 模型: weights/dvlog-dataset_MultiModalDepDet_it_*/checkpoints/
    echo - 结果: results/dvlog-dataset_MultiModalDepDet_it_*.txt
    echo.
) else (
    echo.
    echo ========================================
    echo 训练出错！
    echo ========================================
    echo 请检查错误信息并修复问题
    echo.
)

pause
