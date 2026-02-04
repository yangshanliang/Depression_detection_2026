@echo off
REM 快速测试脚本 - 运行1折，5个epoch快速验证
echo ========================================
echo MMFformer 快速测试
echo ========================================

call conda activate mmfformer

echo.
echo 配置信息:
echo - 测试模式: 1折, 5 epochs
echo - 数据集: D-Vlog
echo - Batch Size: 8
echo.
echo 预计时间: 约 10-20 分钟
echo.

python mainkfold.py ^
    --train True ^
    --num_folds 1 ^
    --epochs 5 ^
    --batch_size 8 ^
    --learning_rate 1e-5 ^
    --model MultiModalDepDet ^
    --fusion it ^
    --dataset dvlog-dataset

echo.
echo 测试完成！如果没有错误，说明环境配置正确。
pause
