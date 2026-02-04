@echo off
REM 修复所有 src 目录下的导入路径问题

echo 正在修复导入路径...

REM PowerShell 脚本来修复导入
powershell -Command "Get-ChildItem -Path src -Recurse -Filter *.py | ForEach-Object { (Get-Content $_.FullName) -replace '^from models\.', 'from src.models.' -replace '^from dataset import', 'from src.dataset import' -replace '^from dataset\.', 'from src.dataset.' -replace '^from trainer\.', 'from src.trainer.' -replace '^from utils\.', 'from src.utils.' -replace '^import models\.', 'import src.models.' -replace '^import dataset\.', 'import src.dataset.' -replace '^import trainer\.', 'import src.trainer.' -replace '^import utils\.', 'import src.utils.' | Set-Content $_.FullName }"

echo 导入路径修复完成！
echo.
echo 验证修复结果...

REM 检查是否还有问题
powershell -Command "Select-String -Path src\**\*.py -Pattern '^from (models|dataset|trainer|utils)\.' | Select-Object -First 5"

if %ERRORLEVEL% EQU 0 (
    echo 警告: 仍有未修复的导入路径
) else (
    echo 所有导入路径已修复
)

pause
