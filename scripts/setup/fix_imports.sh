#!/bin/bash
# 修复所有 src 目录下的导入路径问题
# 将旧的 "from models." 改为 "from src.models."

echo "正在修复导入路径..."

# 查找所有Python文件并修复导入
find src -name "*.py" -type f -exec sed -i \
    -e 's/^from models\./from src.models./g' \
    -e 's/^from dataset import/from src.dataset import/g' \
    -e 's/^from dataset\./from src.dataset./g' \
    -e 's/^from trainer\./from src.trainer./g' \
    -e 's/^from utils\./from src.utils./g' \
    -e 's/^import models\./import src.models./g' \
    -e 's/^import dataset\./import src.dataset./g' \
    -e 's/^import trainer\./import src.trainer./g' \
    -e 's/^import utils\./import src.utils./g' \
    {} \;

echo "导入路径修复完成！"

# 验证是否还有问题
echo ""
echo "检查是否还有未修复的导入..."
if grep -r "^from \(models\|dataset\|trainer\|utils\)\." src --include="*.py"; then
    echo "警告: 仍有未修复的导入路径"
else
    echo "✓ 所有导入路径已修复"
fi
