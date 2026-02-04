#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
验证所有导入是否正确
"""
import os
import sys
import re

def check_imports():
    """检查 src 目录下所有Python文件的导入语句"""
    errors = []
    checked_files = 0

    # 需要修复的导入模式
    bad_patterns = [
        (r'^from models\.', 'from src.models.'),
        (r'^from dataset\.', 'from src.dataset.'),
        (r'^from dataset import', 'from src.dataset import'),
        (r'^from trainer\.', 'from src.trainer.'),
        (r'^from utils\.', 'from src.utils.'),
        (r'^import models\.', 'import src.models.'),
        (r'^import dataset\.', 'import src.dataset.'),
        (r'^import trainer\.', 'import src.trainer.'),
        (r'^import utils\.', 'import src.utils.'),
    ]

    # 遍历 src 目录
    for root, dirs, files in os.walk('src'):
        for file in files:
            if file.endswith('.py'):
                filepath = os.path.join(root, file)
                checked_files += 1

                with open(filepath, 'r', encoding='utf-8') as f:
                    lines = f.readlines()

                for line_num, line in enumerate(lines, 1):
                    for pattern, suggestion in bad_patterns:
                        if re.match(pattern, line):
                            errors.append({
                                'file': filepath,
                                'line': line_num,
                                'content': line.strip(),
                                'suggestion': suggestion
                            })

    return errors, checked_files

def main():
    print("🔍 检查导入路径...")
    print("=" * 60)

    errors, checked_files = check_imports()

    print(f"\n已检查 {checked_files} 个Python文件\n")

    if errors:
        print(f"❌ 发现 {len(errors)} 个导入问题:\n")

        current_file = None
        for error in errors:
            if error['file'] != current_file:
                current_file = error['file']
                print(f"\n📄 {current_file}")

            print(f"  ├─ 行 {error['line']}: {error['content']}")
            print(f"  └─ 建议: 改为使用 '{error['suggestion']}'")

        print("\n" + "=" * 60)
        print("请运行修复脚本:")
        print("  Windows: scripts\\setup\\fix_imports.bat")
        print("  Linux/Mac: bash scripts/setup/fix_imports.sh")

        return 1
    else:
        print("✅ 所有导入路径正确!")
        print("\n可以安全运行:")
        print("  python main.py --train True --fusion it --dataset dvlog-dataset")

        return 0

if __name__ == '__main__':
    sys.exit(main())
