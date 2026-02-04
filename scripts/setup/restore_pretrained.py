#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
恢复被修改的文件到原始状态
"""
import os
import shutil

def restore_files():
    """恢复备份文件"""
    files_to_restore = [
        'src/models/Generate_Visual_Model.py',
    ]

    print("=" * 70)
    print("恢复原始文件")
    print("=" * 70)
    print()

    restored_count = 0
    for filepath in files_to_restore:
        backup_path = filepath + '.backup'

        if os.path.exists(backup_path):
            print(f"📁 {filepath}")
            print(f"   恢复自: {backup_path}")

            # 恢复
            shutil.copy2(backup_path, filepath)
            print(f"   ✅ 已恢复")

            # 可选：删除备份
            response = input(f"   删除备份文件? (y/n): ")
            if response.lower() == 'y':
                os.remove(backup_path)
                print(f"   🗑️  备份已删除")

            restored_count += 1
        else:
            print(f"ℹ️  {filepath}: 没有找到备份文件")

        print()

    print("=" * 70)
    if restored_count > 0:
        print(f"✅ 已恢复 {restored_count} 个文件")
        print()
        print("注意: 现在需要预训练模型才能运行")
        print("  参考: docs/PRETRAINED_MODELS.md")
    else:
        print("ℹ️  没有文件需要恢复")

    return 0

if __name__ == '__main__':
    import sys
    sys.exit(restore_files())
