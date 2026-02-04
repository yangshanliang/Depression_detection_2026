#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
临时禁用预训练模型加载（仅用于测试）
⚠️ 警告: 这会显著降低模型性能！仅用于调试目的。
"""
import os
import shutil

def backup_file(filepath):
    """备份文件"""
    backup_path = filepath + '.backup'
    if not os.path.exists(backup_path):
        shutil.copy2(filepath, backup_path)
        print(f"✅ 备份创建: {backup_path}")
    else:
        print(f"ℹ️  备份已存在: {backup_path}")

def disable_pretrained_loading():
    """禁用预训练模型加载"""
    visual_model_path = 'src/models/Generate_Visual_Model.py'

    print("=" * 70)
    print("⚠️  警告: 临时禁用预训练模型加载")
    print("=" * 70)
    print()
    print("这个脚本会:")
    print("  1. 备份原始文件")
    print("  2. 注释掉预训练模型加载代码")
    print("  3. 允许代码运行（但性能会大幅下降）")
    print()
    print("⚠️  重要提示:")
    print("  - 这只是临时方案，用于测试代码流程")
    print("  - 模型性能会显著降低")
    print("  - 训练时间会大幅增加")
    print("  - 最终结果可能不理想")
    print()

    # 确认
    response = input("确认继续? (yes/no): ")
    if response.lower() not in ['yes', 'y']:
        print("已取消")
        return

    # 备份
    backup_file(visual_model_path)

    # 读取文件
    with open(visual_model_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 修改代码
    new_lines = []
    skip_mode = False
    for i, line in enumerate(lines, 1):
        # 开始注释区域（第108行附近）
        if 'torch.serialization.add_safe_globals' in line:
            skip_mode = True
            new_lines.append('        # ===== 预训练模型加载已禁用（临时） =====\n')
            new_lines.append('        print("⚠️  警告: 跳过预训练模型加载，性能会降低！")\n')
            new_lines.append('        # ' + line)
            continue

        # 结束注释区域（load_state_dict之后）
        if skip_mode and 'load_state_dict' in line:
            new_lines.append('        # ' + line)
            skip_mode = False
            new_lines.append('        # ===== 预训练模型加载已禁用（结束） =====\n')
            continue

        # 在skip模式中，注释掉代码
        if skip_mode:
            if line.strip() and not line.strip().startswith('#'):
                new_lines.append('        # ' + line)
            else:
                new_lines.append(line)
        else:
            new_lines.append(line)

    # 写回文件
    with open(visual_model_path, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)

    print()
    print("=" * 70)
    print("✅ 修改完成!")
    print("=" * 70)
    print()
    print("现在可以运行（性能会降低）:")
    print("  python main.py --train True --fusion it --dataset dvlog-dataset")
    print()
    print("恢复原始文件:")
    print("  python scripts/setup/restore_pretrained.py")
    print()

def main():
    if not os.path.exists('src/models/Generate_Visual_Model.py'):
        print("错误: 找不到 src/models/Generate_Visual_Model.py")
        print("请确保在项目根目录运行此脚本")
        return 1

    disable_pretrained_loading()
    return 0

if __name__ == '__main__':
    import sys
    sys.exit(main())
