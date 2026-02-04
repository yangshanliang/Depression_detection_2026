#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
检查预训练模型是否准备好
"""
import os
import sys
import torch

def check_pretrained_models():
    """检查预训练模型"""
    models_dir = 'pretrained_models'
    required_models = {
        'visualmae_pretrained.pth': {
            'required': True,
            'purpose': '视觉特征提取（ViT）',
            'min_size_mb': 80  # 预期大小
        },
        'audioset_10_10_0.4593.pth': {
            'required': True,
            'purpose': '音频特征提取（AST）',
            'min_size_mb': 300  # 预期大小
        }
    }

    print("=" * 70)
    print("预训练模型检查")
    print("=" * 70)
    print()

    all_ok = True
    for model_name, info in required_models.items():
        path = os.path.join(models_dir, model_name)

        print(f"📦 {model_name}")
        print(f"   用途: {info['purpose']}")

        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"   ✅ 已找到 ({size_mb:.2f} MB)")

            # 检查文件大小
            if size_mb < info['min_size_mb']:
                print(f"   ⚠️  文件可能不完整（预期 > {info['min_size_mb']} MB）")
                all_ok = False

            # 尝试加载
            try:
                checkpoint = torch.load(path, map_location='cpu', weights_only=False)
                if isinstance(checkpoint, dict):
                    if 'model' in checkpoint:
                        print(f"   ✅ 格式正确（包含 'model' key）")
                    else:
                        keys = list(checkpoint.keys())[:5]
                        print(f"   ✅ 格式正确（顶层keys: {keys}...)")
                else:
                    print(f"   ⚠️  格式可能不标准")
            except Exception as e:
                print(f"   ❌ 加载失败: {str(e)[:50]}")
                all_ok = False

        else:
            print(f"   ❌ 文件缺失")
            if info['required']:
                all_ok = False
                print(f"   💡 解决方案: 参考 docs/PRETRAINED_MODELS.md")

        print()

    print("=" * 70)
    if all_ok:
        print("✅ 所有预训练模型就绪！可以开始训练。")
        print()
        print("下一步:")
        print("  python main.py --train True --fusion it --dataset dvlog-dataset")
        return 0
    else:
        print("❌ 部分预训练模型缺失或损坏")
        print()
        print("解决方案:")
        print("  1. 查看详细文档: cat docs/PRETRAINED_MODELS.md")
        print("  2. 访问GitHub获取模型: https://github.com/rezwanh001/...")
        print("  3. 联系作者: rezwan@uwaterloo.ca")
        print()
        print("临时方案（不推荐）:")
        print("  python scripts/setup/disable_pretrained.py")
        return 1

if __name__ == '__main__':
    sys.exit(check_pretrained_models())
