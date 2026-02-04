"""
增强模型训练脚本
支持跨模态对比学习 + 注意力池化 + 多尺度特征

@Author: AI Assistant
@Date: 2026-02-01
"""

import warnings
warnings.simplefilter("ignore", category=FutureWarning)
import logging
logging.getLogger("speechbrain").setLevel(logging.WARNING)
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
import argparse
import numpy as np
import random
import yaml
import wandb
import torch
from tqdm import tqdm
from torch.utils.data import ConcatDataset, Subset, DataLoader
from sklearn.model_selection import KFold
import sys
sys.path.append('./')

# 导入增强模型
from src.models.MultiModalDepDetEnhanced import MultiModalDepDetEnhanced
from src.dataset import get_dvlog_dataloader, get_lmvd_dataloader, _collate_fn
from src.utils.utils import LOG_INFO, EarlyStopping, adjust_learning_rate
from src.utils.losses import CombinedLoss


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(2025)

CONFIG_PATH = "./configs/config.yaml"


def parse_args():
    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)

    parser = argparse.ArgumentParser(
        description="训练增强版多模态抑郁检测模型"
    )

    # 原有参数
    parser.add_argument("--data_dir", type=str)
    parser.add_argument("--train_gender", type=str)
    parser.add_argument("--test_gender", type=str)
    parser.add_argument("-m", "--model", type=str)
    parser.add_argument("-e", "--epochs", type=int)
    parser.add_argument("-bs", "--batch_size", type=int)
    parser.add_argument("-lr", "--learning_rate", type=float)
    parser.add_argument('--optimizer', default='Adam', type=str)
    parser.add_argument('--amsgrad', default=0, type=int)
    parser.add_argument('--momentum', default=0.9, type=float)
    parser.add_argument('--lr_steps', default=[200, 300, 400, 550, 700],
                       type=float, nargs="+")
    parser.add_argument('--dampening', default=0.9, type=float)
    parser.add_argument('--weight_decay', default=1e-3, type=float)
    parser.add_argument('--lr_patience', default=10, type=int)
    parser.add_argument("-ds", "--dataset", type=str)
    parser.add_argument("-g", "--gpu", type=str)
    parser.add_argument("-wdb", "--if_wandb", type=bool)
    parser.add_argument("-tqdm", "--tqdm_able", type=bool)
    parser.add_argument("-tr", "--train", type=bool)
    parser.add_argument("--cross_infer", default=False, type=bool)
    parser.add_argument("-d", "--device", type=str, nargs="*")
    parser.add_argument('-n_h', '--num_heads', default=1, type=int)
    parser.add_argument('-fus', '--fusion', default='lt', type=str)
    parser.add_argument('-folds', '--num_folds', default=5, type=int)
    parser.add_argument('--start_fold', default=0, type=int)
    parser.add_argument('--begin_epoch', default=1, type=int)
    parser.add_argument('--resume_path', default='', type=str)

    # ===== 新增参数：控制改进模块 =====
    parser.add_argument('--use_contrastive', default=True, type=bool,
                       help='是否使用跨模态对比学习')
    parser.add_argument('--use_attention_pooling', default=True, type=bool,
                       help='是否使用注意力池化')
    parser.add_argument('--use_multi_scale', default=True, type=bool,
                       help='是否使用多尺度特征金字塔')
    parser.add_argument('--contrastive_weight', default=0.1, type=float,
                       help='对比损失权重 (lambda)')
    parser.add_argument('--contrastive_dim', default=256, type=int,
                       help='对比学习投影维度')
    parser.add_argument('--contrastive_temp', default=0.07, type=float,
                       help='对比学习温度参数')

    parser.set_defaults(**config)
    args = parser.parse_args()

    return args


def enhanced_train_epoch(net, train_loader, loss_fn, optimizer, lr_scheduler,
                         device, current_epoch, total_epochs, tqdm_able,
                         contrastive_weight=0.1, cross_infer=False):
    """
    增强版训练函数，支持对比损失

    Args:
        contrastive_weight: 对比损失权重
    """
    net.train()
    sample_count = 0
    running_loss = 0.
    running_cls_loss = 0.
    running_contrast_loss = 0.
    correct_count = 0

    with tqdm(
        train_loader, desc=f"Training epoch {current_epoch}/{total_epochs}",
        leave=False, unit="batch", disable=tqdm_able
    ) as pbar:
        for x, y, mask in pbar:
            x = x.to(device)
            y = y.to(device).float().unsqueeze(1)
            mask = mask.to(device) if mask is not None else None

            optimizer.zero_grad()

            # 前向传播（获取logits和对比损失）
            logits, contrast_loss = net(x, mask, return_attn=False)

            # 分类损失（CombinedLoss需要model参数）
            cls_loss = loss_fn(logits, y, net)

            # 总损失
            if contrast_loss is not None:
                total_loss = cls_loss + contrastive_weight * contrast_loss
                running_contrast_loss += contrast_loss.item() * x.size(0)
            else:
                total_loss = cls_loss

            # 反向传播
            total_loss.backward()
            optimizer.step()

            # 统计
            running_loss += total_loss.item() * x.size(0)
            running_cls_loss += cls_loss.item() * x.size(0)
            sample_count += x.size(0)

            # 准确率
            preds = (torch.sigmoid(logits) > 0.5).float()
            correct_count += (preds == y).sum().item()

            # 更新进度条
            pbar.set_postfix({
                'loss': total_loss.item(),
                'cls': cls_loss.item(),
                'contrast': contrast_loss.item() if contrast_loss is not None else 0.0
            })

    epoch_loss = running_loss / sample_count
    epoch_cls_loss = running_cls_loss / sample_count
    epoch_contrast_loss = running_contrast_loss / sample_count if running_contrast_loss > 0 else 0.0
    epoch_acc = correct_count / sample_count

    return {
        "loss": epoch_loss,
        "cls_loss": epoch_cls_loss,
        "contrast_loss": epoch_contrast_loss,
        "acc": epoch_acc
    }


def enhanced_val(net, val_loader, loss_fn, device, tqdm_able, msg='',
                contrastive_weight=0.1, cross_infer=False):
    """
    增强版验证函数，支持对比损失
    """
    net.eval()
    sample_count = 0
    running_loss = 0.
    running_cls_loss = 0.
    running_contrast_loss = 0.
    correct_count = 0

    all_preds = []
    all_labels = []

    with torch.no_grad():
        with tqdm(val_loader, desc=f"Validation {msg}", leave=False,
                 unit="batch", disable=tqdm_able) as pbar:
            for x, y, mask in pbar:
                x = x.to(device)
                y = y.to(device).float().unsqueeze(1)
                mask = mask.to(device) if mask is not None else None

                # 前向传播
                logits, contrast_loss = net(x, mask, return_attn=False)

                # 分类损失（CombinedLoss需要model参数）
                cls_loss = loss_fn(logits, y, net)

                # 总损失
                if contrast_loss is not None:
                    total_loss = cls_loss + contrastive_weight * contrast_loss
                    running_contrast_loss += contrast_loss.item() * x.size(0)
                else:
                    total_loss = cls_loss

                running_loss += total_loss.item() * x.size(0)
                running_cls_loss += cls_loss.item() * x.size(0)
                sample_count += x.size(0)

                # 预测
                preds = (torch.sigmoid(logits) > 0.5).float()
                correct_count += (preds == y).sum().item()

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())

    # 计算基础指标
    from sklearn.metrics import precision_score, recall_score, f1_score

    all_preds = np.array(all_preds).flatten()
    all_labels = np.array(all_labels).flatten()

    epoch_loss = running_loss / sample_count
    epoch_acc = correct_count / sample_count
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)

    # ========== 计算 Weighted 和 Unweighted 指标（与原始模型一致） ==========
    num_samples = len(all_labels)
    if num_samples == 0:
        return {
            "loss": epoch_loss,
            "cls_loss": running_cls_loss / sample_count,
            "contrast_loss": running_contrast_loss / sample_count if running_contrast_loss > 0 else 0.0,
            "acc": epoch_acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "weighted_accuracy": 0.0,
            "unweighted_accuracy": 0.0,
            "weighted_precision": 0.0,
            "unweighted_precision": 0.0,
            "weighted_recall": 0.0,
            "unweighted_recall": 0.0,
            "weighted_f1": 0.0,
            "unweighted_f1": 0.0,
        }

    # 计算每个类别的指标
    class_labels = sorted(list(set(all_labels.tolist())))
    class_counts = {label: all_labels.tolist().count(label) for label in class_labels}
    class_tp = {label: 0 for label in class_labels}
    class_fp = {label: 0 for label in class_labels}
    class_fn = {label: 0 for label in class_labels}
    class_tn = {label: 0 for label in class_labels}

    # 计算 TP, FP, FN, TN for both classes
    for true, pred in zip(all_labels.tolist(), all_preds.tolist()):
        if true == 1 and pred == 1:
            class_tp[1] += 1
        elif true == 0 and pred == 1:
            class_fp[1] += 1
        elif true == 1 and pred == 0:
            class_fn[1] += 1
        elif true == 0 and pred == 0:
            class_tp[0] += 1

    # Class-specific metrics
    class_precision = {
        label: class_tp[label] / (class_tp[label] + class_fp[label])
        if (class_tp[label] + class_fp[label]) > 0 else 0.0
        for label in class_labels
    }
    class_recall = {
        label: class_tp[label] / (class_tp[label] + class_fn[label])
        if (class_tp[label] + class_fn[label]) > 0 else 0.0
        for label in class_labels
    }
    class_f1 = {
        label: 2 * (class_precision[label] * class_recall[label]) / (class_precision[label] + class_recall[label])
        if (class_precision[label] + class_recall[label]) > 0 else 0.0
        for label in class_labels
    }
    class_accuracy = {
        label: (class_tp[label] + class_tn[label]) / class_counts[label]
        if class_counts[label] > 0 else 0.0
        for label in class_labels
    }

    # Weighted and unweighted metrics
    weighted_accuracy = sum(class_accuracy[label] * class_counts[label] for label in class_labels) / num_samples
    weighted_precision = sum(class_precision[label] * class_counts[label] for label in class_labels) / num_samples
    weighted_recall = sum(class_recall[label] * class_counts[label] for label in class_labels) / num_samples
    weighted_f1 = sum(class_f1[label] * class_counts[label] for label in class_labels) / num_samples

    unweighted_accuracy = sum(class_accuracy.values()) / len(class_labels)
    unweighted_precision = sum(class_precision.values()) / len(class_labels)
    unweighted_recall = sum(class_recall.values()) / len(class_labels)
    unweighted_f1 = sum(class_f1.values()) / len(class_labels)

    return {
        "loss": epoch_loss,
        "cls_loss": running_cls_loss / sample_count,
        "contrast_loss": running_contrast_loss / sample_count if running_contrast_loss > 0 else 0.0,
        "acc": epoch_acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "weighted_accuracy": weighted_accuracy,
        "unweighted_accuracy": unweighted_accuracy,
        "weighted_precision": weighted_precision,
        "unweighted_precision": unweighted_precision,
        "weighted_recall": weighted_recall,
        "unweighted_recall": unweighted_recall,
        "weighted_f1": weighted_f1,
        "unweighted_f1": unweighted_f1,
    }


def main():
    args = parse_args()
    args.data_dir = os.path.join(args.data_dir, args.dataset)

    # 加载数据
    if args.dataset == 'dvlog-dataset':
        train_loader = get_dvlog_dataloader(
            args.data_dir, "train", args.batch_size, args.train_gender
        )
        val_loader = get_dvlog_dataloader(
            args.data_dir, "valid", args.batch_size, args.test_gender
        )
        test_loader = get_dvlog_dataloader(
            args.data_dir, "test", args.batch_size, args.test_gender
        )

        train_dataset = train_loader.dataset
        val_dataset = val_loader.dataset
        test_dataset = test_loader.dataset
        combined_dataset = ConcatDataset([train_dataset, val_dataset, test_dataset])

    elif args.dataset == 'lmvd-dataset':
        # ... (类似处理)
        pass

    kf = KFold(n_splits=args.num_folds, shuffle=True, random_state=42)
    all_indices = np.arange(len(combined_dataset))

    for fold, (train_indices, val_indices) in enumerate(kf.split(all_indices)):
        if fold < args.start_fold:
            LOG_INFO(f"Skipping Fold {fold+1}/{args.num_folds}")
            continue

        LOG_INFO(f"=" * 60)
        LOG_INFO(f"Fold {fold+1}/{args.num_folds}")
        LOG_INFO(f"=" * 60)

        # ===== 构建增强模型 =====
        if args.model == "MultiModalDepDetEnhanced":
            if args.dataset == 'lmvd-dataset':
                net = MultiModalDepDetEnhanced(
                    **args.lmvd,
                    fusion=args.fusion,
                    num_heads=args.num_heads,
                    use_contrastive=args.use_contrastive,
                    use_attention_pooling=args.use_attention_pooling,
                    use_multi_scale=args.use_multi_scale,
                    contrastive_dim=args.contrastive_dim,
                    contrastive_temp=args.contrastive_temp
                )
            elif args.dataset == 'dvlog-dataset':
                net = MultiModalDepDetEnhanced(
                    **args.dvlog,
                    fusion=args.fusion,
                    num_heads=args.num_heads,
                    use_contrastive=args.use_contrastive,
                    use_attention_pooling=args.use_attention_pooling,
                    use_multi_scale=args.use_multi_scale,
                    contrastive_dim=args.contrastive_dim,
                    contrastive_temp=args.contrastive_temp
                )
        else:
            raise NotImplementedError(f"Model {args.model} not implemented")

        # 打印模型配置
        LOG_INFO(f"模型配置:", "cyan")
        LOG_INFO(f"  - 融合策略: {args.fusion}")
        LOG_INFO(f"  - 跨模态对比学习: {args.use_contrastive}")
        LOG_INFO(f"  - 注意力池化: {args.use_attention_pooling}")
        LOG_INFO(f"  - 多尺度特征: {args.use_multi_scale}")
        if args.use_contrastive:
            LOG_INFO(f"  - 对比损失权重: {args.contrastive_weight}")

        # 设备配置
        if args.device[0] != 'cpu':
            args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        net = net.to(args.device)

        # 损失函数
        loss_fn = CombinedLoss(lambda_reg=1e-5, focal_weight=0.5, l2_weight=0.5)

        # 优化器
        if args.optimizer == "Adam":
            optimizer = torch.optim.Adam(
                filter(lambda p: p.requires_grad, net.parameters()),
                lr=args.learning_rate,
                weight_decay=args.weight_decay,
                amsgrad=args.amsgrad
            )
        elif args.optimizer == "SGD":
            optimizer = torch.optim.SGD(
                filter(lambda p: p.requires_grad, net.parameters()),
                lr=args.learning_rate,
                momentum=args.momentum,
                dampening=args.dampening,
                weight_decay=args.weight_decay
            )
        elif args.optimizer == "AdamW":
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, net.parameters()),
                lr=args.learning_rate,
                weight_decay=args.weight_decay,
                amsgrad=args.amsgrad
            )
        else:
            raise ValueError(f"Unsupported optimizer: {args.optimizer}")

        # 学习率调度器
        if args.lr_scheduler == "cos":
            lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs // 5, eta_min=args.learning_rate / 20
            )
        else:
            lr_scheduler = None

        # Early Stopping
        early_stopping = EarlyStopping(
            patience=15,
            delta=0.0,
            verbose=True,
            save_path=os.path.join(
                args.save_dir,
                f"{args.dataset}_{args.model}_{args.fusion}_{str(fold)}",
                "checkpoints",
                "best_model.pth"
            ),
            mode='max'
        )

        best_val_acc = -1.0

        # 数据加载器
        train_subset = Subset(combined_dataset, train_indices.tolist())
        val_subset = Subset(combined_dataset, val_indices.tolist())

        train_loader_fold = DataLoader(train_subset, batch_size=args.batch_size,
                                       shuffle=True, collate_fn=_collate_fn)
        val_loader_fold = DataLoader(val_subset, batch_size=args.batch_size,
                                     shuffle=False, collate_fn=_collate_fn)

        # ===== 训练循环 =====
        if args.train:
            for epoch in range(args.begin_epoch, args.epochs + 1):
                adjust_learning_rate(optimizer, epoch, args)

                # 训练
                train_results = enhanced_train_epoch(
                    net, train_loader_fold, loss_fn, optimizer, lr_scheduler,
                    args.device, epoch, args.epochs, args.tqdm_able,
                    contrastive_weight=args.contrastive_weight
                )

                # 验证
                val_results = enhanced_val(
                    net, val_loader_fold, loss_fn, args.device, args.tqdm_able,
                    msg='Validation', contrastive_weight=args.contrastive_weight
                )

                # 打印结果（格式与原始模型一致）
                LOG_INFO(f"Epoch [{epoch}/{args.epochs}]")
                LOG_INFO(f"  Train - Loss: {train_results['loss']:.4f}, "
                        f"Cls: {train_results['cls_loss']:.4f}, "
                        f"Contrast: {train_results['contrast_loss']:.4f}, "
                        f"Acc: {train_results['acc']:.4f}")
                LOG_INFO(f"  Val   - Loss: {val_results['loss']:.4f}, "
                        f"Acc: {val_results['acc']:.4f}, "
                        f"Precision: {val_results['precision']:.4f}, "
                        f"Recall: {val_results['recall']:.4f}, "
                        f"F1: {val_results['f1']:.4f}, "
                        f"WF1: {val_results['weighted_f1']:.4f}, "
                        f"UF1: {val_results['unweighted_f1']:.4f}")

                val_acc = val_results["acc"]

                # 保存最佳模型
                if val_acc > best_val_acc:
                    best_val_acc = val_acc

                    state = {
                        'epoch': epoch,
                        'arch': args.model,
                        'state_dict': net.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'best_val_acc': best_val_acc,
                        'model_config': {
                            'use_contrastive': args.use_contrastive,
                            'use_attention_pooling': args.use_attention_pooling,
                            'use_multi_scale': args.use_multi_scale,
                            'contrastive_weight': args.contrastive_weight
                        }
                    }
                    save_path = f"{args.save_dir}/{args.dataset}_{args.model}_{args.fusion}_{str(fold)}/checkpoints/best_model.pt"

                    # 确保保存目录存在
                    save_dir = os.path.dirname(save_path)
                    os.makedirs(save_dir, exist_ok=True)

                    torch.save(state, save_path)
                    LOG_INFO(f"✅ Model saved: {save_path} | Val Acc: {best_val_acc:.4f}", 'green')

                # Early stopping
                early_stopping(val_acc, net)
                if early_stopping.early_stop:
                    LOG_INFO("Early stopping triggered", 'red')
                    break

                # WandB logging
                if args.if_wandb:
                    wandb.log({
                        "epoch": epoch,
                        "train/loss": train_results["loss"],
                        "train/cls_loss": train_results["cls_loss"],
                        "train/contrast_loss": train_results["contrast_loss"],
                        "train/acc": train_results["acc"],
                        "val/loss": val_results["loss"],
                        "val/acc": val_results["acc"],
                        "val/f1": val_results["f1"],
                        "val/precision": val_results["precision"],
                        "val/recall": val_results["recall"]
                    })

        # ===== 测试最佳模型 =====
        LOG_INFO("=" * 60)
        LOG_INFO(f"Testing best model for Fold {fold+1}", "cyan")
        LOG_INFO("=" * 60)

        # 加载最佳模型
        best_model_path = f"{args.save_dir}/{args.dataset}_{args.model}_{args.fusion}_{str(fold)}/checkpoints/best_model.pt"
        if os.path.exists(best_model_path):
            LOG_INFO(f"best_state_path: {best_model_path}")
            checkpoint = torch.load(best_model_path, map_location=args.device, weights_only=False)
            net.load_state_dict(checkpoint['state_dict'])
        else:
            LOG_INFO(f"Warning: Best model not found at {best_model_path}, using current model", "yellow")

        net.eval()
        test_results = enhanced_val(
            net, val_loader_fold, loss_fn, args.device, args.tqdm_able,
            msg='Testing', contrastive_weight=args.contrastive_weight
        )

        # 输出详细测试结果（与原始模型格式一致）
        LOG_INFO(f"Test Result: {test_results}", "magenta")

        # 彩色输出每个指标
        color_map = {
            "loss": "red",
            "cls_loss": "red",
            "contrast_loss": "yellow",
            "acc": "cyan",
            "precision": "magenta",
            "recall": "yellow",
            "f1": "green",
            "weighted_accuracy": "blue",
            "unweighted_accuracy": "cyan",
            "weighted_precision": "magenta",
            "unweighted_precision": "yellow",
            "weighted_recall": "cyan",
            "unweighted_recall": "green",
            "weighted_f1": "blue",
            "unweighted_f1": "cyan",
        }
        for key, value in test_results.items():
            color = color_map.get(key, 'blue')
            LOG_INFO(f"{key}: {value:.4f}", color)

        # 保存结果到文件
        results_dir = "./results"
        os.makedirs(results_dir, exist_ok=True)

        if args.cross_infer:
            result_file = f'{results_dir}/{args.dataset}_{args.model}_{args.fusion}_cross_{str(fold)}.txt'
        else:
            result_file = f'{results_dir}/{args.dataset}_{args.model}_{args.fusion}_{str(fold)}.txt'

        with open(result_file, 'w') as f:
            test_result_str = f'Accuracy:{test_results["acc"]}, Precision:{test_results["precision"]}, Recall:{test_results["recall"]}, F1:{test_results["f1"]}, ' \
                            f'Avg:{(test_results["acc"] + test_results["precision"] + test_results["recall"] + test_results["f1"])/4.0}, ' \
                            f'WA:{test_results["weighted_accuracy"]}, UA:{test_results["unweighted_accuracy"]}, ' \
                            f'WP:{test_results["weighted_precision"]}, UP:{test_results["unweighted_precision"]}, ' \
                            f'WR:{test_results["weighted_recall"]}, UR:{test_results["unweighted_recall"]}, ' \
                            f'WF:{test_results["weighted_f1"]}, UF:{test_results["unweighted_f1"]}, ' \
                            f'ClsLoss:{test_results["cls_loss"]}, ContrastLoss:{test_results["contrast_loss"]}'
            f.write(test_result_str)

        LOG_INFO(f"Results saved to: {result_file}", "green")

        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
