"""训练脚本

封装训练流程：读取配置、数据加载、损失计算、优化器更新与检查点保存。
满足以下要求：
- 每个 epoch 保存模型；
- 运行前检查是否有检查点并询问是否继续训练；
- tqdm 进度条显示 batch 级损失；
"""

import os
import yaml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils.logger import init_run_logger
from utils.trainer import if_continue, run_training

from models.yolov1QR import YOLOv1_QR
from data.datasets import QRCodeDataset


def read_train_config(path: str) -> dict:
    """读取并解析训练配置，返回字典。"""
    with open(path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    tcfg = cfg.get('train', {})
    return {
        'data_dir': tcfg.get('data_dir'),
        'continue_model': tcfg.get('continue_model'),
        'img_size': int(tcfg.get('img_size')),
        'S': int(tcfg.get('S')),
        'batch_size': int(tcfg.get('batch_size')),
        'num_workers': int(tcfg.get('num_workers')),
        'epochs': int(tcfg.get('epochs')),
        'learning_rate': float(tcfg.get('learning_rate')),
        'log_dir': str(tcfg.get('log_dir')),
        'save_interval': int(tcfg.get('save_interval', 1)),
        'device': str(tcfg.get('device', 'cuda:0')),
    }



from utils.visualizer import plot_run

def main() -> None:
    cfg = read_train_config('./config.yaml')

    device = torch.device(cfg['device'])
    logger, run_dir, ckpt_dir, recorder = init_run_logger(
        cfg['log_dir'], device, cfg['data_dir'], cfg['img_size'], cfg['S'], cfg['batch_size'], cfg['epochs']
    )

    dataset = QRCodeDataset(data_dir=cfg['data_dir'], img_size=cfg['img_size'], S=cfg['S'], if_train=True)
    dataloader = DataLoader(
        dataset,
        batch_size=cfg['batch_size'],
        shuffle=True,
        num_workers=cfg['num_workers'],
        pin_memory=(device.type == 'cuda'),
    )

    model = YOLOv1_QR().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])

    start_epoch = if_continue(cfg['continue_model'], model, optimizer, device, logger)

    run_training(
        model, dataloader, optimizer, device, cfg['S'], start_epoch, cfg['epochs'], ckpt_dir, logger, recorder, cfg['save_interval']
    )

    logger.info(f"Training finished. Plotting metrics to {run_dir}...")
    try:
        plot_run(run_dir)
        logger.info("Plots saved successfully.")
    except Exception as e:
        logger.error(f"Failed to plot metrics: {e}")


if __name__ == '__main__':
    main()
