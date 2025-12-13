"""YOLOv1_QR 预测脚本

功能：
- 单图预测并保存可视化与结果
- 测试集评估并输出 precision/recall/mIoU 及逐图预测

在 config.yaml 的 predict 配置参数：
predict:
  image_path: ./dataset/images/test/sample.jpg
  out_dir: ./predictions/single
  run_test: true
"""
import os
import json
import yaml
import torch
from torch.utils.data import DataLoader
from PIL import Image, ImageDraw, ImageFont
import torchvision.transforms as transforms
import matplotlib
matplotlib.use("Agg")  # 设置非交互式后端
import matplotlib.pyplot as plt

from models.yolov1QR import YOLOv1_QR
from data.datasets import QRCodeDataset
from utils.utils import cell_to_bbox, DetectionMetrics, compute_ap
from models.utils import nms

def read_predict_config(path: str) -> dict:
    """读取并解析 predict 段配置，返回统一字典；CLI 参数可覆盖此处配置。"""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    pcfg = cfg.get("predict", {})
    return {
        "ckpt_path": pcfg.get("ckpt_path") or "",
        "data_dir": pcfg.get("data_dir", "./dataset"),
        "img_size": int(pcfg.get("img_size", 512)),
        "S": int(pcfg.get("S", 4)),
        "conf_thresh": float(pcfg.get("conf_thresh", 0.5)),
        "iou_thresh": float(pcfg.get("iou_thresh", 0.5)),
        "save_dir": pcfg.get("save_dir", "./predictions"),

        "image_path": pcfg.get("image_path") or "",
        "out_dir": pcfg.get("out_dir", "./predictions/single"),
        "run_test": bool(pcfg.get("run_test", False)),  # 是否运行测试集评估
        "test_batch_size": int(pcfg.get("test_batch_size", 64)),
        "device": pcfg.get("device", "cuda:0"),  # 设备，cuda:0 或 cpu
    }

def load_model(ckpt_path: str | None, device: torch.device) -> YOLOv1_QR:
    """构建模型并按需加载权重。"""
    model = YOLOv1_QR().to(device)
    if ckpt_path and os.path.isfile(ckpt_path):
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state.get("model_state", state))
    return model

def build_transform(img_size: int):
    """构建图像预处理变换。"""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])

def decode_boxes(pred: torch.Tensor, S: int, conf_thresh: float, iou_thresh: float, sample_idx: int = 0):
    """将网络输出解码为归一化坐标框，返回 NMS 后和 NMS 前的 [(box, score)] 列表。"""
    B = pred.size(0)
    pred = pred.view(B, S, S, 5).detach().cpu()  # 转换为 [B, S, S, 5] 格式
    boxes = []
    scores = []
    for j in range(S):
        for i in range(S):
            conf = float(pred[int(sample_idx), j, i, 4])
            if conf >= conf_thresh:
                x1, y1, x2, y2 = cell_to_bbox(i, j,
                                              float(pred[int(sample_idx), j, i, 0]),
                                              float(pred[int(sample_idx), j, i, 1]),
                                              float(pred[int(sample_idx), j, i, 2]),
                                              float(pred[int(sample_idx), j, i, 3]), S)
                boxes.append((x1, y1, x2, y2))
                scores.append(conf)
    
    raw_boxes = [(boxes[i], scores[i]) for i in range(len(boxes))]
    keep = nms(boxes, scores, iou_thresh)
    nms_boxes = [(boxes[k], scores[k]) for k in keep]
    return nms_boxes, raw_boxes

def draw_boxes(image_path: str, boxes: list, out_path: str):
    """在原图上绘制预测框并保存。"""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    try:
        font_size = max(12, int(min(w, h) * 0.02))  # 字体大小为图像尺寸的 2%，不小于 12
        font = ImageFont.truetype("arial.ttf", font_size)   # 尝试加载 Arial 字体，失败时使用默认字体
    except Exception:
        font = ImageFont.load_default()
        
    for (x1, y1, x2, y2), score in boxes:
        x1p, y1p, x2p, y2p = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
        draw.rectangle([x1p, y1p, x2p, y2p], outline=(255, 0, 0), width=3)
        label = f"QR:{score:.2f}"
        
        ty = y1p - 12 if (y1p - 12) > 0 else (y1p + 2)
        tx = x1p + 2
        try:
            bbox = draw.textbbox((tx, ty), label, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        except Exception:
            tw, th = draw.textsize(label, font=font)
            
        draw.rectangle([tx - 1, ty - 1, tx + tw + 1, ty + th + 1], fill=(0, 0, 0))
        draw.text((tx, ty), label, fill=(255, 255, 0), font=font)
        
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path)

def save_txt(out_path: str, boxes: list):
    """保存预测结果到文本。"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for (x1, y1, x2, y2), score in boxes:
            f.write(f"{score:.6f} {x1:.6f} {y1:.6f} {x2:.6f} {y2:.6f}\n")

def plot_pr_curve(precisions: list, recalls: list, ap: float, save_path: str):
    """绘制 Precision-Recall 曲线。"""
    plt.figure(figsize=(8, 6))
    plt.plot(recalls, precisions, label=f"AP = {ap:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve (AP={ap:.4f})")
    plt.legend(loc="lower left")
    plt.grid(True)
    plt.xlim([0.0, 1.01])
    plt.ylim([0.0, 1.01])
    plt.savefig(save_path)
    plt.close()

def run_single(config: dict, device: torch.device):
    """单图预测模式。"""
    image_path = config["image_path"]
    out_dir = config["out_dir"]
    if not image_path:
        raise SystemExit("image_path 未提供")
    if not os.path.isfile(image_path):
        raise SystemExit(f"图片不存在: {image_path}")
        
    ckpt_path = config["ckpt_path"] or ""
    if not ckpt_path:
        raise SystemExit("未找到权重文件")
        
    model = load_model(ckpt_path, device)
    model.eval()
    
    tfm = build_transform(config["img_size"])
    img = Image.open(image_path).convert("RGB")  # 确保图像为 RGB 模式
    img_t = tfm(img).unsqueeze(0).to(device)    # 转换为模型输入格式
    
    with torch.no_grad():
        pred = model(img_t)
        
    boxes, raw_boxes = decode_boxes(pred, config["S"], config["conf_thresh"], config["iou_thresh"])
    base = os.path.splitext(os.path.basename(image_path))[0]    # 图片文件名（无扩展名）
    
    draw_boxes(image_path, boxes, os.path.join(out_dir, f"{base}_pred.jpg"))
    save_txt(os.path.join(out_dir, f"{base}.txt"), boxes)
    save_txt(os.path.join(out_dir, f"{base}_raw.txt"), raw_boxes)

def run_test(config: dict, device: torch.device):
    """批量测试与评估模式。"""
    ckpt_path = config["ckpt_path"] or ""
    if not ckpt_path:
        raise SystemExit("未找到权重文件")
        
    model = load_model(ckpt_path, device)
    model.eval()
    
    image_dir = os.path.join(config["data_dir"], "test", "images")
    label_dir = os.path.join(config["data_dir"], "test", "labels")
    save_base = os.path.join(config["save_dir"], "test")
    
    dirs = {
        "preds": os.path.join(save_base, "preds"),
        "preds_raw": os.path.join(save_base, "preds_raw"),
        "vis": os.path.join(save_base, "vis")
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    # 如果没有标签目录，则仅执行批量预测
    if not os.path.isdir(label_dir):
        tfm = build_transform(config["img_size"])
        img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        files = []
        if os.path.isdir(image_dir):
            files = [f for f in os.listdir(image_dir) if os.path.splitext(f)[1].lower() in img_exts]    # 过滤图片文件，仅保留指定扩展名
            
        count = 0
        with torch.no_grad():
            for img_file in sorted(files):
                img_path = os.path.join(image_dir, img_file)
                img = Image.open(img_path).convert("RGB")
                img_t = tfm(img).unsqueeze(0).to(device)
                pred = model(img_t)
                boxes, raw_boxes = decode_boxes(pred, config["S"], config["conf_thresh"], config["iou_thresh"]) 
                
                base = os.path.splitext(os.path.basename(img_file))[0]
                save_txt(os.path.join(dirs["preds"], f"{base}.txt"), boxes)
                save_txt(os.path.join(dirs["preds_raw"], f"{base}.txt"), raw_boxes)
                draw_boxes(img_path, boxes, os.path.join(dirs["vis"], f"{base}_pred.jpg"))
                count += 1
        print(f"labels 路径不存在，仅预测完成: {count} 张")
        return

    # 有标签则进行完整评估
    ds = QRCodeDataset(data_dir=config["data_dir"], img_size=config["img_size"], S=config["S"], if_train=False)
    loader = DataLoader(ds, batch_size=config.get("test_batch_size", 64), shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    metrics = DetectionMetrics(iou_thresh=config["iou_thresh"], conf_thresh=config["conf_thresh"])
    
    all_det_boxes = []
    all_gt_boxes = {}
    global_index = 0

    with torch.no_grad():
        for (imgs, targets) in loader:
            imgs = imgs.to(device)
            targets = targets.to(device)
            pred = model(imgs)
            
            # 更新批次指标
            metrics.update(pred, targets, config["S"]) 
            
            B = pred.size(0)    # 批次大小
            for b in range(B):
                boxes, raw_boxes = decode_boxes(pred, config["S"], config["conf_thresh"], config["iou_thresh"], sample_idx=b)
                
                # 收集预测框用于计算 AP (使用 NMS 后的框)
                for box, score in boxes:
                    all_det_boxes.append((global_index, score, *box))
                    
                # 收集真实框
                gts = []
                t = targets[b].cpu() # (S, S, 5)
                for j in range(config["S"]):
                    for i in range(config["S"]):
                        if t[j, i, 4] == 1:
                            x_off, y_off, w, h = t[j, i, 0:4].tolist()
                            gts.append(cell_to_bbox(i, j, x_off, y_off, w, h, config["S"]))
                all_gt_boxes[global_index] = gts

                # 保存结果与可视化
                img_path, _ = ds.samples[global_index]
                base = os.path.splitext(os.path.basename(img_path))[0]
                save_txt(os.path.join(dirs["preds"], f"{base}.txt"), boxes)
                save_txt(os.path.join(dirs["preds_raw"], f"{base}.txt"), raw_boxes)
                draw_boxes(img_path, boxes, os.path.join(dirs["vis"], f"{base}_pred.jpg"))
                
                global_index += 1

    precision, recall, miou = metrics.compute()
    ap, precisions, recalls = compute_ap(all_det_boxes, all_gt_boxes, config["iou_thresh"])
    
    print(f"Test Results: Precision={precision:.4f}, Recall={recall:.4f}, mIoU={miou:.4f}, AP={ap:.4f}")
    plot_pr_curve(precisions, recalls, ap, os.path.join(save_base, "pr_curve.png"))

    with open(os.path.join(save_base, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({
            "precision": precision, 
            "recall": recall, 
            "mIoU": miou, 
            "AP": ap, 
            "count": global_index
        }, f, ensure_ascii=False, indent=2)

def main():
    config = read_predict_config('config.yaml') # 从配置文件加载
    device = torch.device(config["device"])
    
    if config["run_test"]:
        run_test(config, device)
    else:
        run_single(config,device)

if __name__ == "__main__":
    main()
