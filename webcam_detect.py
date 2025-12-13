import os
import time
import argparse
import yaml
import torch
import torchvision.transforms as transforms


def read_predict_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    pcfg = cfg.get("predict", {})
    return {
        "ckpt_path": str(pcfg.get("ckpt_path") or ""),
        "img_size": int(pcfg.get("img_size", 512)),
        "S": int(pcfg.get("S", 4)),
        "conf_thresh": float(pcfg.get("conf_thresh", 0.5)), # 置信度阈值
        "iou_thresh": float(pcfg.get("iou_thresh", 0.5)), # NMS 阈值
        "live_save_dir": str(pcfg.get("live_save_dir", "./predictions/live")),
        "webcam_index": int(pcfg.get("webcam_index", 0)),
        "record": bool(pcfg.get("record", False)),  # 是否录制视频
        "capture_fps": float(pcfg.get("capture_fps", 30.0)),    # 摄像头捕获帧率
        "record_fps": float(pcfg.get("record_fps", 30.0)),    # 视频录制帧率
        "device": str(pcfg.get("device", "cuda:0")),    # 设备，cuda:0 或 cpu
    }

from models.yolov1QR import YOLOv1_QR
from utils.utils import cell_to_bbox
from models.utils import nms

def load_model(ckpt_path: str | None, device: torch.device) -> YOLOv1_QR:
    model = YOLOv1_QR().to(device)
    if ckpt_path and os.path.isfile(ckpt_path):
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state.get("model_state", state))
    return model

def build_transform(img_size: int):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])

def decode_boxes(pred: torch.Tensor, S: int, conf_thresh: float, iou_thresh: float):
    """
    解码模型输出的预测框
    Args:
        pred: 模型输出的预测框，形状为 (B, S, S, 5)
        S: 网格大小
        conf_thresh: 置信度阈值
        iou_thresh: NMS 阈值
    Returns:
        解码后的预测框，形状为 (N, 4)，N 为保留的框数量
    """
    B = pred.size(0)
    pred = pred.view(B, S, S, 5).detach().cpu()
    boxes = []
    scores = []
    for j in range(S):
        for i in range(S):
            conf = float(pred[0, j, i, 4])
            if conf >= conf_thresh:
                x1, y1, x2, y2 = cell_to_bbox(
                    i, j,
                    float(pred[0, j, i, 0]),
                    float(pred[0, j, i, 1]),
                    float(pred[0, j, i, 2]),
                    float(pred[0, j, i, 3]), S)
                boxes.append((x1, y1, x2, y2))
                scores.append(conf)
    keep = nms(boxes, scores, iou_thresh)
    return [(boxes[k], scores[k]) for k in keep]

def main():
    import cv2
    cfg = read_predict_config("./config.yaml")
    device = torch.device(cfg["device"])
    
    ckpt_path = cfg["ckpt_path"] or ""
    if not ckpt_path:
        print("未找到权重文件，请在 predict.ckpt_path 指定或训练后再试")
        return
    model = load_model(ckpt_path, device)
    model.eval()
    tfm = build_transform(cfg["img_size"])

    cap = cv2.VideoCapture(cfg["webcam_index"]) # 打开摄像头
    if not cap.isOpened():
        print(f"无法打开摄像头: index={cfg['webcam_index']}")
        return
    try:
        cap.set(cv2.CAP_PROP_FPS, cfg["capture_fps"])   # 设置摄像头捕获帧率
    except Exception:
        pass

    os.makedirs(cfg["live_save_dir"], exist_ok=True)
    writer = None   # 视频写入对象
    out_path = None

    def start_record(h_w):  # 开始录制视频
        nonlocal writer, out_path
        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")    # 视频编码格式
            out_path = os.path.join(cfg["live_save_dir"], time.strftime("%Y%m%d_%H%M%S") + ".mp4")  # 视频保存路径
            writer = cv2.VideoWriter(out_path, fourcc, cfg["record_fps"], h_w)  # 创建视频写入对象
            print(f"开始录制: {out_path}")

    def stop_record():  # 停止录制视频
        nonlocal writer, out_path
        if writer is not None:
            writer.release()
            print(f"录制已保存: {out_path}")
            writer = None
            out_path = None

    # 预读一帧以获取尺寸
    ret, frame = cap.read() # ret 为是否成功读取帧，frame 为读取到的帧
    if not ret:
        print("无法读取摄像头帧")
        cap.release()
        return
    h, w = frame.shape[:2]
    if cfg["record"]:
        start_record((w, h))

    try:
        import PIL.Image as Image
        while True:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)    # 转换为 RGB 格式
            img = Image.fromarray(rgb)
            img_t = tfm(img).unsqueeze(0).to(device)    # 转换为模型输入格式
            with torch.no_grad():
                pred = model(img_t)
            boxes = decode_boxes(pred, cfg["S"], cfg["conf_thresh"], cfg["iou_thresh"]) 
            for (x1, y1, x2, y2), score in boxes:   # 遍历每个预测框
                x1p = int(x1 * w)
                y1p = int(y1 * h)
                x2p = int(x2 * w)
                y2p = int(y2 * h)
                cv2.rectangle(frame, (x1p, y1p), (x2p, y2p), (0, 0, 255), 2)
                label = f"{score:.2f}"
                ty = y1p - 12 if (y1p - 12) > 0 else (y1p + 2)
                tx = x1p + 2
                cv2.rectangle(frame, (tx - 1, ty - 14), (tx + 60, ty + 2), (0, 0, 0), -1)
                cv2.putText(frame, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("YOLOv1_QR Live", frame)
            if writer is not None:
                writer.write(frame)

            key = cv2.waitKey(1) & 0xFF # 等待用户按键，1ms 超时
            if key == ord('q'):
                break
            if key == ord('s'):
                snap = os.path.join(cfg["live_save_dir"], time.strftime("%Y%m%d_%H%M%S") + ".jpg")
                cv2.imwrite(snap, frame)
                print(f"已保存快照: {snap}")
            if key == ord('r'):
                if writer is None:
                    start_record((w, h))
                else:
                    stop_record()

            ret, frame = cap.read()
            if not ret:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        stop_record()
        try:
            import cv2
            cv2.destroyAllWindows()
        except Exception:
            pass

if __name__ == "__main__":
    main()
