import warnings
from pathlib import Path
warnings.filterwarnings('ignore')
from ultralytics import YOLO

# 改进实验组（第 8 节）：与基线 train.py 完全一致，仅将 close_mosaic 由 0 改为 10
# （最后 10 个 epoch 关闭 mosaic 增强，让模型在接近真实分布的图像上精调框回归）。
# 产物目录独立命名为 YOLOv5_cm10，避免覆盖基线 runs/train/YOLOv5。
#
# 断点续训：若存在上一次保存的 weights/last.pt，则自动从断点恢复
# （resume 会沿用 checkpoint 中保存的全部训练参数，包括 epochs/close_mosaic）。
if __name__ == '__main__':
    last_pt = Path('runs/train/YOLOv5_cm10/weights/last.pt')

    if last_pt.exists():
        print(f"[resume] 检测到 {last_pt}，从断点继续训练 ...", flush=True)
        model = YOLO(str(last_pt))
        model.train(resume=True)
    else:
        model = YOLO('ultralytics/cfg/models/v5/yolov5.yaml')
        model.train(data='../num1to6dataset/data.yaml',
                    cache=False,
                    imgsz=640,
                    epochs=100,
                    batch=4,
                    close_mosaic=10,                     # 唯一改动：基线为 0（全程 mosaic）
                    workers=0,
                    optimizer='SGD',
                    project='runs/train',
                    name='YOLOv5_cm10',
                    )
