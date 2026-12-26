import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

# 改进组推理：使用 YOLOv5_cm10 最佳权重，预测结果输出到 detect_cm10，
# save_txt 导出 5 列 YOLO 标签供 evaluate_localization.py 计算定位误差。
if __name__ == '__main__':
    model = YOLO('runs/train/YOLOv5_cm10/weights/best.pt')
    model.predict(source='../num1to6dataset/images/test',
                  imgsz=640,
                  project='runs/detect',
                  name='detect_cm10',
                  save=True,
                  save_txt=True,
                  )
