# import torch
# print("PyTorch 版本:", torch.__version__)
# print("CUDA 是否可用:", torch.cuda.is_available())
# print("GPU 数量:", torch.cuda.device_count())

import os
import sys
from ultralytics import YOLO

# 类别名称（和你训练的完全对应）
class_names = [
    'Green Light', 'Red Light', 
    'Speed Limit 10', 'Speed Limit 100', 'Speed Limit 110', 
    'Speed Limit 120', 'Speed Limit 20', 'Speed Limit 30', 
    'Speed Limit 40', 'Speed Limit 50', 'Speed Limit 60', 
    'Speed Limit 70', 'Speed Limit 80', 'Speed Limit 90', 
    'Stop'
]

def main():
    # 模型路径
    weights = 'models/traffic_sign_detection/weights/best.pt'

    if not os.path.exists(weights):
        print("模型不存在，请先训练！")
        sys.exit(1)

    # 加载模型
    model = YOLO(weights)

    print("启动摄像头实时检测，按 q 退出")

    # 调用摄像头（0 是默认摄像头）
    # show=True 会自动弹出窗口画框
    results = model.predict(
        source=0,          # 摄像头
        show=True,          # 实时显示
        conf=0.3,           # 置信度阈值
        iou=0.45,
        stream=True         # 流式读取，不爆内存
    )

    # 遍历每一帧结果
    for r in results:
        # 打印当前帧检测到的东西
        boxes = r.boxes
        if len(boxes) == 0:
            continue

        print(f"检测到 {len(boxes)} 个标志：")
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            name = class_names[cls_id]
            print(f"  - {name}  {conf:.2f}")

if __name__ == '__main__':
    main()