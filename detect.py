import os
import sys
import argparse

# 设置 Ultralytics 配置目录
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ['YOLO_CONFIG_DIR'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ultralytics_config')

from ultralytics import YOLO

def parse_args(): # 解析命令行参数
    parser = argparse.ArgumentParser(description='YOLOv8 交通标志检测推理脚本')
    parser.add_argument('--source', type=str, required=True, help='输入源：图片路径或视频路径')  # 输入（必填）
    parser.add_argument('--weights', type=str, default='models/weights/best.pt', 
                        help='模型权重路径')
    parser.add_argument('--conf', type=float, default=0.25, help='置信度阈值')
    parser.add_argument('--iou', type=float, default=0.45, help='IoU 阈值')
    parser.add_argument('--save', action='store_true', default=True, help='保存检测结果')
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 检查源文件是否存在
    if not os.path.exists(args.source):
        print(f"错误: 输入源 {args.source} 不存在。")
        sys.exit(1)
    
    # 检查模型文件是否存在
    if not os.path.exists(args.weights):
        print(f"错误: 模型文件 {args.weights} 不存在，请先训练模型。")
        sys.exit(1)
    
    # 加载模型
    model = YOLO(args.weights)
    
    # 执行推理
    print(f"开始检测 {args.source}...")
    results = model.predict(
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        save=args.save,
        show=False  # 不显示实时窗口
    )
    
    # 打印检测结果
    print("\n=== 检测结果 ===")
    for i, result in enumerate(results):
        print(f"检测目标数量: {len(result.boxes)}")
        for box in result.boxes:
            class_id = int(box.cls[0])      # 类别ID
            confidence = float(box.conf[0]) # 置信度
            bbox = box.xyxy[0].tolist()     # 边界框坐标
            # 类别名称
            class_names = ['Green Light', 'Red Light', 'Speed Limit 10', 'Speed Limit 100', 'Speed Limit 110', 
                          'Speed Limit 120', 'Speed Limit 20', 'Speed Limit 30', 'Speed Limit 40', 'Speed Limit 50', 
                          'Speed Limit 60', 'Speed Limit 70', 'Speed Limit 80', 'Speed Limit 90', 'Stop']
            class_name = class_names[class_id] if class_id < len(class_names) else f'Class {class_id}'  # 编号 → 类别名
            print(f"  - {class_name}: 置信度={confidence:.2f}, 边界框={[int(coord) for coord in bbox]}")
    
    if args.save:
        save_dir = 'runs/detect/predict'
        if os.path.exists(save_dir):
            print(f"\n检测结果已保存到: {save_dir}")
        else:
            print("\n检测结果已保存（路径可能因 Ultralytics 版本而异）")
    
    print("\n推理完成！")

if __name__ == '__main__':
    main()