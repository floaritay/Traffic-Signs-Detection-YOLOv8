import os
import sys

# 设置 Ultralytics 配置目录到当前项目
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ['YOLO_CONFIG_DIR'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ultralytics_config')

# 创建配置目录
os.makedirs('ultralytics_config', exist_ok=True)

from ultralytics import YOLO

if __name__ == '__main__':
    # 创建模型保存目录
    os.makedirs('models', exist_ok=True)

    # 加载 YOLOv8 预训练模型
    model = YOLO('yolov8n.pt')

    # 训练参数配置
    train_config = {
        'data': 'car/data.yaml',  # 数据配置文件路径
        'epochs': 100,             # 训练轮数
        'imgsz': 640,              # 图像尺寸
        'batch': 8,               # 批次大小
        'name': 'traffic_sign_detection',  # 训练任务名称
        'save_dir': 'models',      # 模型保存目录
        'patience': 10,            # 早停耐心值
        'device': 'cuda',           # 使用显卡
        'workers': 0                # 工作线程数，0 表示不使用多线程加载
    }

    print("开始训练模型...")
    print(f"使用设备: {train_config['device']}")
    print(f"训练轮数: {train_config['epochs']}")
    print(f"批次大小: {train_config['batch']}")
    print(f"图像尺寸: {train_config['imgsz']}")

    # 执行训练
    results = model.train(**train_config)

    print("训练完成！")
    print(f"最佳模型权重保存在: models/weights/best.pt")