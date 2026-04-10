import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# 设置 Ultralytics 配置目录
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ['YOLO_CONFIG_DIR'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ultralytics_config')

from ultralytics import YOLO

if __name__ == '__main__':
    # 加载训练好的模型
    model_path = 'models/weights/best.pt'
    if not os.path.exists(model_path):
        print(f"错误: 模型文件 {model_path} 不存在，请先训练模型。")
        sys.exit(1)

    model = YOLO(model_path)

    # 评估模型
    print("开始评估模型...")
    eval_results = model.val(data='car/data.yaml',workers=0)

    # 打印评估指标
    print("\n=== 模型评估结果 ===")
    print(f"mAP50: {eval_results.box.map:.4f}")       # 目标检测综合精度（50% 置信度）
    print(f"mAP50-95: {eval_results.box.map50:.4f}")  # 多阈值综合精度（50% 置信度，95% 置信度）
    print(f"平均精确率: {eval_results.box.mp:.4f}") # 目标检测精确率（预测的东西有多少是对的）
    print(f"平均召回率: {eval_results.box.mr:.4f}")    # 目标检测召回率（真实目标有多少被预测）

    # 类别名称
    class_names = ['Green Light', 'Red Light', 'Speed Limit 10', 'Speed Limit 100', 'Speed Limit 110', 
                'Speed Limit 120', 'Speed Limit 20', 'Speed Limit 30', 'Speed Limit 40', 'Speed Limit 50', 
                'Speed Limit 60', 'Speed Limit 70', 'Speed Limit 80', 'Speed Limit 90', 'Stop']

    # 绘制混淆矩阵（如果有数据）
    if hasattr(eval_results, 'confusion_matrix') and eval_results.confusion_matrix is not None:
        cm = eval_results.confusion_matrix.matrix
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='g', cmap='Blues', 
                    xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('models/confusion_matrix.png')
        print("混淆矩阵已保存到: models/confusion_matrix.png")
    else:
        print("无法生成混淆矩阵，可能是因为评估数据不足。")

    print("\n评估完成！")