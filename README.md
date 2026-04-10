# 交通标志识别项目

基于 YOLOv8 的交通标志检测系统，能够识别图像和视频中的交通标志并输出类别和位置。

## 项目结构

```
CV2/
├── car/                    # 数据集目录
│   ├── train/              # 训练集
│   │   ├── images/         # 训练图像
│   │   └── labels/         # 训练标注
│   ├── val/                # 验证集
│   │   ├── images/         # 验证图像
│   │   └── labels/         # 验证标注
│   ├── test/               # 测试集
│   │   ├── images/         # 测试图像
│   │   └── labels/         # 测试标注
│   └── data.yaml           # 数据配置文件
├── models\                 # 训练结果目录
│    ├── weights\
│    │   ├── best.pt      ← 最好的模型
│    │   └── last.pt      ← 最后一轮的模型
│    ├── results.csv      ← 每一轮的精度、loss 记录
│    ├── results.png      ← 训练曲线图表（精度变化图）
│    ├── labels.jpg       ← 数据集标签分布
│    ├── train_batch0.jpg      ← 训练集批次0的图片
│    ├── val_batch0_labels.jpg ← 验证集批次0的标注框
│    ├── cval_batch0_pred.jpg  ← 验证集批次0的预测框
│    ├── BoxF1_curve.png       ← Box F1 曲线
│    ├── BoxPR_curve.png       ← Box PR 曲线
│    ├── BoxP_curve.png        ← Box P 曲线
│    ├── BoxR_curve.png        ← Box R 曲线
│    ├── confusion_matrix.png  ← 混淆矩阵
│    ├── confusion_matrix_normalize.png  ← 混淆矩阵归一化版本
│    ├── args.yaml             ← 训练参数配置文件
│    └── 各种日志、配置文件...
├── runs/detect             # 推理结果保存目录
│    ├── val/                ←  运行 evaluate.py 评估模型 的保存结果
│    │   └── ...     
│    └── predict/            ←  运行 detect.py 检测图片 / 视频 的保存结果
├── ultralytics_config/     # Ultralytics 配置目录
│    └── Arial.ttf           ←  YOLO 画框、显示文字时用的字体文件
├── video.mp4               # 测试视频
├── visualize_labels.py     # 数据可视化脚本
├── train.py                # 模型训练脚本
├── evaluate.py             # 模型评估脚本
├── detect.py               # 推理脚本
└── README.md               # 项目说明
```

## 技术栈

- Python 3.8+
- PyTorch
- YOLOv8 (ultralytics)
- OpenCV
- Matplotlib
- Seaborn

## 数据集

使用 Traffic Sign Detection Dataset(https://www.kaggle.com/datasets/pkdarabi/cardetection/data)
包含 15 类交通标志：
- Green Light
- Red Light
- Speed Limit 10
- Speed Limit 100
- Speed Limit 110
- Speed Limit 120
- Speed Limit 20
- Speed Limit 30
- Speed Limit 40
- Speed Limit 50
- Speed Limit 60
- Speed Limit 70
- Speed Limit 80
- Speed Limit 90
- Stop

## 环境准备

### 1. 创建虚拟环境

```bash
# 使用 conda 创建虚拟环境
conda create -n pytorch_env python=3.10

# 激活虚拟环境
conda activate pytorch_env
```

### 2. 安装依赖

```bash
pip install torch torchvision opencv-python ultralytics matplotlib seaborn pandas
```

## 使用方法

### 1. 数据可视化

```bash
python visualize_labels.py
```
随机显示9张训练集图片及其标注框。

### 2. 模型训练

```bash
python train.py
```
- 使用 YOLOv8n 预训练模型
- 训练 100 轮
- 批次大小 16
- 图像尺寸 640x640
- 模型保存在 `models/weights/best.pt`

### 3. 模型评估

```bash
python evaluate.py
```
计算验证集上的 mAP50、mAP50-95 等指标，并生成混淆矩阵。

### 4. 模型推理

```bash
# 检测图片
python detect.py --source path/to/image.jpg

# 检测视频
python detect.py --source path/to/video.mp4

# 指定模型权重
python detect.py --source video.mp4 --weights models/weights/best.pt
```
检测结果保存在 `runs/detect/predict` 目录。

## 模型性能

**评估结果：**
- mAP50: 0.971
- mAP50-95: 0.836
- 精确率: 0.954
- 召回率: 0.929

**推理速度：**
- 每张图像: 0.3ms 预处理 + 2.4ms 推理 + 0.7ms 后处理
- 总时间: 约 3.4ms/张

**训练详情：**
- 总训练轮数: 64 (早停机制在第54轮停止)
- 训练时间: 2.022小时
- 最佳模型位置: `models/weights/best.pt`

**评估输出：**
- 评估结果保存到: `runs/detect/val6`
- 混淆矩阵保存到: `models/confusion_matrix.png`

详细的训练日志和性能指标可在 `models/results.csv` 文件中查看。

## 扩展建议

- 尝试使用更大的模型（如 YOLOv8s、YOLOv8m）以获得更高的精度
- 调整数据增强参数以提高模型泛化能力
- 导出模型为 ONNX 格式用于部署
- 部署到边缘设备（如 Raspberry Pi）

## 注意事项

- 首次运行时会自动下载 YOLOv8 预训练权重
- 训练过程可能需要数小时，取决于硬件性能
- 推理时可通过 `--conf` 参数调整置信度阈值