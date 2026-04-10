import os
import random
import cv2
import matplotlib.pyplot as plt

# 数据集路径
data_dir = 'car'
train_images_dir = os.path.join(data_dir, 'train', 'images')
train_labels_dir = os.path.join(data_dir, 'train', 'labels')

# 类别名称
class_names = ['Green Light', 'Red Light', 'Speed Limit 10', 'Speed Limit 100', 'Speed Limit 110', 
               'Speed Limit 120', 'Speed Limit 20', 'Speed Limit 30', 'Speed Limit 40', 'Speed Limit 50', 
               'Speed Limit 60', 'Speed Limit 70', 'Speed Limit 80', 'Speed Limit 90', 'Stop']

# 获取所有图片文件
image_files = [f for f in os.listdir(train_images_dir) if f.endswith('.jpg')]

# 随机选择9张图片
selected_images = random.sample(image_files, 9)

# 创建3x3的子图
fig, axes = plt.subplots(3, 3, figsize=(15, 15))
fig.tight_layout()

for i, ax in enumerate(axes.flat):
    if i < len(selected_images):
        # 图片路径
        img_name = selected_images[i]
        img_path = os.path.join(train_images_dir, img_name)
        
        # 标签路径
        label_name = os.path.splitext(img_name)[0] + '.txt'
        label_path = os.path.join(train_labels_dir, label_name)
        
        # 读取图片
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        height, width = img.shape[:2]
        
        # 绘制边界框
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    class_id = int(parts[0])
                    x_center = float(parts[1]) * width
                    y_center = float(parts[2]) * height
                    bbox_width = float(parts[3]) * width
                    bbox_height = float(parts[4]) * height
                    
                    # 计算边界框坐标
                    x1 = int(x_center - bbox_width / 2)
                    y1 = int(y_center - bbox_height / 2)
                    x2 = int(x_center + bbox_width / 2)
                    y2 = int(y_center + bbox_height / 2)
                    
                    # 绘制边界框和类别标签
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(img, class_names[class_id], (x1, y1 - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        # 显示图片
        ax.imshow(img)
        ax.set_title(img_name)
        ax.axis('off')
    else:
        ax.axis('off')

plt.show()