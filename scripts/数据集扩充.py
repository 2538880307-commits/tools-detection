import os
import cv2
from tqdm import tqdm
import albumentations as A

# 路径配置
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

img_dir = os.path.join(PROJECT_DIR, 'data', 'images', 'train')
label_dir = os.path.join(PROJECT_DIR, 'data', 'labels', 'train')

save_img_dir = os.path.join(PROJECT_DIR, 'data', 'augmented', 'images', 'train')
save_label_dir = os.path.join(PROJECT_DIR, 'data', 'augmented', 'labels', 'train')

os.makedirs(save_img_dir, exist_ok=True)
os.makedirs(save_label_dir, exist_ok=True)

# 增强策略
transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.HueSaturationValue(p=0.5),
    A.ShiftScaleRotate(
        shift_limit=0.2,
        scale_limit=0.5,
        rotate_limit=10,
        border_mode=cv2.BORDER_REPLICATE, # 🔥 优化：使用反射边缘，避免生硬黑边
        p=0.8
    ),
    A.MotionBlur(p=0.2),
    A.GaussianBlur(p=0.2),
],
bbox_params=A.BboxParams(
    format='yolo',
    label_fields=['class_labels'],
    min_visibility=0.3   # 🔥 防止无效框
))

# 每张图增强次数
augment_times = 5

for img_name in tqdm(os.listdir(img_dir)):
    if not img_name.endswith(('.jpg', '.png', '.jpeg')):
        continue

    # 🔥 修复：安全分离文件名和后缀
    base_name, ext = os.path.splitext(img_name)
    
    img_path = os.path.join(img_dir, img_name)
    label_path = os.path.join(label_dir, f"{base_name}.txt")

    image = cv2.imread(img_path)
    if image is None:
        print(f"警告: 无法读取图片 {img_path}")
        continue

    # 读取标签
    bboxes = []
    class_labels = []

    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f.readlines():
                # 容错：跳过空行
                if not line.strip():
                    continue
                cls, x, y, w, h = map(float, line.strip().split())
                bboxes.append([x, y, w, h])
                class_labels.append(int(cls))

    # 保存原图和对应的标签
    cv2.imwrite(os.path.join(save_img_dir, img_name), image)
    with open(os.path.join(save_label_dir, f"{base_name}.txt"), 'w') as f:
        for i, box in enumerate(bboxes):
            f.write(f"{class_labels[i]} {' '.join(map(str, box))}\n")

    # 如果原图没有框（负样本），跳过增强，或者按需直接复制原图
    if len(bboxes) == 0:
        continue

    # 开始增强
    for i in range(augment_times):
        try:
            augmented = transform(image=image, bboxes=bboxes, class_labels=class_labels)
            aug_img = augmented['image']
            aug_bboxes = augmented['bboxes']
            aug_labels = augmented['class_labels']

            new_name = f"{base_name}_aug{i}{ext}"

            # 保存增强图片
            cv2.imwrite(os.path.join(save_img_dir, new_name), aug_img)

            # 保存增强标签
            with open(os.path.join(save_label_dir, f"{base_name}_aug{i}.txt"), 'w') as f:
                for j, box in enumerate(aug_bboxes):
                    f.write(f"{aug_labels[j]} {' '.join(map(str, box))}\n")
                    
        except Exception as e:
            print(f"处理 {img_name} 第 {i} 次增强时出错: {e}")