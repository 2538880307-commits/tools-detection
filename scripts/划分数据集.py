import os
import random
import shutil
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

# ========= 参数 =========
train_img_dir = os.path.join(PROJECT_DIR, 'data', 'images', 'train')
train_label_dir = os.path.join(PROJECT_DIR, 'data', 'labels', 'train')

val_img_dir = os.path.join(PROJECT_DIR, 'data', 'images', 'val')
val_label_dir = os.path.join(PROJECT_DIR, 'data', 'labels', 'val')

split_ratio = 0.3
seed = 42
# =======================

random.seed(seed)

# ---------- 0. 清空旧 val ----------
def clear_folder(folder):
    if os.path.exists(folder):
        for f in os.listdir(folder):
            path = os.path.join(folder, f)
            if os.path.isfile(path):
                os.remove(path)

clear_folder(val_img_dir)
clear_folder(val_label_dir)

os.makedirs(val_img_dir, exist_ok=True)
os.makedirs(val_label_dir, exist_ok=True)

# ---------- 1. 获取所有 train 图片 ----------
image_files = [f for f in os.listdir(train_img_dir)
               if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))]

# ---------- 2. 读取每张图的类别 ----------
img_classes = {}

for img in image_files:
    label_path = os.path.join(train_label_dir, os.path.splitext(img)[0] + ".txt")

    classes = set()
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f:
                cls = int(line.strip().split()[0])
                classes.add(cls)

    img_classes[img] = classes

# ---------- 3. 按类别组合分组 ----------
grouped = defaultdict(list)

for img, cls_set in img_classes.items():
    key = tuple(sorted(list(cls_set)))  # 多标签组合
    grouped[key].append(img)

# ---------- 4. 分层抽样 ----------
val_files = []

for group, imgs in grouped.items():
    random.shuffle(imgs)

    # 小样本保护（关键！）
    if len(imgs) == 1:
        continue

    val_count = max(1, int(len(imgs) * split_ratio))
    val_files.extend(imgs[:val_count])

print(f"train总数: {len(image_files)}")
print(f"划分到val: {len(val_files)}")

# ---------- 5. 移动文件 ----------
for img_name in val_files:
    src_img = os.path.join(train_img_dir, img_name)
    dst_img = os.path.join(val_img_dir, img_name)

    label_name = os.path.splitext(img_name)[0] + ".txt"
    src_label = os.path.join(train_label_dir, label_name)
    dst_label = os.path.join(val_label_dir, label_name)

    # 移动
    shutil.move(src_img, dst_img)

    if os.path.exists(src_label):
        shutil.move(src_label, dst_label)

print("✅ 按类别均衡划分（从train→val）完成！")