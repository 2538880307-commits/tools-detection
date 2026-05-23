import cv2
import os

def draw_yolo_boxes(image_path, label_path, output_path, class_names=None):
    """
    读取图片和YOLO格式标签，画出边界框并保存
    """
    # 1. 读取图片
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ 无法读取图片: {image_path}")
        return

    # 获取图片的真实宽高
    img_height, img_width = img.shape[:2]

    # 2. 检查标签文件是否存在
    if not os.path.exists(label_path):
        print(f"⚠️ 找不到对应的标签文件: {label_path}")
        return

    # 3. 读取标签文件并画框
    with open(label_path, 'r') as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        
        # YOLO 格式: class_id x_center y_center width height (均为 0~1 的比例值)
        class_id = int(parts[0])
        x_center = float(parts[1])
        y_center = float(parts[2])
        w_norm = float(parts[3])
        h_norm = float(parts[4])

        # 4. 将归一化比例还原为真实的像素坐标
        # 计算像素级别的宽高
        w_pixel = int(w_norm * img_width)
        h_pixel = int(h_norm * img_height)
        
        # 计算左上角和右下角的坐标
        x_min = int((x_center * img_width) - (w_pixel / 2))
        y_min = int((y_center * img_height) - (h_pixel / 2))
        x_max = int((x_center * img_width) + (w_pixel / 2))
        y_max = int((y_center * img_height) + (h_pixel / 2))

        # 5. 在图片上画框
        # 画矩形框 (图片, 左上角, 右下角, 颜色B,G,R, 线条粗细)
        cv2.rectangle(img, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

        # 6. 添加类别文本 (可选)
        label_text = str(class_id)
        if class_names and class_id in class_names:
            label_text = f"{class_names[class_id]}"
            
        cv2.putText(img, label_text, (x_min, y_min - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # 7. 保存画好框的图片
    cv2.imwrite(output_path, img)
    print(f"✅ 已保存可视化结果至: {output_path}")


def load_classes(classes_path):
    try:
        with open(classes_path, 'r', encoding='utf-8') as f:
            names = [line.strip() for line in f if line.strip()]
        return {i: name for i, name in enumerate(names)}
    except UnicodeDecodeError:
        with open(classes_path, 'r', encoding='gbk') as f:
            names = [line.strip() for line in f if line.strip()]
        return {i: name for i, name in enumerate(names)}


def batch_process():
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

    # ================= 配置区域 =================
    images_dir = os.path.join(PROJECT_DIR, 'data', 'images', 'train')
    labels_dir = os.path.join(PROJECT_DIR, 'data', 'labels', 'train')
    output_dir = os.path.join(PROJECT_DIR, 'output', 'check_labels')
    # ============================================

    classes_path = os.path.join(labels_dir, 'classes.txt')
    class_names = load_classes(classes_path) if os.path.exists(classes_path) else None

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for img_name in os.listdir(images_dir):
        if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        image_path = os.path.join(images_dir, img_name)
        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = os.path.join(labels_dir, label_name)

        output_path = os.path.join(output_dir, img_name)

        draw_yolo_boxes(image_path, label_path, output_path, class_names=class_names)

if __name__ == "__main__":
    batch_process()