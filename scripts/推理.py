from ultralytics import YOLO
import cv2
import os

def run_inference():
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

    model_path = os.path.join(PROJECT_DIR, '模型', 'tools_train2', 'weights', 'best_tools.pt')
    model = YOLO(model_path)

    source = os.path.join(PROJECT_DIR, 'examples', '2.jpg')

    # 3. 执行推理
    print(f"正在使用模型 {model_path} 对 {source} 进行推理...")
    results = model.predict(
        source=source,
        conf=0.4,      # 置信度阈值：低于 0.25 的预测框将被过滤
        iou=0.45,       # NMS 交并比阈值：用于去除重复的预测框
        save=True,      # 是否将画好框的图片保存下来（默认保存在 runs/detect/predict 目录下）
        save_txt=False, # 是否保存预测的 txt 标签文件
        show=False,     # 是否在屏幕上实时弹窗显示推理结果
        device='cpu'      # 使用 GPU(0) 还是 CPU('cpu') 进行推理
    )

    # 4. 解析推理结果（提取坐标用于下游的工程逻辑）
    print("\n--- 详细检测结果解析 ---")
    for result in results:
        # 获取当前处理的图片路径
        img_path = result.path
        print(f"\n处理图片: {os.path.basename(img_path)}")
        
        # 获取图片的原始宽高
        orig_shape = result.orig_shape 
        print(f"图片尺寸: {orig_shape[0]}x{orig_shape[1]}")

        # 获取所有的检测框对象
        boxes = result.boxes
        
        if len(boxes) == 0:
            print("  未检测到任何目标。")
            continue

        # 遍历这张图片里的每一个检测框
        for box in boxes:
            # 提取边界框坐标 (x_min, y_min, x_max, y_max)
            xyxy = box.xyxy[0].cpu().numpy() 
            
            # 提取置信度
            conf = box.conf[0].cpu().numpy()
            
            # 提取类别索引，并转换为具体的类别名称
            cls_id = int(box.cls[0].cpu().numpy())
            cls_name = model.names[cls_id]
            
            print(f"  发现目标: [{cls_name}] | 置信度: {conf:.3f} | 坐标: x1={xyxy[0]:.1f}, y1={xyxy[1]:.1f}, x2={xyxy[2]:.1f}, y2={xyxy[3]:.1f}")

if __name__ == '__main__':
    run_inference()