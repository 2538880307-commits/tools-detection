import cv2
import os
from ultralytics import YOLO

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

model = YOLO(os.path.join(PROJECT_DIR, '模型', 'tools_train2', 'weights', 'best_tools.pt'))

cap = cv2.VideoCapture(os.path.join(PROJECT_DIR, 'assets', 'tools.mp4'))

# 👉 设置窗口可调整大小
cv2.namedWindow("YOLO Detection", cv2.WINDOW_NORMAL)

# 👉 设置窗口大小（宽，高）
cv2.resizeWindow("YOLO Detection", 800, 500)  # 你可以改成 640x480

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 推理
    results = model(frame, conf=0.5)

    # 绘制结果
    annotated_frame = results[0].plot()

    # 👉 显示
    cv2.imshow("YOLO Detection", annotated_frame)

    # 👉 按 q 退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()