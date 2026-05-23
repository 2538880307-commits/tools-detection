# Tools Detection (工具检测)

基于 YOLOv11 的工具目标检测项目，涵盖数据集构建、预处理、增强、标注转换及模型推理的完整流程。

## 项目结构

```
tools_datesets 2/
├── README.md
├── data/                          # 数据集
│   ├── images/
│   │   ├── train/                 # 训练集图片
│   │   └── val/                   # 验证集图片
│   ├── labels/
│   │   ├── train/                 # 训练集标签 (YOLO格式)
│   │   ├── val/                   # 验证集标签
│   │   └── train/classes.txt      # 类别名称列表
│   └── augmented/                 # 数据增强输出
│       ├── images/train/
│       └── labels/train/
├── scripts/                       # 脚本工具
│   ├── 划分数据集.py              # 训练集/验证集划分
│   ├── 数据集扩充.py              # 数据增强 (albumentations)
│   ├── convert_labels.py          # 新旧类别ID映射转换
│   ├── check_labels.py            # 标签可视化检查
│   ├── 推理.py                    # 图片推理
│   └── 视频推理.py                # 视频推理
├── examples/                      # 测试样例
│   ├── 1.jpg
│   └── 2.jpg
├── assets/                        # 静态资源 (推理视频等)
├── output/                        # 脚本输出目录
├── 模型/                          # 训练好的模型权重
│   └── tools_train2/weights/
│       └── best_tools.pt
├── archive/                       # 历史数据归档
│   ├── backup/                    # 原始备份数据
│   └── raw_new/                   # 新增原始数据
└── docs/                          # 项目文档
    └── 工具说明.docx
```

## 环境要求

- Python 3.8+
- PyTorch (CUDA 可选)

### 依赖安装

```bash
pip install ultralytics opencv-python albumentations tqdm
```

## 检测类别

| ID | 名称 |
|----|------|
| 0 | 活口扳手 |
| 1 | 示波器 |
| 2 | 油壶 |
| 3 | 铲子 |
| 4 | 塞尺 |
| 5 | 手摇把 |
| 6 | 加封钳子 |
| 7 | 医用钳 |
| 8 | 转辙机钥匙 |
| 9 | 插片 |
| 10 | 扭力扳手 |
| 11 | 扭力扳手盒 |
| 12 | 测距仪 |
| 13 | 手电筒 |
| 14 | 两用扳手 |
| 15 | 锤子 |
| 16 | 尖嘴钳 |
| 17 | 套筒 |
| 18 | 卷尺 |
| 19 | 老虎钳 |
| 20 | 螺丝刀 |
| 21 | 斜口钳 |
| 22 | 禁动牌 |
| 23 | 胶带 |
| 24 | 笔 |

## 使用说明

### 1. 划分数据集

将原始图片和标签按类别均衡地划分到训练集和验证集：

```bash
python scripts/划分数据集.py
```

### 2. 数据增强

对训练集进行在线增强（翻转、亮度对比度、旋转缩放、模糊等），默认每张图生成 5 个变体：

```bash
python scripts/数据集扩充.py
```

增强结果输出到 `data/augmented/` 目录。

### 3. 标签转换

当新旧类别体系不兼容时，通过映射字典自动转换标签文件中的类别 ID：

```bash
python scripts/convert_labels.py
```

### 4. 标签可视化

将 YOLO 格式的标签绘制到对应图片上，用于人工校验标注质量：

```bash
python scripts/check_labels.py
```

可视化结果输出到 `output/check_labels/` 目录。

### 5. 图片推理

```bash
python scripts/推理.py
```

### 6. 视频推理

```bash
python scripts/视频推理.py
```

## 模型训练

使用 Ultralytics YOLO 框架进行训练：

```python
from ultralytics import YOLO
model = YOLO("yolo11n.pt")
model.train(
    data="data/dataset.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    name="tools_train"
)
```

## 数据集格式

标签采用 YOLO 格式，每张图片对应一个同名的 `.txt` 文件：

```
<class_id> <x_center> <y_center> <width> <height>
```

所有坐标值为归一化到 `[0, 1]` 区间的浮点数。

`classes.txt` 每行一个类别名称，行号即为类别 ID。