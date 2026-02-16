import os
import json
from PIL import Image

# =======================
# 配置
# =======================
labelme_folder = r"D:\桌面\数据集\无阴影训练\数据集\labels_iscrowd0"   # LabelMe json 文件夹
images_folder  = r"D:\桌面\数据集\无阴影训练\数据集\images_new"    # 对应图像文件夹
labels_folder  = r"D:\桌面\数据集\无阴影训练\数据集\yolo_labels"    # 输出 YOLO 分割标签文件夹

# 类别映射 (和 data.yaml 保持一致)
label_map = {
    "corn": 0,
    "gramineous_weeds": 1,
    "broadleaf_weeds": 2,
}

# 创建输出文件夹
os.makedirs(labels_folder, exist_ok=True)

# =======================
# 转换函数
# =======================
def convert_labelme_to_yolo(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 获取图片尺寸
    image_path = os.path.join(images_folder, data["imagePath"])
    if not os.path.exists(image_path):
        print(f"⚠️ 图像 {image_path} 不存在，跳过")
        return
    img = Image.open(image_path)
    w, h = img.size

    yolo_lines = []
    for shape in data["shapes"]:
        label = shape["label"]
        if label not in label_map:
            print(f"⚠️ 未知标签 {label}, 跳过")
            continue
        cls_id = label_map[label]

        # 多边形点坐标归一化
        points = shape["points"]
        polygon = []
        for (x, y) in points:
            polygon.append(x / w)
            polygon.append(y / h)

        # 生成一行 YOLO 分割格式
        line = f"{cls_id} " + " ".join([f"{p:.6f}" for p in polygon])
        yolo_lines.append(line)

    # 保存为 txt
    txt_name = os.path.splitext(os.path.basename(json_path))[0] + ".txt"
    txt_path = os.path.join(labels_folder, txt_name)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(yolo_lines))

    print(f"✅ 已保存: {txt_path}")


# =======================
# 批量转换
# =======================
for file in os.listdir(labelme_folder):
    if file.endswith(".json"):
        json_path = os.path.join(labelme_folder, file)
        convert_labelme_to_yolo(json_path)
