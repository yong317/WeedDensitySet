import os
import json
from tqdm import tqdm

# === 输入输出路径 ===
input_dir = r"D:\桌面\数据集\语义分割\labels"  # 原始 label 路径
output_0 = r"D:\桌面\数据集\语义分割\labels_iscrowd0"
output_1 = r"D:\桌面\数据集\语义分割\labels_iscrowd1"

os.makedirs(output_0, exist_ok=True)
os.makedirs(output_1, exist_ok=True)

# === 遍历所有 JSON 文件 ===
for filename in tqdm(os.listdir(input_dir)):
    if not filename.endswith(".json"):
        continue

    file_path = os.path.join(input_dir, filename)
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"❌ 文件 {filename} 读取失败：{e}")
        continue

    shapes = data.get("shapes", [])

    # === 关键修改：直接判断是否为空文件 ===
    if len(shapes) == 0:
        # 空文件：只在 iscrowd1 组生成，iscrowd0 组不生成
        data_1 = data.copy()
        data_1["shapes"] = []  # 保持空列表
        with open(os.path.join(output_1, filename), "w", encoding="utf-8") as f:
            json.dump(data_1, f, ensure_ascii=False, indent=2)
        continue

    # === 非空文件：分类逻辑 ===
    shapes_0, shapes_1 = [], []

    for shape in shapes:
        desc = shape.get("description", "")
        label = shape.get("label", "")
        size_value = 0  # 默认归类为 0

        if isinstance(desc, str) and desc.startswith("size="):
            try:
                size_value = int(desc.split("=")[1])
            except:
                size_value = 0

        # === 关键修改：corn标签或size=1,2,3的都分到iscrowd1 ===
        if label == "corn" or size_value in [1, 2, 3]:
            shapes_1.append(shape)
        else:
            shapes_0.append(shape)

    # === 生成两个版本 ===
    # iscrowd0 组：只包含非corn且size=0的标注
    if shapes_0:  # 只有非空时才生成
        data_0 = data.copy()
        data_0["shapes"] = shapes_0
        with open(os.path.join(output_0, filename), "w", encoding="utf-8") as f:
            json.dump(data_0, f, ensure_ascii=False, indent=2)

    # iscrowd1 组：包含corn标签、size=1,2,3的标注
    data_1 = data.copy()
    data_1["shapes"] = shapes_1
    with open(os.path.join(output_1, filename), "w", encoding="utf-8") as f:
        json.dump(data_1, f, ensure_ascii=False, indent=2)

print("✅ 分类完成！")
print(f"iscrowd=0 文件保存在：{output_0}（只包含非corn且size=0的标注）")
print(f"iscrowd=1 文件保存在：{output_1}（包含corn标签、size=1,2,3的标注 + 所有空文件）")