import os
import json
import base64
from PIL import Image
import numpy as np
from tqdm import tqdm


def convert_to_labelme_format(original_json_path, image_path, output_dir):
    """
    将原始JSON格式转换为labelme格式

    参数:
        original_json_path: 原始JSON文件路径
        image_path: 对应的图像文件路径
        output_dir: 输出目录
    """
    try:
        # 读取原始JSON文件
        with open(original_json_path, "r", encoding="utf-8") as f:
            original_data = json.load(f)
    except Exception as e:
        print(f"❌ 读取原始JSON文件失败 {original_json_path}: {e}")
        return False

    # 读取图像信息
    try:
        with Image.open(image_path) as img:
            image_width, image_height = img.size

            # 将图像转换为base64编码
            with open(image_path, "rb") as img_file:
                image_data = base64.b64encode(img_file.read()).decode('utf-8')
    except Exception as e:
        print(f"❌ 读取图像文件失败 {image_path}: {e}")
        return False

    # 构建labelme格式的数据
    labelme_data = {
        "version": "5.1.1",
        "flags": {},
        "shapes": [],
        "imagePath": os.path.basename(image_path),
        "imageData": image_data,
        "imageHeight": image_height,
        "imageWidth": image_width
    }

    # 转换shapes数据
    for shape in original_data.get("shapes", []):
        labelme_shape = {
            "label": shape.get("label", ""),
            "points": shape.get("points", []),
            "group_id": shape.get("group_id"),
            "description": shape.get("description", ""),
            "difficult": shape.get("difficult", False),
            "shape_type": shape.get("shape_type", "polygon"),
            "flags": shape.get("flags", {}),
            "attributes": shape.get("attributes", {})
        }

        # 移除空值字段
        labelme_shape = {k: v for k, v in labelme_shape.items() if v is not None and v != ""}

        labelme_data["shapes"].append(labelme_shape)

    # 保存labelme格式的JSON文件
    output_filename = os.path.basename(original_json_path)
    output_path = os.path.join(output_dir, output_filename)

    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(labelme_data, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        print(f"❌ 保存labelme格式文件失败 {output_path}: {e}")
        return False


def batch_convert_to_labelme(original_json_dir, image_dir, output_dir):
    """
    批量转换所有JSON文件为labelme格式
    """
    os.makedirs(output_dir, exist_ok=True)

    json_files = [f for f in os.listdir(original_json_dir) if f.endswith('.json')]

    print("🔄 开始转换为labelme格式...")

    success_count = 0
    for filename in tqdm(json_files, desc="转换文件"):
        original_json_path = os.path.join(original_json_dir, filename)

        # 构建对应的图像文件路径
        image_filename = filename.replace('.json', '.jpg')  # 根据实际情况调整扩展名
        image_path = os.path.join(image_dir, image_filename)

        # 如果jpg不存在，尝试png
        if not os.path.exists(image_path):
            image_filename = filename.replace('.json', '.png')
            image_path = os.path.join(image_dir, image_filename)

        if not os.path.exists(image_path):
            print(f"⚠️ 未找到对应的图像文件: {image_filename}")
            continue

        if convert_to_labelme_format(original_json_path, image_path, output_dir):
            success_count += 1

    print(f"\n✅ 转换完成!")
    print(f"📁 总文件数: {len(json_files)}")
    print(f"✅ 成功转换: {success_count}")
    print(f"📂 输出目录: {output_dir}")


# 如果不希望包含imageData（文件会小很多），使用这个版本：
def convert_to_labelme_format_no_imagedata(original_json_path, image_path, output_dir):
    """
    转换为labelme格式，但不包含imageData（文件更小）
    """
    try:
        with open(original_json_path, "r", encoding="utf-8") as f:
            original_data = json.load(f)
    except Exception as e:
        print(f"❌ 读取原始JSON文件失败 {original_json_path}: {e}")
        return False

    # 读取图像尺寸
    try:
        with Image.open(image_path) as img:
            image_width, image_height = img.size
    except Exception as e:
        print(f"❌ 读取图像文件失败 {image_path}: {e}")
        return False

    # 构建labelme格式的数据（不包含imageData）
    labelme_data = {
        "version": "5.1.1",
        "flags": {},
        "shapes": [],
        "imagePath": os.path.basename(image_path),
        "imageHeight": image_height,
        "imageWidth": image_width
    }

    # 转换shapes数据
    for shape in original_data.get("shapes", []):
        labelme_shape = {
            "label": shape.get("label", ""),
            "points": shape.get("points", []),
            "group_id": shape.get("group_id"),
            "description": shape.get("description", ""),
            "difficult": shape.get("difficult", False),
            "shape_type": shape.get("shape_type", "polygon"),
            "flags": shape.get("flags", {}),
            "attributes": shape.get("attributes", {})
        }

        # 清理空值字段
        labelme_shape = {k: v for k, v in labelme_shape.items() if v is not None and v != ""}

        labelme_data["shapes"].append(labelme_shape)

    # 保存文件
    output_filename = os.path.basename(original_json_path)
    output_path = os.path.join(output_dir, output_filename)

    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(labelme_data, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        print(f"❌ 保存labelme格式文件失败 {output_path}: {e}")
        return False


def batch_convert_no_imagedata(original_json_dir, image_dir, output_dir):
    """
    批量转换（不包含imageData）
    """
    os.makedirs(output_dir, exist_ok=True)

    json_files = [f for f in os.listdir(original_json_dir) if f.endswith('.json')]

    print("🔄 开始转换为labelme格式（不包含imageData）...")

    success_count = 0
    for filename in tqdm(json_files, desc="转换文件"):
        original_json_path = os.path.join(original_json_dir, filename)

        # 构建对应的图像文件路径
        image_filename = filename.replace('.json', '.jpg')
        image_path = os.path.join(image_dir, image_filename)

        if not os.path.exists(image_path):
            image_filename = filename.replace('.json', '.png')
            image_path = os.path.join(image_dir, image_filename)

        if not os.path.exists(image_path):
            print(f"⚠️ 未找到对应的图像文件: {image_filename}")
            continue

        if convert_to_labelme_format_no_imagedata(original_json_path, image_path, output_dir):
            success_count += 1

    print(f"\n✅ 转换完成!")
    print(f"📁 总文件数: {len(json_files)}")
    print(f"✅ 成功转换: {success_count}")


# 验证labelme格式的完整性
def validate_labelme_format(json_path):
    """
    验证JSON文件是否符合labelme格式
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        required_fields = ["version", "flags", "shapes", "imagePath", "imageHeight", "imageWidth"]

        for field in required_fields:
            if field not in data:
                print(f"❌ 缺少必要字段: {field}")
                return False

        print(f"✅ {os.path.basename(json_path)} 格式验证通过")
        return True

    except Exception as e:
        print(f"❌ 验证失败 {json_path}: {e}")
        return False


# 使用示例
if __name__ == "__main__":
    # === 配置路径 ===
    original_json_dir = r"D:\桌面\数据集\语义分割\labels"  # 原始JSON目录
    image_dir = r"D:\桌面\数据集\语义分割\images"  # 图像目录
    output_dir = r"D:\桌面\数据集\语义分割\labelme"  # 输出目录

    print("请选择转换模式:")
    print("1. 完整labelme格式（包含imageData）")
    print("2. 简化labelme格式（不包含imageData，文件更小）")

    choice = input("请输入选择 (1 或 2): ").strip()

    if choice == "1":
        batch_convert_to_labelme(original_json_dir, image_dir, output_dir)
    elif choice == "2":
        batch_convert_no_imagedata(original_json_dir, image_dir, output_dir)
    else:
        print("❌ 无效选择，使用默认模式2")
        batch_convert_no_imagedata(original_json_dir, image_dir, output_dir)

    # 验证转换结果
    print("\n🔍 验证转换结果...")
    output_files = [f for f in os.listdir(output_dir) if f.endswith('.json')][:3]  # 验证前3个文件
    for filename in output_files:
        validate_labelme_format(os.path.join(output_dir, filename))