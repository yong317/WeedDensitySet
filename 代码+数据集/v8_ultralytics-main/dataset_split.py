import os
import random
import shutil

# ===================== 配置 =====================
image_original_path = r"D:\cv\yolov8\ultralytics-main\data\images"
label_original_path = r"D:\cv\yolov8\ultralytics-main\data\labels"
output_base = r"D:\cv\yolov8\ultralytics-main\datasets"

train_ratio = 0.8  # 训练集比例（剩下0.2为验证集）

# 支持的图片扩展名
IMG_EXTS = [".jpg", ".JPG", ".png", ".jpeg"]

# ===================== 工具函数 =====================
def ensure_empty_dir(path):
    """创建空目录，如果存在则清空"""
    if os.path.exists(path):
        for f in os.listdir(path):
            fp = os.path.join(path, f)
            if os.path.isfile(fp):
                os.remove(fp)
    else:
        os.makedirs(path)

def prepare_dirs(base_path):
    """创建 train / val 目录"""
    dirs = {}
    for subset in ["train", "val"]:
        img_dir = os.path.join(base_path, "images", subset)
        lbl_dir = os.path.join(base_path, "labels", subset)
        ensure_empty_dir(img_dir)
        ensure_empty_dir(lbl_dir)
        dirs[subset] = {"images": img_dir, "labels": lbl_dir}
    return dirs

# ===================== 主函数 =====================
def main():
    # 检查原始路径
    if not os.path.exists(image_original_path):
        raise FileNotFoundError(f"图片路径不存在: {image_original_path}")
    if not os.path.exists(label_original_path):
        raise FileNotFoundError(f"标签路径不存在: {label_original_path}")

    # 获取所有标签文件
    label_files = [f for f in os.listdir(label_original_path) if f.lower().endswith(".txt")]
    print(f"总标签文件数: {len(label_files)}")

    # 检查一一对应关系
    valid_pairs = []
    missing_images, missing_labels = [], []

    for lbl in label_files:
        name = os.path.splitext(lbl)[0]
        img_found = False
        for ext in IMG_EXTS:
            img_path = os.path.join(image_original_path, name + ext)
            if os.path.exists(img_path):
                img_found = True
                valid_pairs.append((img_path, os.path.join(label_original_path, lbl)))
                break
        if not img_found:
            missing_images.append(name)

    # 检查是否有图片没标签
    img_names = [os.path.splitext(f)[0] for f in os.listdir(image_original_path) if os.path.splitext(f)[1] in IMG_EXTS]
    label_names = [os.path.splitext(f)[0] for f in label_files]
    for n in img_names:
        if n not in label_names:
            missing_labels.append(n)

    print(f"✅ 匹配成功: {len(valid_pairs)} 对")
    if missing_images:
        print(f"⚠️ 缺少图片文件: {len(missing_images)} 个")
    if missing_labels:
        print(f"⚠️ 缺少标签文件: {len(missing_labels)} 个")

    # 打乱顺序并划分
    random.shuffle(valid_pairs)
    num_total = len(valid_pairs)
    num_train = int(num_total * train_ratio)
    num_val = num_total - num_train

    train_pairs = valid_pairs[:num_train]
    val_pairs = valid_pairs[num_train:]

    print(f"\n📊 数据划分:")
    print(f"训练集: {num_train}")
    print(f"验证集: {num_val}")

    # 创建输出目录
    dirs = prepare_dirs(output_base)

    # 复制文件
    for subset_name, pairs in [("train", train_pairs), ("val", val_pairs)]:
        img_out = dirs[subset_name]["images"]
        lbl_out = dirs[subset_name]["labels"]
        print(f"\n📂 复制 {subset_name} 集 ({len(pairs)} 对)...")

        for img_path, lbl_path in pairs:
            shutil.copyfile(img_path, os.path.join(img_out, os.path.basename(img_path)))
            shutil.copyfile(lbl_path, os.path.join(lbl_out, os.path.basename(lbl_path)))

    print("\n✅ 数据划分与检查完成！")
    print(f"输出路径: {os.path.abspath(output_base)}")

# ===================== 执行 =====================
if __name__ == "__main__":
    main()
