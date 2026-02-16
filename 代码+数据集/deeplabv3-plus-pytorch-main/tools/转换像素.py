import os
import json
import cv2
import numpy as np


def grid_split_labelme_data(input_dir, output_dir, grid_size=512, overlap=0):
    """
    将1024x1024的图片和Labelme标注网格切割成多个512x512的图片和标注

    Args:
        input_dir: 输入文件夹
        output_dir: 输出文件夹
        grid_size: 切割尺寸
        overlap: 重叠像素（默认为0，无重叠）
    """

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 获取所有json文件
    json_files = [f for f in os.listdir(input_dir) if f.endswith('.json')]

    print(f"找到 {len(json_files)} 个JSON文件")

    # 原始图片尺寸
    original_size = 1024
    target_size = grid_size

    # 计算切割数量
    num_splits = original_size // target_size
    print(f"将每张图片切割成 {num_splits}×{num_splits} = {num_splits * num_splits} 个小图")

    for json_file in json_files:
        json_path = os.path.join(input_dir, json_file)

        try:
            # 读取JSON文件
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            print(f"读取JSON文件失败 {json_file}: {e}")
            continue

        # 获取对应的图片文件名
        image_file = data['imagePath']
        image_file = image_file.replace('\\', '/')
        image_file_name = os.path.basename(image_file)

        # 构建图片路径
        image_path = os.path.join(input_dir, image_file_name)

        if not os.path.exists(image_path):
            print(f"图片文件不存在: {image_path}")
            continue

        try:
            # 读取图片
            image = cv2.imread(image_path)
            if image is None:
                print(f"无法读取图片: {image_path}")
                continue

            # 检查图片尺寸
            h, w = image.shape[:2]
            if h != 1024 or w != 1024:
                print(f"图片尺寸不是1024x1024: {image_path} - {image.shape}，跳过")
                continue

            base_name = os.path.splitext(image_file_name)[0]

            # 网格切割
            count = 0
            for i in range(num_splits):
                for j in range(num_splits):
                    # 计算切割区域
                    x1 = j * target_size
                    y1 = i * target_size
                    x2 = x1 + target_size
                    y2 = y1 + target_size

                    # 切割图片
                    cropped_image = image[y1:y2, x1:x2]

                    # 生成新的文件名
                    new_image_name = f"{base_name}_{i}_{j}.jpg"
                    new_json_name = f"{base_name}_{i}_{j}.json"

                    # 保存切割后的图片
                    new_image_path = os.path.join(output_dir, new_image_name)
                    cv2.imwrite(new_image_path, cropped_image)

                    # 创建新的JSON数据
                    new_data = {
                        "version": data.get("version", "5.1.1"),
                        "flags": data.get("flags", {}),
                        "shapes": [],
                        "imagePath": new_image_name,
                        "imageData": None,
                        "imageHeight": target_size,
                        "imageWidth": target_size
                    }

                    # 处理标注数据 - 将原始标注转换到当前小图
                    for shape in data['shapes']:
                        points = shape['points']
                        new_points = []

                        # 转换每个点到当前小图坐标系
                        for point in points:
                            x, y = point
                            # 检查点是否在当前小图区域内
                            if x1 <= x < x2 and y1 <= y < y2:
                                new_x = x - x1
                                new_y = y - y1
                                new_points.append([new_x, new_y])

                        # 根据形状类型决定保留条件
                        if shape['shape_type'] == 'polygon':
                            # 多边形需要至少3个点
                            if len(new_points) >= 3:
                                new_shape = shape.copy()
                                new_shape['points'] = new_points
                                new_data['shapes'].append(new_shape)
                        elif shape['shape_type'] == 'rectangle':
                            # 矩形需要2个点（左上和右下）
                            if len(new_points) == 2:
                                new_shape = shape.copy()
                                new_shape['points'] = new_points
                                new_data['shapes'].append(new_shape)
                        else:
                            # 其他形状类型
                            if len(new_points) > 0:
                                new_shape = shape.copy()
                                new_shape['points'] = new_points
                                new_data['shapes'].append(new_shape)

                    # 保存新的JSON文件（即使没有标注也要保存，保持图片和JSON对应）
                    new_json_path = os.path.join(output_dir, new_json_name)
                    with open(new_json_path, 'w', encoding='utf-8') as f:
                        json.dump(new_data, f, indent=2, ensure_ascii=False)

                    count += 1
                    print(f"生成: {new_image_name} - 包含 {len(new_data['shapes'])} 个标注")

            print(f"完成处理: {image_file_name} -> 生成 {count} 个小图")

        except Exception as e:
            print(f"处理文件 {image_file_name} 时出错: {e}")
            continue


def check_file_encoding(file_path):
    """检查文件编码"""
    encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                json.load(f)
            return encoding
        except:
            continue
    return None


# 使用方法
if __name__ == "__main__":
    input_directory = "D:/cv/data/yuyi/1024/512"  # 您的输入文件夹
    output_directory = "D:/cv/data/yuyi/1024/512_new"  # 输出文件夹

    # 处理图片和Labelme标注
    grid_split_labelme_data(input_directory, output_directory, grid_size=512)