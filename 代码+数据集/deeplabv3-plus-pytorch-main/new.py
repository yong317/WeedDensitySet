import base64
import json
import os
import os.path as osp

import numpy as np
import PIL.Image
from labelme import utils

"""
修复后的 LabelMe → 语义分割 PNG 转换脚本
保证生成的 PNG 标签严格使用 classes 中的编号(0~4)
不会再出现 [0,1] 之类的二分类错误
"""

if __name__ == '__main__':
    # 输入输出路径
    json_path = "./datasets/before/"
    jpgs_path = "./datasets/JPEGImages"
    pngs_path = "./datasets/SegmentationClass"

    # 固定类别结构（顺序即编号）
    classes = ["_background_", "corn", "gramineous_weeds", "broadleaf_weeds", "sedge_weeds"]

    # 创建输出目录
    os.makedirs(jpgs_path, exist_ok=True)
    os.makedirs(pngs_path, exist_ok=True)

    json_files = [f for f in os.listdir(json_path) if f.endswith(".json")]

    for json_name in json_files:
        json_file = os.path.join(json_path, json_name)
        data = json.load(open(json_file, encoding='utf-8'))

        # 读取 ImageData（兼容内嵌 base64 和外部文件两种情况）
        if data["imageData"]:
            imageData = data["imageData"]
        else:
            imagePath = os.path.join(os.path.dirname(json_file), data["imagePath"])
            with open(imagePath, "rb") as f:
                imageData = base64.b64encode(f.read()).decode("utf-8")

        img = utils.img_b64_to_arr(imageData)

        # 统一类别编号：直接按 classes 映射
        label_name_to_value = {name: idx for idx, name in enumerate(classes)}

        # 生成标签图（按 LabelMe shapes）
        lbl = utils.shapes_to_label(img.shape, data["shapes"], label_name_to_value)

        # 保存原图
        img_out = osp.join(jpgs_path, json_name.replace(".json", ".jpg"))
        PIL.Image.fromarray(img).save(img_out)

        # 保存标签 PNG（像素值就是类别编号）
        lbl_out = osp.join(pngs_path, json_name.replace(".json", ".png"))
        utils.lblsave(lbl_out, lbl)

        print(f"Saved: {json_name.replace('.json', '.jpg')}  +  {json_name.replace('.json', '.png')}")
