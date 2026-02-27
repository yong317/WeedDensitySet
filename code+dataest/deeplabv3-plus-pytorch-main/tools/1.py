#----------------------------------------------------#
#   Deeplab 预测并输出图像（自动跳过分类层）
#----------------------------------------------------#
import os
import torch
import numpy as np
from PIL import Image
from collections import OrderedDict
from deeplab import DeeplabV3

# -----------------------------
# 初始化模型
# -----------------------------
deeplab = DeeplabV3()

# -----------------------------
# 自动加载权重（屏蔽分类层）
# -----------------------------
model_path = r"D:/cv/deeplabv3-plus-pytorch-main/deeplabv3-plus-pytorch-main/model_data/best_epoch_weights.pth"
print("=> Loading weights:", model_path)

state_dict = torch.load(model_path, map_location="cpu")
new_state_dict = OrderedDict()

for k, v in state_dict.items():
    if "cls_conv" in k:   # 跳过最后分类层
        print("=> Skip:", k)
        continue
    new_state_dict[k] = v

missing, unexpected = deeplab.net.load_state_dict(new_state_dict, strict=False)
print("Missing keys:", missing)
print("Unexpected keys:", unexpected)
print("=> Weight loaded.")

# -----------------------------
# 输入图片路径（你需要修改这里）
# -----------------------------
img_path = r"D:/cv/test_images/1.jpg"   # ← 换成你的图片路径
if not os.path.exists(img_path):
    raise FileNotFoundError(f"❌ 输入图片不存在: {img_path}")

# -----------------------------
# 创建输出目录
# -----------------------------
output_dir = "predict_output"
os.makedirs(output_dir, exist_ok=True)
print(f"=> 预测结果将保存到：{output_dir}/")

# -----------------------------
# 读取/预处理图片
# -----------------------------
image = Image.open(img_path)
image_np = np.array(image)

# Deeplab 预测需要的是 PIL 或 numpy — 直接调用 detect_image
pred = deeplab.detect_image(image)  # 返回 PIL.Image

# -----------------------------
# 保存输出图像
# -----------------------------
save_path = os.path.join(output_dir, "result.png")
pred.save(save_path)
print(f"✅ 预测完成，已保存：{save_path}")
