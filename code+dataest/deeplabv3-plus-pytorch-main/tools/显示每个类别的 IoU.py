import cv2
import numpy as np
from utils.utils_metrics import fast_hist

# === 读入单张图片 ===
gt_path = r'D:\cv\deeplabv3-plus-pytorch-main\img\8_1024__0_0_DJI_20250611142044_0001_V_frame_3200.JPG'
pred_path = r'D:\cv\deeplabv3-plus-pytorch-main\deeplabv3-plus-pytorch-main\1\img.png'

# === 类别名 ===
class_names = ["_background_", "corn", "gramineous_weeds", "broadleaf_weeds", "sedge_weeds"]
num_classes = len(class_names)

# === 读图并转为灰度类别图 ===
gt = cv2.imread(gt_path, 0)
pred = cv2.imread(pred_path, 0)

# === 计算直方图 ===
hist = fast_hist(gt.flatten(), pred.flatten(), num_classes)

# === 计算 IoU 和 PA ===
IoU = np.diag(hist) / (hist.sum(1) + hist.sum(0) - np.diag(hist))
PA = np.diag(hist) / (hist.sum(1) + 1e-10)
mIoU = np.nanmean(IoU)
mPA = np.nanmean(PA)
acc = np.sum(np.diag(hist)) / np.sum(hist)

# === 输出结果 ===
print("\n=== 每个类别指标 ===")
for i, name in enumerate(class_names):
    print(f"{name:<20} | IoU: {IoU[i]*100:.2f}% | PA: {PA[i]*100:.2f}%")

print(f"\n=== 汇总指标 ===\nmIoU: {mIoU*100:.2f}% | mPA: {mPA*100:.2f}% | Acc: {acc*100:.2f}%")
