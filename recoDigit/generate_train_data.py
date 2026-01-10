# generate_train_data.py

import cv2
import numpy as np
import os
import random


def add_watermark_noise(img):
    """
    模拟水印攻击噪声（随机强度椒盐 + 自适应模糊）
    img: 64x64 灰度图 (0~255)
    """
    # 转为 float32 [0,1]
    img_float = img.astype(np.float32) / 255.0
    
    # 随机选择噪声强度（轻度、中度、重度）
    noise_levels = [0.15, 0.25, 0.35]  # 三种强度
    noise_level = random.choice(noise_levels)
    
    # 1. 椒盐噪声（强度随 noise_level 变化）
    salt_prob = noise_level * random.uniform(0.6, 0.9)   # 白点概率
    pepper_prob = noise_level * random.uniform(0.6, 0.9) # 黑点概率
    
    salt_mask = np.random.rand(*img.shape) < salt_prob
    img_float[salt_mask] = 1.0  # 白点
    
    pepper_mask = np.random.rand(*img.shape) < pepper_prob
    img_float[pepper_mask] = 0.0  # 黑点
    
    # 2. 高斯模糊（kernel 随噪声强度自适应）
    blur_kernel = max(1, int(2 * noise_level + 1))
    if blur_kernel > 1 and blur_kernel % 2 == 1:
        img_float = cv2.GaussianBlur(img_float, (blur_kernel, blur_kernel), 0)
    
    return (img_float * 255).astype(np.uint8)

# 主程序
clean_dir = "../datasets/watermarks"      # 原水印目录
train_dir = "../datasets/train_data"      # 输出训练集目录
os.makedirs(train_dir, exist_ok=True)

# 每类生成更多样本（建议 10~20 张）
num_samples_per_class = 12

for i in range(100):
    clean_path = f"{clean_dir}/{i:02d}.png"
    img_clean = cv2.imread(clean_path, 0)
    
    if img_clean is None:
        print(f" 无法读取: {clean_path}")
        continue
    
    for j in range(num_samples_per_class):
        img_noisy = add_watermark_noise(img_clean)
        save_name = f"{train_dir}/{i:02d}_{j}.png"
        cv2.imwrite(save_name, img_noisy)
        print(f" 生成: {save_name}")

print(f"\n 共生成 {100 * num_samples_per_class} 张训练图像！")