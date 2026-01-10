# predict_digit.py


import torch
import torch.nn as nn
import cv2
import numpy as np


# 模型定义（必须与训练时一致）
class DigitCNN(nn.Module):
    def __init__(self, num_classes=100):
        super(DigitCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 16 * 16, 512)
        self.fc2 = nn.Linear(512, num_classes)
    
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(-1, 32 * 16 * 16)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 加载模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = DigitCNN().to(device)
model.load_state_dict(torch.load("digit_recognizer_best.pth", map_location=device))
model.eval()

def recognize_digit(img_path):
    """
    识别一张 64x64 的水印图像中的数字
    返回字符串形式的两位数字（如 "68"）
    """
    # 读取图像
    img = cv2.imread(img_path, 0)  # 灰度图
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {img_path}")
    
    # 预处理
    img = cv2.resize(img, (64, 64))
    img = img.astype(np.float32) / 255.0
    img_tensor = torch.tensor(img).unsqueeze(0).unsqueeze(0).to(device)  # [1,1,64,64]
    
    # 推理
    with torch.no_grad():
        output = model(img_tensor)
        _, predicted = output.max(1)
        digit = predicted.item()
    
    return f"{digit:02d}"

# 使用示例
if __name__ == "__main__":
    test_img = "../BlindWatermark\pic\output\out_real_wm\out_real_wm368.png"  # 替换为你实际提取的水印图路径
    try:
        result = recognize_digit(test_img)
        print(f" 识别结果: {result}")
    except Exception as e:
        print(f" 错误: {e}")