# predict_digit_onnx.py

import onnxruntime as ort
import numpy as np
import cv2
import time  # 用于计时（可选）


class FastDigitRecognizer:
    def __init__(self, model_path="digit_recognizer.onnx"):
        # 加载 ONNX 模型（CPU 模式）
        self.session = ort.InferenceSession(
            model_path, 
            providers=['CPUExecutionProvider']  # 强制 CPU
        )
        # print(f" ONNX 模型加载成功！使用设备: {self.session.get_providers()}")

    def predict(self, img_path):
        """
        识别 64x64 水印图像中的数字
        Args:
            img_path: 图像路径
        Returns:
            str: 两位数字字符串（如 "68"）
        """
        # 1. 读取图像（灰度）
        img = cv2.imread(img_path, 0)
        if img is None:
            raise ValueError(f"无法读取图像: {img_path}")
        
        # 2. 确保尺寸为 64x64（如果已确定可省略）
        if img.shape != (64, 64):
            img = cv2.resize(img, (64, 64), interpolation=cv2.INTER_LINEAR)
        
        # 3. 预处理：[64,64] -> [1,1,64,64]
        img = img.astype(np.float32) / 255.0  # 归一化 [0,1]
        img = img[None, None, :, :]           # 增加 batch 和 channel 维度
        
        # 4. 推理
        outputs = self.session.run(None, {"input": img})
        logits = outputs[0][0]                # 取第一个样本的输出
        
        # 5. 获取预测结果
        pred_class = int(np.argmax(logits))
        return f"{pred_class:02d}"

# 使用示例
if __name__ == "__main__":
    # 初始化识别器（只需一次）
    recognizer = FastDigitRecognizer("digit_recognizer.onnx")
    
    # 测试多张图
    test_images = ["../BlindWatermark\pic\output\out_real_wm\out_real_wm_test.png", "../BlindWatermark\pic\output\out_real_wm\out_real_wm31.png"]  # 替换为你的图
    
    for img_path in test_images:
        result = recognizer.predict(img_path)
        print(result)


    # 带有预测时间测量
    # for img_path in test_images:
    #     start_time = time.time()
    #     result = recognizer.predict(img_path)
    #     end_time = time.time()
        
    #     print(f"图像: {img_path} | 识别结果: {result} | 耗时: {(end_time-start_time)*1000:.2f} ms")