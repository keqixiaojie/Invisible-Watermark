# export_onnx.py
# 到处训练好的模型 —— ONNX 模型

import torch
from train_digit_recognizer import DigitCNN  # 👈 确保能导入你的模型类

# 加载训练好的模型
model = DigitCNN()
model.load_state_dict(torch.load("digit_recognizer_best.pth", map_location='cpu'))
model.eval()  # 必须设为 eval 模式！

# 创建示例输入 [batch=1, channel=1, height=64, width=64]
dummy_input = torch.randn(1, 1, 64, 64)

# 导出 ONNX
torch.onnx.export(
    model, 
    dummy_input,
    "digit_recognizer.onnx",           # 输出文件名
    export_params=True,                # 存储训练参数
    opset_version=11,                  # ONNX 算子集版本（11 足够）
    do_constant_folding=True,          # 优化常量
    input_names=['input'],             # 输入名
    output_names=['output'],           # 输出名
    dynamic_axes={
        'input': {0: 'batch_size'},    # 允许 batch 维度动态
        'output': {0: 'batch_size'}
    }
)

print("✅ 模型已成功导出为 digit_recognizer.onnx")
print("📄 模型信息:")
import onnx
onnx_model = onnx.load("digit_recognizer.onnx")
onnx.checker.check_model(onnx_model)
print(f"  - 输入: {onnx_model.graph.input[0]}")
print(f"  - 输出: {onnx_model.graph.output[0]}")