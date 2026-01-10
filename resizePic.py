import os
from PIL import Image

def resize_image_exact(input_path, target_size=(64, 64)):
    """
    调整图片到精确尺寸，自动生成输出文件名
    """
    # 打开图片
    img = Image.open(input_path)
    original_size = img.size
    
    # 调整尺寸
    resized_img = img.resize(target_size, Image.Resampling.LANCZOS)
    
    # 生成输出文件名
    dir_name = os.path.dirname(input_path)
    file_name = os.path.basename(input_path)
    name_part, ext_part = os.path.splitext(file_name)
    output_name = f"{name_part}_{target_size[0]}x{target_size[1]}{ext_part}"
    output_path = os.path.join(dir_name, output_name)
    
    # 保存
    resized_img.save(output_path)
    
    print(f"📏 尺寸调整完成:")
    print(f"   原始: {original_size}")
    print(f"   目标: {target_size}")
    print(f"   保存: {output_path}")
    
    return output_path

# 使用
resize_image_exact("./MyPic\qr-try1.jpg", (64, 64))