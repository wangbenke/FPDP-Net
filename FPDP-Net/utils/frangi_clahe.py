import os
import cv2
import numpy as np
from skimage.filters import frangi
from tqdm import tqdm


def process_frangi_single_image(src_path, dst_path):
    """
    处理单张图像的 Frangi 特征提取

    参数:
        src_path: 输入图像的完整路径 (如: "E:\DIAS\data\test\images\image_s42.png")
        dst_path: 输出图像的完整路径 (如: "E:\DIAS\data\test\images_frangi1\image_s42_frangi.png")
    """
    # 确保输出目录存在
    dst_folder = os.path.dirname(dst_path)
    os.makedirs(dst_folder, exist_ok=True)

    print(f"处理图像: {src_path}")


    # 创建一个 CLAHE 对象，用于局部对比度均衡
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))

    # 读取图像
    img = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"无法读取图像: {src_path}")
        return

    img_float = img.astype(np.float32) / 255.0

    # 1. 提取 Frangi 管状特征 (加入小尺度 0.6)
    sigmas =  [0.5, 1.2, 1.8, 2.5]
    frangi_feat = frangi(img_float,beta = 0.7, sigmas=sigmas, black_ridges=True)

    # 1：Log对数变换 (削峰填谷)
    frangi_feat = np.log1p(frangi_feat)

    # 常规归一化到 0-255，并转为 uint8
    frangi_feat = (frangi_feat - np.min(frangi_feat)) / (np.max(frangi_feat) - np.min(frangi_feat) + 1e-8)
    frangi_img_8bit = (frangi_feat * 255).astype(np.uint8)

    # 2：局部方差/分布均衡化 (CLAHE)
    frangi_clahe = clahe.apply(frangi_img_8bit)

    # 3. 噪声截断：均衡化后可能会拉高一点背景水波纹，进行一次硬截断
    _, final_frangi = cv2.threshold(frangi_clahe, 20, 255, cv2.THRESH_TOZERO)

    # 保存最终的图像
    cv2.imwrite(dst_path, final_frangi)
    print(f"处理完成，已保存至: {dst_path}")

def process_frangi_offline(src_folder, dst_folder):
    """
    使用Frangi滤波器离线处理图像文件夹中的所有PNG图像
    参数:
        src_folder (str): 源图像文件夹路径
        dst_folder (str): 处理后图像保存的目标文件夹路径
    """
    # 创建目标文件夹（如果不存在）
    os.makedirs(dst_folder, exist_ok=True)
    # 获取源文件夹中所有PNG格式的文件名
    files = [f for f in os.listdir(src_folder) if f.endswith('.png')]

    print(f"开始处理目录: {src_folder}")

    # 使用tqdm显示进度条，遍历所有文件
    for f in tqdm(files, desc="Calculating Frangi"):
        img_path = os.path.join(src_folder, f)
        dst_path = os.path.join(dst_folder, f)

        if os.path.exists(dst_path):
            continue

        # 1. 读取图像
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue


        img_smooth = cv2.bilateralFilter(img, d=5, sigmaColor=50, sigmaSpace=50)

        img_float = img_smooth.astype(np.float32) / 255.0

        sigmas = [0.5, 1.2, 1.8, 2.5]
        frangi_feat = frangi(img_float, sigmas=sigmas, black_ridges=True)


        f_min, f_max = np.min(frangi_feat), np.max(frangi_feat)
        if f_max - f_min > 1e-8:
            frangi_norm = (frangi_feat - f_min) / (f_max - f_min)
        else:
            frangi_norm = np.zeros_like(frangi_feat)


        gamma = 0.5
        frangi_gamma = np.power(frangi_norm, gamma)


        frangi_img_8bit = (frangi_gamma * 255).astype(np.uint8)

        _, final_frangi = cv2.threshold(frangi_img_8bit, 15, 255, cv2.THRESH_TOZERO)

        # 保存最终的图像
        cv2.imwrite(dst_path, final_frangi)
if __name__ == "__main__":
    # ⚠️ 请修改为你的实际路径！
    # 建议在原图同级目录下建一个带有 _frangi 后缀的文件夹
    #
    # # 处理训练集
    # process_frangi_single_image(
    #     r"E:\DIAS\data\test\images\image_s42.png",
    #     r"E:\DIAS\data\test\images_frangi1\image_s40_frangi1.png"
    # )

    # 处理验证集/测试集
    process_frangi_offline(
        src_folder=r"E:\DIAS\data\test\imagesDSCA_800",
        dst_folder=r"E:\DIAS\data\test\imagesDSCA_800_frangi1"
    )