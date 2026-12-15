import os
import time
import monai
import cv2
import torch
import numpy as np
import torch.backends.cudnn as cudnn
from loguru import logger
from tqdm import tqdm
from trainer import Trainer
from utils.helpers import dir_exists, remove_files, to_cuda, recompone_overlap
from utils.metrics import get_metrics, get_metrics, count_connect_component, get_color, AverageMeter
from batchgenerators.utilities.file_and_folder_operations import *
import pandas as pd
from utils.Post_processing import postprocess_skeleton_pruning_2d
from skimage import morphology

class Tester(Trainer):
    def __init__(self, config, test_loader, model, save_dir, is_2d, model_name):
        # super(Trainer, self).__init__()
        self.config = config
        self.test_loader = test_loader
        self.model = model
        self.is_2d = is_2d
        self.model_name = model_name
        self.save_dir = os.path.basename(os.path.normpath(config.MODEL_PATH))
        # Keep all formal experiment outputs in the project-level result archive,
        # independent of the directory from which the test command is launched.
        project_dir = os.path.dirname(os.path.normpath(config.SAVE_DIR))
        self.save_path = os.path.join(project_dir, "save_results", save_dir)
        self.images_path = config.DATASET.TEST_IMAGE_PATH
        self.labels_path = config.DATASET.TEST_LABEL_PATH
        self.patch_size = config.DATASET.PATCH_SIZE
        self.stride = config.DATASET.STRIDE

        dir_exists(self.save_path)  # 若目录不存在就创建
        remove_files(self.save_path)  # 清空目录（防止旧结果干扰）

        cudnn.benchmark = True  # 让 cuDNN 自动寻找最快的卷积算法

    def test(self):

        self.model.eval()
        self._reset_metrics()
        self.VC = AverageMeter()
        gts = self.get_labels()
        imgs = self.get_images()
        if len(imgs) != len(gts):
            raise ValueError(f'原图数量和标签数量不一致: images={len(imgs)}, labels={len(gts)}')
        tbar = tqdm(self.test_loader, ncols=150)

        pres = []
        all_dsc_scores = []
        with torch.no_grad():

            for img, _ in tbar:

                img = to_cuda(img)
                if not self.is_2d:
                    img = img.unsqueeze(1)
                with torch.amp.autocast('cuda', enabled=False):
                    # with torch.cuda.amp.autocast(enabled=False):
                    pre = self.model(img)

                pre = torch.softmax(pre, dim=1)[:, 1, :, :]

                pres.extend(pre)

        pres = torch.stack(pres, 0).cpu().numpy()
        predict = []
        offset = 0
        for gt in gts:
            H, W = gt.shape
            pad_h = self.stride - (H - self.patch_size[0]) % self.stride
            pad_w = self.stride - (W - self.patch_size[1]) % self.stride
            new_h, new_w = H + pad_h, W + pad_w
            patches_per_image = ((new_h - self.patch_size[0]) // self.stride + 1) * \
                                ((new_w - self.patch_size[1]) // self.stride + 1)
            image_patches = pres[offset:offset + patches_per_image]
            if len(image_patches) != patches_per_image:
                raise ValueError("Prediction patch count does not match the test image geometry.")
            full_prediction = recompone_overlap(
                np.expand_dims(image_patches, axis=1), new_h, new_w, self.stride, self.stride)
            predict.append(full_prediction[0, 0, :H, :W])
            offset += patches_per_image
        if offset != len(pres):
            raise ValueError("Unused prediction patches remain after image reconstruction.")

        predict_c = [morphology.remove_small_objects(pred >= 0.5, min_size=20) for pred in predict]
        predict_b = [postprocess_skeleton_pruning_2d(
            pred[None, ...], threshold=0.2, L_min=0.8, overlap_thresh=0.7,
            dilation_radius=1, max_iters=10)[0] for pred in predict]

        for j, prediction in enumerate(predict):
            cv2.imwrite(os.path.join(self.save_path + f"/raw{j}.png"), imgs[j])
            cv2.imwrite(self.save_path + f"/gt{j}.png", np.uint8(gts[j] * 255))
            cv2.imwrite(self.save_path + f"/pre{j}.png", np.uint8(prediction * 255))
            cv2.imwrite(self.save_path + f"/pre_b{j}.png", np.uint8(predict_b[j] * 255))
            cv2.imwrite(self.save_path + f"/pre_c{j}.png", np.uint8(predict_c[j] * 255))
            cv2.imwrite(self.save_path + f"/color_b{j}.png", get_color(predict_b[j], gts[j]))

            metrics = get_metrics(prediction, gts[j], run_clDice=True)
            self._update_metrics(*metrics.values())
            all_dsc_scores.append(metrics['DSC'])
            self.VC.update(count_connect_component(predict_c[j], gts[j]))

            # tic = time.time()

        mean_data = list(self._get_metrics_mean().values())
        std_data = list(self._get_metrics_std().values())
        mean_data.append(self.VC.mean)
        std_data.append(self.VC.std)
        columns = list(self._get_metrics_mean().keys())
        columns.append("VC")

        formatted_data = [f"{mean}$\\pm${std}" for mean, std in zip(mean_data, std_data)]

        # 创建一个字典，用于构造DataFrame
        data_dict = {col: [val] for col, val in zip(columns, formatted_data)}

        # 创建DataFrame
        df = pd.DataFrame(data_dict)
        df_boxplot = pd.DataFrame({
            "Dice": all_dsc_scores,
            "Model": self.model_name  # 自动使用你类中定义的模型名称，方便后续拼接
        })

        df_boxplot.to_csv(os.path.join(self.save_path, f"{self.model_name}_boxplot_dsc.csv"), index=False)

        df.to_csv(os.path.join(self.save_path, f"{self.model_name}_result.csv"))

        for k, v in self._get_metrics_mean().items():
            logger.info(f'{str(k):5s}: {v}')

        for k, v in self._get_metrics_std().items():
            logger.info(f'{str(k):5s}: {v}')

        logger.info(f'VC_mean: {self.VC.mean}')

        logger.info(f'VC_std: {self.VC.std}')

    def get_labels(self):
        """安全地读取所有测试 label，返回 [H,W] 二值图列表"""
        labels = subfiles(self.labels_path, join=False, suffix='.png')
        label_list = []

        for lbl_name in labels:
            # 用和文件名一致的完整路径
            lbl_path = os.path.join(self.labels_path, lbl_name)

            # 以灰度方式读取
            gt = cv2.imread(lbl_path, cv2.IMREAD_GRAYSCALE)
            if gt is None:
                raise FileNotFoundError(f'找不到标签: {lbl_path}')

            # 转成 0/1 二值
            gt = (gt > 0).astype(np.uint8)
            label_list.append(gt)

        return label_list

    def get_images(self):
        """安全地读取所有测试 image，返回原始图像列表"""
        images = subfiles(self.images_path, join=False, suffix='.png')
        image_list = []

        for img_name in images:
            img_path = os.path.join(self.images_path, img_name)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(f'找不到原始图像: {img_path}')

            image_list.append(img)

        return image_list

