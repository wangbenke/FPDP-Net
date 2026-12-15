import sys
import os
import numpy as np
from batchgenerators.utilities.file_and_folder_operations import *
import torch
from torch.utils.data import Dataset
from utils.data_augmentation import (
    Compose, ToTensor, CropToFixed,
    HorizontalFlip, VerticalFlip, RandomRotate90
)
import cv2
import torch.nn.functional as F
import torchvision.transforms as transforms


class Train_dataset(Dataset):
    def __init__(self, config, images_path, labels_path):
        self.images_path = images_path
        self.labels_path = labels_path
        self.size = config.DATASET.PATCH_SIZE
        self.num_each_epoch = config.DATASET.NUM_EACH_EPOCH

        # 仅 TCANet 使用原图 + 离线 Frangi 图双通道输入
        run_name = os.path.basename(
            os.path.normpath(config.MODEL_PATH)
        ).lower()
        self.use_raw_raw = "rawraw" in run_name or "raw_raw" in run_name or "raw-raw" in run_name
        self.use_frangi = run_name.startswith("tcanet_") and not self.use_raw_raw
        self.image_files = sorted([
            f for f in os.listdir(self.images_path)
            if f.endswith(".png")
        ])

        self.label_map = {}
        for gt_file in os.listdir(self.labels_path):
            if gt_file.startswith("label_s") and gt_file.endswith(".png"):
                s_part = gt_file.split("_")[1].split(".")[0]
                self.label_map[s_part] = os.path.join(self.labels_path, gt_file)

        seed = np.random.randint(123)

        self.seq_DA = Compose([
            CropToFixed(np.random.RandomState(seed), size=self.size),
            HorizontalFlip(np.random.RandomState(seed)),
            VerticalFlip(np.random.RandomState(seed)),
            RandomRotate90(np.random.RandomState(seed)),
            ToTensor(False)
        ])

        self.gt_DA = Compose([
            CropToFixed(np.random.RandomState(seed), size=self.size),
            HorizontalFlip(np.random.RandomState(seed)),
            VerticalFlip(np.random.RandomState(seed)),
            RandomRotate90(np.random.RandomState(seed)),
            ToTensor(False)
        ])

        self.contrast_adjust = transforms.ColorJitter(contrast=(0.5, 2.0))

    def __getitem__(self, idx):
        img_file = np.random.choice(self.image_files)

        img_path = os.path.join(self.images_path, img_file)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise FileNotFoundError(f"Could not load image: {img_path}")

        if self.use_frangi:
            frangi_path = os.path.join(
                self.images_path + "_frangi1",
                img_file
            )
            frangi_img = cv2.imread(frangi_path, cv2.IMREAD_GRAYSCALE)

            if frangi_img is None:
                raise FileNotFoundError(f"找不到对应的 Frangi 图: {frangi_path}")

        try:
            s_part = img_file.split("_")[1]
            gt_path = self.label_map.get(s_part)

            if gt_path is None:
                raise KeyError(
                    f"No label found for s_part: {s_part} from image {img_file}"
                )

            gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)

            if gt is None:
                raise FileNotFoundError(f"Could not load label: {gt_path}")

            if np.max(gt) > 255 or np.min(gt) < 0:
                raise ValueError(
                    f"Label values are not in [0, 255] range: {gt_path}"
                )

            gt = gt.astype(np.float32) / 255.0
            gt = np.round(gt)
            gt = gt[np.newaxis]

        except Exception as e:
            print(f"Error loading/matching data for {img_file}: {e}")
            raise e

        # 保留原单通道训练逻辑：原图归一化到 0–1。
        if self.use_frangi:
            img = np.stack([
                img.astype(np.float32) / 255.0,
                frangi_img.astype(np.float32) / 255.0,
            ], axis=0)
        elif self.use_raw_raw:
            raw = img.astype(np.float32) / 255.0
            img = np.stack([raw, raw], axis=0)
        else:
            img = (img.astype(np.float32) / 255.0)[np.newaxis]

        img = self.seq_DA(img)
        gt = self.gt_DA(gt)

        return img, gt

    def __len__(self):
        return self.num_each_epoch


class Test_dataset(Dataset):
    def __init__(self, config, images_path, labels_path):
        self.images_path = images_path
        self.labels_path = labels_path
        self.patch_size = config.DATASET.PATCH_SIZE
        self.stride = config.DATASET.STRIDE

        run_name = os.path.basename(
            os.path.normpath(config.MODEL_PATH)
        ).lower()
        self.use_raw_raw = "rawraw" in run_name or "raw_raw" in run_name or "raw-raw" in run_name
        self.use_frangi = run_name.startswith("tcanet_") and not self.use_raw_raw

        all_image_files = sorted([
            f for f in os.listdir(self.images_path)
            if f.endswith(".png")
        ])
        all_label_files = sorted([
            f for f in os.listdir(self.labels_path)
            if f.endswith(".png")
        ])

        self.image_paths_list = []
        self.gt_paths_list = []

        label_map = {}
        for gt_file in all_label_files:
            if gt_file.startswith("label_s") and gt_file.endswith(".png"):
                try:
                    s_part = gt_file.split("_")[1].split(".")[0]
                    label_map[s_part] = os.path.join(self.labels_path, gt_file)
                except IndexError:
                    pass
            elif gt_file.startswith("gt") and gt_file.endswith(".png"):
                label_map[os.path.splitext(gt_file)[0][2:]] = os.path.join(self.labels_path, gt_file)

        for img_file in all_image_files:
            if img_file.startswith("image_s") and img_file.endswith(".png"):
                try:
                    s_part = img_file.split("_")[1].split(".")[0]
                    if s_part in label_map:
                        self.image_paths_list.append(
                            os.path.join(self.images_path, img_file)
                        )
                        self.gt_paths_list.append(label_map[s_part])
                except IndexError:
                    pass
            elif img_file.startswith("raw") and img_file.endswith(".png"):
                s_part = os.path.splitext(img_file)[0][3:]
                if s_part in label_map:
                    self.image_paths_list.append(
                        os.path.join(self.images_path, img_file)
                    )
                    self.gt_paths_list.append(label_map[s_part])

        if not self.image_paths_list:
            raise FileNotFoundError(
                "No validation images found or matched with labels. "
                "Check paths and file names."
            )

        self.img_list = [
            self.load_image(path)
            for path in self.image_paths_list
        ]
        self.gt_list = [
            self.load_label(path)
            for path in self.gt_paths_list
        ]

        self.img_patch = self.get_patch(
            self.img_list, self.patch_size, self.stride
        )
        self.gt_patch = self.get_patch(
            self.gt_list, self.patch_size, self.stride
        )

    def load_image(self, image_path):
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise FileNotFoundError(f"Could not load image: {image_path}")

        if self.use_raw_raw:
            raw = img.astype(np.float32) / 255.0
            return np.stack([raw, raw], axis=0)

        if not self.use_frangi:
            return (img.astype(np.float32) / 255.0)[np.newaxis]

        frangi_path = image_path.replace(
            self.images_path,
            self.images_path + "_frangi1"
        )
        frangi_img = cv2.imread(frangi_path, cv2.IMREAD_GRAYSCALE)

        if frangi_img is None:
            raise FileNotFoundError(f"找不到对应的 Frangi 图: {frangi_path}")

        # 保留原 TCANet 测试逻辑：两个通道均归一化到 0–1。
        return np.stack([
            img.astype(np.float32) / 255.0,
            frangi_img.astype(np.float32) / 255.0,
        ], axis=0)

    def load_label(self, label_path):
        gt = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)

        if gt is None:
            raise FileNotFoundError(f"Could not load label: {label_path}")

        return (gt.astype(np.float32) / 255.0)[np.newaxis]

    def get_patch(self, image_list, patch_size, stride):
        patch_list = []

        for image in image_list:
            if image.ndim == 2:
                image = image[np.newaxis]

            c, h, w = image.shape

            pad_h = stride - (h - patch_size[0]) % stride
            pad_w = stride - (w - patch_size[1]) % stride

            image_padded = F.pad(
                torch.from_numpy(image).float(),
                (0, pad_w, 0, pad_h),
                value=0
            )

            patches = (
                image_padded
                .unfold(1, patch_size[0], stride)
                .unfold(2, patch_size[1], stride)
            )

            patches = patches.permute(1, 2, 0, 3, 4).contiguous()
            patches = patches.view(
                -1, c, patch_size[0], patch_size[1]
            )

            for patch in patches:
                patch_list.append(patch)

        return patch_list

    def __getitem__(self, idx):
        return self.img_patch[idx], self.gt_patch[idx]

    def __len__(self):
        return len(self.img_patch)
