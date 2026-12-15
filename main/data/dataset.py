"""Datasets for FPDP-Net.

Input modes (config.DATASET.INPUT_MODE):
    'frangi' : original image + Frangi prior map (default, main model)
    'rawraw' : original image duplicated (Raw-Raw ablation)
    'raw'    : original image only (single-channel baselines)

Training augmentation follows Sec. IV-B of the paper: random cropping,
horizontal flipping, rotation by +-15 degrees, and random contrast
adjustment.
"""
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import rotate
from torch.utils.data import Dataset

ROTATION_DEGREES = 15.0
CONTRAST_RANGE = (0.5, 2.0)
HFLIP_PROB = 0.5


class Train_dataset(Dataset):
    def __init__(self, config, images_path, labels_path):
        self.images_path = images_path
        self.labels_path = labels_path
        self.size = tuple(config.DATASET.PATCH_SIZE)
        self.num_each_epoch = config.DATASET.NUM_EACH_EPOCH
        self.input_mode = getattr(config.DATASET, "INPUT_MODE", "frangi")
        self.image_files = sorted([
            f for f in os.listdir(self.images_path)
            if f.endswith(".png")
        ])
        self.label_map = {}
        for gt_file in os.listdir(self.labels_path):
            if gt_file.startswith("label_s") and gt_file.endswith(".png"):
                s_part = gt_file.split("_")[1].split(".")[0]
                self.label_map[s_part] = os.path.join(self.labels_path, gt_file)

    def _load_prior(self, img_file):
        frangi_path = os.path.join(self.images_path + "_frangi1", img_file)
        frangi_img = cv2.imread(frangi_path, cv2.IMREAD_GRAYSCALE)
        if frangi_img is None:
            raise FileNotFoundError("Could not find the Frangi prior: %s" % frangi_path)
        return frangi_img

    def _augment(self, image, label):
        ph, pw = self.size
        h, w = image.shape[1:]
        if h < ph or w < pw:
            image = np.pad(image, ((0, 0), (0, max(0, ph - h)), (0, max(0, pw - w))), mode="reflect")
            label = np.pad(label, ((0, 0), (0, max(0, ph - h)), (0, max(0, pw - w))), mode="constant")
            h, w = image.shape[1:]

        # random crop
        y0 = np.random.randint(0, h - ph + 1)
        x0 = np.random.randint(0, w - pw + 1)
        image = image[:, y0:y0 + ph, x0:x0 + pw]
        label = label[:, y0:y0 + ph, x0:x0 + pw]

        # horizontal flip
        if np.random.rand() < HFLIP_PROB:
            image = image[:, :, ::-1]
            label = label[:, :, ::-1]

        # rotation by +-15 degrees (same angle for image and label)
        angle = np.random.uniform(-ROTATION_DEGREES, ROTATION_DEGREES)
        image = rotate(image, angle, axes=(1, 2), reshape=False, order=1,
                       mode="constant", cval=0.0)
        label = rotate(label, angle, axes=(1, 2), reshape=False, order=0,
                       mode="constant", cval=0.0)

        # random contrast adjustment (image only)
        alpha = np.random.uniform(CONTRAST_RANGE[0], CONTRAST_RANGE[1])
        mean = image.mean()
        image = np.clip((image - mean) * alpha + mean, 0.0, 1.0)
        return image, label

    def __getitem__(self, idx):
        img_file = np.random.choice(self.image_files)
        img = cv2.imread(os.path.join(self.images_path, img_file), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError("Could not load image: %s" % img_file)
        raw = img.astype(np.float32) / 255.0

        if self.input_mode == "frangi":
            prior = self._load_prior(img_file).astype(np.float32) / 255.0
            image = np.stack([raw, prior], axis=0)
        elif self.input_mode == "rawraw":
            image = np.stack([raw, raw], axis=0)
        else:
            image = raw[np.newaxis]

        s_part = img_file.split("_")[1].split(".")[0]
        gt_path = self.label_map.get(s_part)
        if gt_path is None:
            raise KeyError("No label found for %s (key: %s)" % (img_file, s_part))
        gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        if gt is None:
            raise FileNotFoundError("Could not load label: %s" % gt_path)
        gt = np.round(gt.astype(np.float32) / 255.0)[np.newaxis]

        image, gt = self._augment(image, gt)
        return (torch.from_numpy(image.astype(np.float32)),
                torch.from_numpy(gt.astype(np.float32)))

    def __len__(self):
        return self.num_each_epoch


class Test_dataset(Dataset):
    def __init__(self, config, images_path, labels_path):
        self.images_path = images_path
        self.labels_path = labels_path
        self.patch_size = config.DATASET.PATCH_SIZE
        self.stride = config.DATASET.STRIDE
        self.input_mode = getattr(config.DATASET, "INPUT_MODE", "frangi")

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
                        self.image_paths_list.append(os.path.join(self.images_path, img_file))
                        self.gt_paths_list.append(label_map[s_part])
                except IndexError:
                    pass
            elif img_file.startswith("raw") and img_file.endswith(".png"):
                s_part = os.path.splitext(img_file)[0][3:]
                if s_part in label_map:
                    self.image_paths_list.append(os.path.join(self.images_path, img_file))
                    self.gt_paths_list.append(label_map[s_part])

        if not self.image_paths_list:
            raise FileNotFoundError(
                "No validation images found or matched with labels. "
                "Check paths and file names."
            )

        self.img_list = [self.load_image(path) for path in self.image_paths_list]
        self.gt_list = [self.load_label(path) for path in self.gt_paths_list]

        self.img_patch = self.get_patch(self.img_list, self.patch_size, self.stride)
        self.gt_patch = self.get_patch(self.gt_list, self.patch_size, self.stride)

    def load_image(self, image_path):
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError("Could not load image: %s" % image_path)
        raw = img.astype(np.float32) / 255.0

        if self.input_mode == "rawraw":
            return np.stack([raw, raw], axis=0)
        if self.input_mode == "raw":
            return raw[np.newaxis]

        frangi_path = image_path.replace(self.images_path, self.images_path + "_frangi1")
        frangi_img = cv2.imread(frangi_path, cv2.IMREAD_GRAYSCALE)
        if frangi_img is None:
            raise FileNotFoundError("Could not find the Frangi prior: %s" % frangi_path)
        return np.stack([raw, frangi_img.astype(np.float32) / 255.0], axis=0)

    def load_label(self, label_path):
        gt = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        if gt is None:
            raise FileNotFoundError("Could not load label: %s" % label_path)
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
            patches = patches.view(-1, c, patch_size[0], patch_size[1])
            for patch in patches:
                patch_list.append(patch)
        return patch_list

    def __getitem__(self, idx):
        return self.img_patch[idx], self.gt_patch[idx]

    def __len__(self):
        return len(self.img_patch)
