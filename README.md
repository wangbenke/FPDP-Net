# FPDP-Net
FPDP-Net: A Frangi Prior-Guided Dual-Branch Parallel Segmentation Network for Accurate Cerebral Vessel Segmentation in DSA

Hao Wang, Hongyu Guo, Chenyu Li, Xianchao Hou, Xiaodong Yuan

IEEE Transactions on Medical Imaging - [TODO: add paper link]

Overview
FPDP-Net is a 2D segmentation network for cerebral vessels in digital subtraction angiography (DSA) images. It consists of four components:

FEM (Frangi prior extraction module) - computes a multiscale Frangi vesselness map with sigma in {0.6, 1.0, 1.5, 2.0, 3.0} and takes the maximum response over scales as a tubular prior.
DEM (dual-branch encoding module) - a main branch (convolution + Transformer) encodes the original image, and a prior branch (purely convolutional) encodes the Frangi prior.
CGF (cross-gated fusion module) - two independent gating maps are generated from the two branches and applied as cross-gating at four scales before decoding.
LBGT (boundary-guided topological loss) - a skeleton-based topological loss whose precision and sensitivity terms are weighted by external distance fields.
The repository also provides the baseline models used in the paper: U-Net, ResUNet, AttUNet, nnU-Net, Swin-Unet, and TransUNet.

Repository structure
代码块


.
├── main/
│   ├── train.py                  # training entry point
│   ├── test.py                   # inference / evaluation entry point
│   ├── configs/
│   │   ├── config.py             # default configuration (yacs)
│   │   └── my_generated_config.yaml
│   └── data/
│       ├── build.py              # dataloaders
│       └── dataset.py            # datasets and augmentation
├── models/
│   ├── build.py                  # model factory
│   ├── utils.py
│   └── models/
│       ├── fpdp_unet.py          # FPDP-Net implementation (class TCANet)
│       ├── vit.py                # Transformer encoder
│       ├── unet.py
│       ├── res_unet.py
│       ├── att_unet.py
│       ├── nnunet2d.py
│       ├── swin_unet.py
│       └── transunet.py
├── losses/
│   └── losses.py                 # CE, Dice, LBGT (and cbDice for ablations)
├── utils/
│   ├── frangi_prior.py           # FEM: Frangi prior generation
│   ├── cldice.py                 # clDice
│   ├── metrics.py                # evaluation metrics
│   ├── Post_processing.py        # skeleton pruning used by the tester
│   └── helpers.py
├── trainer.py
├── tester.py
├── optimizer.py
├── lr_scheduler.py
├── requirements.txt
└── LICENSE
Requirements
Python 3.12
PyTorch >= 2.2 with CUDA (a matching CUDA build)
See requirements.txt for the full list
bash


# install PyTorch for your CUDA driver first (example for CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
Training was performed on an NVIDIA GeForce RTX 4070 Ti SUPER (16 GB).

Data preparation
The experiments use two public datasets:

DIAS - intracranial artery segmentation in DSA sequences (120 sequences from 60 patients)
DSCA - digital subtraction angiography sequence dataset (224 sequences from 58 patients)
Please obtain them from the original publications/releases. Keep the 310 sequences containing 4-11 frames and convert the frames to 800 x 800 PNG images. The sequence-level split used in the paper is 200 / 50 / 60 for training / validation / testing.

Expected folder layout:

代码块


data/
└── DIAS/
    ├── training/
    │   ├── images/          # image_s*.png
    │   ├── labels/          # label_s*.png
    │   └── images_frangi1/  # Frangi priors with the same file names
    ├── validation/
    │   ├── images/
    │   ├── labels/
    │   └── images_frangi1/
    └── test/
        ├── images/
        ├── labels/
        └── images_frangi1/
Notes:

Images and labels are matched by the identifier after the first underscore, e.g. image_s42.png <-> label_s42.png. The test loader also accepts raw*.png with gt*.png.
The Frangi prior of an image must have the same file name and reside in <images folder>_frangi1.
Generate the Frangi priors:

bash


python utils/frangi_prior.py --src data/DIAS/training/images
# default output: data/DIAS/training/images_frangi1
Use --sigmas 0.6 1.0 1.5 2.0 3.0 to override the default Gaussian scales.

Then set the dataset paths and output directory in main/configs/my_generated_config.yaml (the shipped paths are Windows placeholders).

Training
Edit main/configs/my_generated_config.yaml: dataset paths, SAVE_DIR, and MODEL_PATH (used by testing).
Run:
bash


python main/train.py --cfg main/configs/my_generated_config.yaml
Useful options:

Option	Description
--cfg	configuration file
--tag	experiment tag appended to the run name
--model_type	model name (default TCANet)
-bs	batch size
--resume	resume from final_checkpoint.pth
--wandb_mode online	enable online Weights & Biases logging
The default setup follows the paper: 64 x 64 patches, batch size 256, AdamW (learning rate 5e-4, weight decay 0.01), at most 100 epochs, a 10-epoch warm-up followed by cosine annealing, and early stopping. Training augmentation includes random cropping, horizontal flipping, rotation within +/-15 degrees, and random contrast adjustment.

Checkpoints are written to <SAVE_DIR>/<tag>_<timestamp>/ (best_model.pth and final_checkpoint.pth). Logging uses Weights & Biases in offline mode by default.

Evaluation
bash


python main/test.py --cfg main/configs/my_generated_config.yaml \
    --model_path <SAVE_DIR>/<run_dir> --checkpoint best --test_name dias
--model_path is the run directory that contains best_model.pth / final_checkpoint.pth.
Test images are tiled into 64 x 64 patches with stride 32; overlapping patch predictions are averaged.
Predictions, colour-coded error maps, and metric CSV files are written to <parent of SAVE_DIR>/save_results/<run_dir>[_<test_name>]/.
Metrics: DSC, Acc, Sen, Spe, IoU, AUC, clDice, and vessel connectivity (VC).

Configuration reference
Key	Description
DATASET.INPUT_MODE	frangi (image + prior, default), rawraw (image duplicated, Raw-Raw ablation), or raw (single channel, baselines)
MODEL.TYPE	TCANet (FPDP-Net) or a baseline: UNet, Res_UNet, Att_UNet, nnUNet2D, SwinUNet2D, TransUNet
MODEL.FUSION	cgf (cross-gated fusion, default) or cat (concatenation baseline)
DATASET.PATCH_SIZE	training patch size, default [64, 64]
DATASET.STRIDE	sliding-window stride at test time, default 32
DATASET.NUM_EACH_EPOCH	number of random samples per epoch
DATALOADER.BATCH_SIZE	batch size
TRAIN.EPOCHS	maximum number of epochs
For the single-channel baselines use DATASET.INPUT_MODE: raw and MODEL.IN_CHANNELS: 1. For the Raw-Raw ablation use DATASET.INPUT_MODE: rawraw.

Model weights
Pretrained FPDP-Net checkpoints for DIAS and DSCA: [TODO: add download link]

Citation
If you find this repository useful, please cite our paper:

bibtex


@article{wang2026fpdpnet,
  title   = {FPDP-Net: A Frangi Prior-Guided Dual-Branch Parallel Segmentation Network for Accurate Cerebral Vessel Segmentation in DSA},
  author  = {Wang, Hao and Guo, Hongyu and Li, Chenyu and Hou, Xianchao and Yuan, Xiaodong},
  journal = {IEEE Transactions on Medical Imaging},
  year    = {2026}
}
The entry will be updated once the paper is accepted.

License
This project is released under the Apache License 2.0; see LICENSE.

Acknowledgements
The DIAS and DSCA datasets are released by their original authors; please follow their terms of use.
The loss implementation in losses/losses.py builds on the Dice/CE utilities of nnU-Net and the cbDice formulation (Shi et al., MICCAI 2024).
Frangi filtering uses skimage.filters.frangi.
This repository is intended for research use only. It is not a medical device and must not be used for clinical decision-making.
