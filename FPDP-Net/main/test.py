import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
import argparse
from loguru import logger
from data import build_test_loader
from tester import Tester
from utils.helpers import load_checkpoint
from configs.config import get_val_config
from models import build_model
import numpy as np
import torch
from torch.utils.data import Dataset
from data import DataLoaderX


class InferencePatchDataset(Dataset):
    """Expose image patches only when image and label patch grids differ."""
    def __init__(self, test_dataset):
        self.img_patch = test_dataset.img_patch

    def __len__(self):
        return len(self.img_patch)

    def __getitem__(self, idx):
        return self.img_patch[idx], torch.empty(0)


def parse_option():
    parser = argparse.ArgumentParser("DIAS_test")
    parser.add_argument('--cfg', type=str, metavar="FILE",
                        help='path to config file')
    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
        default=None,
        nargs='+',
    )
    parser.add_argument('-mp', '--model_path', type=str,
                        default=None, help='path to model.pth')
    parser.add_argument('--checkpoint', choices=['best', 'final'], default='best',
                        help='checkpoint selection within model_path')
    parser.add_argument('--test_name', default=None,
                        help='dataset label appended to the result directory')
    args = parser.parse_args()
    config = get_val_config(args)

    return args, config

def main(config, args):
    run_name = os.path.basename(os.path.normpath(config.MODEL_PATH))
    save_dir = f"{run_name}_{args.test_name}" if args.test_name else run_name
    np.set_printoptions(formatter={'float': '{: 0.4f}'.format}, suppress=True)
    test_loader = build_test_loader(config)
    if len(test_loader.dataset.img_patch) != len(test_loader.dataset.gt_patch):
        test_loader = DataLoaderX(
            InferencePatchDataset(test_loader.dataset),
            batch_size=config.DATALOADER.BATCH_SIZE,
            num_workers=config.DATALOADER.NUM_WORKERS,
            pin_memory=config.DATALOADER.PIN_MEMORY,
            shuffle=False,
            drop_last=False,
        )

    model_checkpoint = load_checkpoint(config.MODEL_PATH, args.checkpoint == 'best')
    config_chk = model_checkpoint["config"]
    model_name = config_chk.MODEL.TYPE
    model, is_2d = build_model(config_chk)
    model.load_state_dict({k.replace('module.', ''): v for k,
                          v in model_checkpoint['state_dict'].items()})
    logger.info(f'\n{model}\n')
    tester = Tester(config=config,
                    test_loader=test_loader,
                    model=model.eval().cuda(),
                    save_dir = save_dir,
                    is_2d=True,
                    model_name=model_name)
    tester.test()


if __name__ == '__main__':

    args, config = parse_option()
    main(config, args)
