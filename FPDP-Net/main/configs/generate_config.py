import os
import yaml
from yacs.config import CfgNode as CN

# ... (前面所有 _C 的定义保持不变) ...

# -----------------------------------------------------------------------------
# Base config files
# -----------------------------------------------------------------------------
_C = CN()
_C.BASE = ['']

_C.DIS = False
_C.WORLD_SIZE = 1
_C.SEED = 1234
_C.AMP = True
_C.EXPERIMENT_ID = "my_dsa_1"
_C.SAVE_DIR = "./runs"
_C.MODEL_PATH = "E:/DIAS/runs/UNet_250801_084506"

_C.WANDB = CN()
_C.WANDB.PROJECT = "CVSS_FSL"
_C.WANDB.TAG = ""
_C.WANDB.MODE = "offline"
# -----------------------------------------------------------------------------
# Data settings
# -----------------------------------------------------------------------------
_C.DATASET = CN()
_C.DATASET.TRAIN_IMAGE_PATH = "E:/DIAS/data/training/images"
_C.DATASET.TRAIN_LABEL_PATH = "E:/DIAS/data/training/labels"
_C.DATASET.VAL_IMAGE_PATH = "E:/DIAS/data/validation/images"
_C.DATASET.VAL_LABEL_PATH = "E:/DIAS/data/validation/labels"
_C.DATASET.TEST_IMAGE_PATH = "E:/DIAS/data/test/images"
_C.DATASET.TEST_LABEL_PATH = "E:/DIAS/data/test/labels"
_C.DATASET.STRIDE = 32
_C.DATASET.PATCH_SIZE = [64 ,64]# <-- 这个元组是问题所在
_C.DATASET.NUM_EACH_EPOCH = 20000
_C.DATASET.WITH_VAL = True

_C.DATALOADER = CN()
_C.DATALOADER.BATCH_SIZE =64
_C.DATALOADER.PIN_MEMORY = True
_C.DATALOADER.NUM_WORKERS = 8

# -----------------------------------------------------------------------------
# Model settings
# -----------------------------------------------------------------------------
_C.MODEL = CN()
_C.MODEL.TYPE = "FR_UNet"

_C.TRAIN = CN()
_C.TRAIN.DO_BACKPROP = False
_C.TRAIN.VAL_NUM_EPOCHS = 1
_C.TRAIN.SAVE_PERIOD = 1
_C.TRAIN.MNT_MODE = "max"
_C.TRAIN.MNT_METRIC = "AUC"
_C.TRAIN.EARLY_STOPPING = 100

_C.TRAIN.EPOCHS = 100
_C.TRAIN.WEIGHT_DECAY = 0.01
_C.TRAIN.WARMUP_EPOCHS = 10
_C.TRAIN.BASE_LR = 5e-4
_C.TRAIN.WARMUP_LR = 5e-7
_C.TRAIN.MIN_LR = 5e-6
# LR scheduler
_C.TRAIN.LR_SCHEDULER = CN()
_C.TRAIN.LR_SCHEDULER.NAME = 'cosine'

# Epoch interval to decay LR, used in StepLRScheduler
_C.TRAIN.LR_SCHEDULER.DECAY_EPOCHS = 30
# LR decay rate, used in StepLRScheduler
_C.TRAIN.LR_SCHEDULER.DECAY_RATE = 0.1

# Optimizer
_C.TRAIN.OPTIMIZER = CN()
_C.TRAIN.OPTIMIZER.NAME = 'adamw'
# Optimizer Epsilon
_C.TRAIN.OPTIMIZER.EPS = 1e-8
# Optimizer Betas
_C.TRAIN.OPTIMIZER.BETAS = (0.9, 0.999)
# SGD momentum
_C.TRAIN.OPTIMIZER.MOMENTUM = 0.9

# --- Your original config.py code ends here ---

# Define the output path for the YAML file
output_dir = "."  # Current directory
yaml_filename = "my_generated_config.yaml"
yaml_filepath = os.path.join(output_dir, yaml_filename)


# Function to convert CfgNode to a dictionary, handling nested structures
def cfg_to_dict(cfg_node):
    """
    Recursively converts a CfgNode object to a dictionary.
    Handles tuples by explicitly marking them as YAML tuples.
    """
    if not isinstance(cfg_node, CN):
        # Handle Python tuples explicitly
        if isinstance(cfg_node, tuple):
            # Use PyYAML's representer for tuples
            # This requires registering a representer or using a custom dumper
            # A simpler way is to force them into a list representation that works,
            # but explicitly marking is better.
            # Let's try converting them to lists first, then we'll see if that's enough.
            # If not, we might need custom representers.
            return list(cfg_node)  # Convert tuple to list for simplicity in YAML
        return cfg_node

    cfg_dict = {}
    for key in cfg_node:
        cfg_dict[key] = cfg_to_dict(cfg_node[key])
    return cfg_dict


# Convert the _C CfgNode to a dictionary
config_as_dict = cfg_to_dict(_C)

# Save the configuration to a YAML file
try:
    with open(yaml_filepath, 'w') as f:
        # Configure yaml.dump to handle Python types correctly for YAML
        # The key is to tell yaml.dump how to represent tuples.
        # We can use represent_tuple to ensure !!python/tuple is used.

        # Create a custom Dumper or representer
        class TupleRepresenter(yaml.SafeDumper):
            def represent_tuple(self, data):
                # Represent tuple as a sequence with !!python/tuple tag
                return self.represent_sequence('tag:yaml.org,2002:python/tuple', data)


        # Use SafeDumper and add the representer
        yaml.dump(config_as_dict, f, default_flow_style=False, sort_keys=False, Dumper=TupleRepresenter)

    print(f"Configuration successfully saved to: {yaml_filepath}")
except Exception as e:
    print(f"An error occurred while saving the YAML file: {e}")
