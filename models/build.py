import inspect

import models

# Models implemented in this repository (2D).
model_2d = {
    "UNet",
    "nnUNet2D",
    "Att_UNet",
    "SwinUNet2D",
    "Res_UNet",
    "TCANet",
    "TransUNet",
}


def build_model(config):
    model_class = getattr(models, config.MODEL.TYPE)
    accepted_params = inspect.signature(model_class).parameters
    kwargs = {'num_classes': 2}
    actual_channels = getattr(config.MODEL, 'IN_CHANNELS', 2)
    if 'in_channels' in accepted_params:
        kwargs['in_channels'] = actual_channels
    elif 'num_channels' in accepted_params:
        kwargs['num_channels'] = actual_channels
    if 'fusion' in accepted_params:
        kwargs['fusion'] = getattr(config.MODEL, 'FUSION', 'cgf')
    return model_class(**kwargs), config.MODEL.TYPE in model_2d
