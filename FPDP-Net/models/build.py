import models
import inspect
model_2d = {
    "UNet",
    "nnUNet2D",
    "FR_UNet",
    "Att_UNet",
    "SwinUNet2D",
    "UNet_Nested",
    "MAA_Net",
    "Res_UNet",
    "Multi_res_unet",
    "ResUnetPlus",
    "TCANet",
    "TCANet_CrossSAF",
    "TCANet_MainOnly",
    "TCANet_PriorOnly",
    "TCANet_PriorOnlyViT",
    "TCANetFrangiViT",
    "TransUNet",
}

model_3d = {
    "UNet_3D",
    "FR_UNet_3D",
    "CSNet_3D",
    "Att_UNet_3D",
    "Res_UNet_3D",
    "UNet_Nested_3D",
    "IPN",
    "PSC",
    "SVS_Net",
    "QS_UNet",
    "QS_FRUNet"

}



# def build_model(config):
#     if config.MODEL.TYPE in model_2d:
#         return getattr(models, config.MODEL.TYPE)(
#             num_classes=2,
#             # 🔥 修改：将 fallback 备用值改为 2
#             in_channels=getattr(config.MODEL, 'IN_CHANNELS', 2)
#         ), True
#     else:
#         return getattr(models, config.MODEL.TYPE)(
#             num_classes=2,
#             # 🔥 修改：将 fallback 备用值改为 2
#             in_channels=getattr(config.MODEL, 'IN_CHANNELS', 2)
#         ), False



def build_model(config):
    # 1. 获取模型类本身
    model_class = getattr(models, config.MODEL.TYPE)
    # 2. 读取该模型 __init__ 接受的参数列表
    accepted_params = inspect.signature(model_class).parameters
    # 3. 准备基础参数
    kwargs = {
        'num_classes': 2
    }
    actual_channels = getattr(config.MODEL, 'IN_CHANNELS', 2)
    # 4. 动态判断（升级版）：适配各种常见的通道命名习惯
    if 'in_channels' in accepted_params:
        kwargs['in_channels'] = actual_channels
    elif 'num_channels' in accepted_params:
        kwargs['num_channels'] = actual_channels
    is_2d = config.MODEL.TYPE in model_2d
    return model_class(**kwargs), is_2d

def build_wsl_model(config):
    if config.MODEL.TYPE in model_2d:
        return getattr(models, config.MODEL.TYPE)(
            num_classes=3,
            num_channels=8
        ), True
    elif config.MODEL.TYPE == "UNet_CCT":
        return getattr(models, config.MODEL.TYPE)(
                num_classes=2,
                num_channels=8
            ), True
    else:
        return getattr(models, config.MODEL.TYPE)(
            num_classes=3,
            num_channels=1
        ), False



