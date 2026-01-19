import numpy as np
import torch

# 设备
IL_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
IL_SEED = 42

# 车辆参数
IL_WHEEL_BASE = 2.8
IL_FRONT_HANG = 0.96
IL_REAR_HANG = 0.93
IL_LENGTH = IL_WHEEL_BASE + IL_FRONT_HANG + IL_REAR_HANG
IL_WIDTH = 1.94
IL_LIDAR_NUM = 120

# 观测与模型参数
IL_USE_IMG = True
IL_USE_ACTION_MASK = False
IL_C_CONV = [4, 8]
IL_SIZE_FC = [256]
IL_ATTENTION_CONFIG = {
    'depth': 1,
    'heads': 8,
    'dim_head': 32,
    'mlp_dim': 128,
    'hidden_dim': 128,
}
IL_USE_ATTENTION = True

IL_ACTOR_CONFIGS = {
    'n_modal': 2 + int(IL_USE_IMG),
    'lidar_shape': IL_LIDAR_NUM,
    'target_shape': 5,
    'action_mask_shape': None,
    'img_shape': (3, 64, 64) if IL_USE_IMG else None,
    'output_size': 2,
    'embed_size': 128,
    'hidden_size': 256,
    'n_hidden_layers': 3,
    'n_embed_layers': 2,
    'img_conv_layers': IL_C_CONV,
    'img_linear_layers': IL_SIZE_FC,
    'k_img_conv': 3,
    'orthogonal_init': True,
    'use_tanh_output': True,
    'use_tanh_activate': True,
    'attention_configs': IL_ATTENTION_CONFIG if IL_USE_ATTENTION else None,
}

IL_CRITIC_CONFIGS = {
    'n_modal': 2 + int(IL_USE_IMG) + int(IL_USE_ACTION_MASK),
    'lidar_shape': IL_LIDAR_NUM,
    'target_shape': 5,
    'action_mask_shape': None,
    'img_shape': (3, 64, 64) if IL_USE_IMG else None,
    'output_size': 1,
    'embed_size': 128,
    'hidden_size': 256,
    'n_hidden_layers': 3,
    'n_embed_layers': 2,
    'img_conv_layers': IL_C_CONV,
    'img_linear_layers': IL_SIZE_FC,
    'k_img_conv': 3,
    'orthogonal_init': True,
    'use_tanh_output': False,
    'use_tanh_activate': True,
    'attention_configs': IL_ATTENTION_CONFIG if IL_USE_ATTENTION else None,
}
