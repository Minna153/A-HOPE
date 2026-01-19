from typing import List, OrderedDict

import torch
import torch.nn as nn
from torch import cat

from model.attention import AttentionNetwork

def orthogonal_init(layer, gain=1.0):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0)

class Network(nn.Module):
    def __init__(self, layers: list, orthogonal_init: bool = True):
        super().__init__()
        self.net = nn.Sequential(OrderedDict(layers))
        if orthogonal_init:
            self.orthogonal_init()

    def orthogonal_init(self):
        i = 0
        for layer_name, layer in self.net.state_dict().items():
            # The output layer is specially dealt
            gain = 1 if i < len(self.net.state_dict()) - 2 else 0.01
            if layer_name.endswith("weight"):
                nn.init.orthogonal_(layer, gain=gain)
            elif layer_name.endswith("bias"):
                nn.init.constant_(layer, 0)

    def forward(self, x):
        out = self.net(x)
        return out

class MultiObsEmbedding(nn.Module):
    """
    Feature fusion network for multiple observations.
    Simplifies the input features (Lidar and Geometric relationship) and fuses them.
    """
    def __init__(self, configs):
        super().__init__()
        embed_size = configs['embed_size']
        hidden_size = configs['hidden_size']
        activate_func = [nn.LeakyReLU(), nn.Tanh()][configs['use_tanh_activate']]
        
        self.use_action_mask = False if configs.get('action_mask_shape') is None else True
        self.use_attention = False if configs.get('attention_configs') is None else True
        self.input_action = 'input_action_dim' in configs and configs['input_action_dim'] > 0

        # Feature Extraction Layers
        if configs.get('lidar_shape') is not None:
            self.embed_lidar = self._make_embed_layer(configs['lidar_shape'], embed_size, configs['n_embed_layers'], activate_func)

        if configs.get('target_shape') is not None:
            self.embed_tgt = self._make_embed_layer(configs['target_shape'], embed_size, configs['n_embed_layers'], activate_func)
            
        if self.use_action_mask:
            self.embed_am = self._make_embed_layer(configs['action_mask_shape'], embed_size, configs['n_embed_layers'], activate_func)

        if self.input_action:
            self.embed_action = self._make_embed_layer(configs['input_action_dim'], embed_size, configs['n_embed_layers'], activate_func)

        # Fusion Layer
        num_modal = configs['n_modal']
        if not self.use_attention:
            if configs['n_hidden_layers'] == 1:
                layers = [nn.Linear(num_modal * embed_size, configs['output_size'])]
            else:
                layers = [nn.Linear(num_modal * embed_size, hidden_size), activate_func]
                for _ in range(configs['n_hidden_layers'] - 2):
                    layers.append(nn.Linear(hidden_size, hidden_size))
                    layers.append(activate_func)
                layers.append(nn.Linear(hidden_size, configs['output_size']))
            self.net = nn.Sequential(*layers)
        else:
            attention_configs = configs['attention_configs']
            self.net = AttentionNetwork(
                embed_size,
                attention_configs['depth'],
                attention_configs['heads'],
                attention_configs['dim_head'],
                attention_configs['mlp_dim'],
                num_modal,
                attention_configs['hidden_dim'],
                configs['output_size'],
            )
        
        self.output_layer = nn.Tanh() if configs.get('use_tanh_output') else None
        self.orthogonal_init()

    def _make_embed_layer(self, input_dim, output_dim, num_layers, activate_func):
        layers = [nn.Linear(input_dim, output_dim)]
        for _ in range(num_layers - 1):
            layers.append(activate_func)
            layers.append(nn.Linear(output_dim, output_dim))
        return nn.Sequential(*layers)

    def orthogonal_init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        # Adjust gain for output layer if needed
        if hasattr(self.net, '__iter__'):
            for m in list(self.net.modules())[-2:]:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=0.01)

    def forward(self, x: dict):
        """
        Args:
            x: dictionary containing 'lidar', 'target', and optionally 'action_mask'/'action'
        """
        features = []
        if hasattr(self, 'embed_lidar'):
            features.append(self.embed_lidar(x['lidar']))
        if hasattr(self, 'embed_tgt'):
            features.append(self.embed_tgt(x['target']))
        if self.use_action_mask:
            features.append(self.embed_am(x['action_mask']))
        if self.input_action:
            features.append(self.embed_action(x['action']))

        if self.use_attention:
            embed = torch.stack(features, dim=1)
        else:
            embed = torch.cat(features, dim=1)
            
        out = self.net(embed)
        if self.output_layer is not None:
            out = self.output_layer(out)
        return out



class ConvBlock(nn.Module):
    """
    Deprecated: Convolutional block for BEV processing.
    """
    def __init__(self, *args, **kwargs):
        super().__init__()
        pass
    
    def forward(self, x):
        return x

class ImgEncoder(nn.Module):
    """
    Deprecated: Image encoder for BEV processing.
    """
    def __init__(self, *args, **kwargs):
        super().__init__()
        pass
    
    def forward(self, x):
        return x, x

    

class ActionMask(nn.Module):
    """Placeholder for action mask if needed in network"""
    pass
