
import torch
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone

def build_backbone(name='resnet50', trainable_layers=3):
    return resnet_fpn_backbone(name, pretrained=True, trainable_layers=trainable_layers)

def make_ref_grid(B, H, W, device):
    ys, xs = torch.meshgrid(
        torch.linspace(0.5/H, 1-0.5/H, H, device=device),
        torch.linspace(0.5/W, 1-0.5/W, W, device=device),
        indexing='ij'
    )
    grid = torch.stack([xs, ys], dim=-1).view(1, H*W, 2).repeat(B,1,1)
    return grid

def to_grid(norm_xy):
    return norm_xy * 2.0 - 1.0
