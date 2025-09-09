
import math, torch, torch.nn as nn

class PositionEmbeddingSine2D(nn.Module):
    def __init__(self, num_pos_feats=128, temperature=10000.0, normalize=True, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = 2*math.pi if scale is None else scale

    def forward(self, B, H, W, device):
        y_embed = torch.arange(1, H+1, device=device).unsqueeze(1).repeat(1, W)
        x_embed = torch.arange(1, W+1, device=device).unsqueeze(0).repeat(H, 1)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (H + eps) * self.scale
            x_embed = x_embed / (W + eps) * self.scale
        dim_t = self.temperature ** (2 * torch.div(torch.arange(self.num_pos_feats, device=device), 2, rounding_mode='floor') / self.num_pos_feats)
        pos_x = x_embed[..., None] / dim_t
        pos_y = y_embed[..., None] / dim_t
        pos_x = torch.stack((pos_x.sin(), pos_x.cos()), dim=-1).flatten(-2)
        pos_y = torch.stack((pos_y.sin(), pos_y.cos()), dim=-1).flatten(-2)
        pos = torch.cat((pos_y, pos_x), dim=-1)
        pos = pos.view(1, H*W, -1).repeat(B,1,1)
        return pos
