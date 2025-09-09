
import torch, torch.nn as nn, torch.nn.functional as F

class DeformableTemporalAttention(nn.Module):
    def __init__(self, d_model=256, n_heads=8, n_points=4, n_frames=2):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_points = n_points
        self.n_frames = n_frames
        self.head_dim = d_model // n_heads
        self.value_proj = nn.Linear(d_model, d_model)
        self.offset_proj = nn.Linear(d_model, n_heads * n_frames * n_points * 2)
        self.attn_proj   = nn.Linear(d_model, n_heads * n_frames * n_points)
        self.out_proj    = nn.Linear(d_model, d_model)

    def forward(self, query, ref_points, src_list):
        B, Nq, C = query.shape
        L = len(src_list)
        Csrc, H, W = src_list[0].shape[1:]
        vals = []
        for l in range(L):
            v = self.value_proj(src_list[l].permute(0,2,3,1))
            v = v.permute(0,3,1,2).contiguous().view(B, self.n_heads, self.head_dim, H, W)
            vals.append(v)
        offs = self.offset_proj(query).view(B, Nq, self.n_heads, L, self.n_points, 2)
        wlog = self.attn_proj(query).view(B, Nq, self.n_heads, L, self.n_points)
        w = F.softmax(wlog.view(B,Nq,self.n_heads,-1), dim=-1).view(B,Nq,self.n_heads,L,self.n_points)

        ref = (ref_points*2.0 -1.0).unsqueeze(2).unsqueeze(3)
        off = offs.clone()
        off[..., 0] = off[..., 0] / W * 2.0
        off[..., 1] = off[..., 1] / H * 2.0
        samp_locs = ref + off

        acc = 0.0
        for l in range(L):
            grid = samp_locs[:,:,:,l].permute(0,2,1,3,4).contiguous().view(B*self.n_heads, Nq*self.n_points, 1, 2)
            v = vals[l].view(B*self.n_heads, self.head_dim, H, W)
            sampled = F.grid_sample(v, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
            sampled = sampled.squeeze(-1)
            w_l = w[:,:,:,l].permute(0,2,1,3).contiguous().view(B*self.n_heads, Nq*self.n_points)
            sampled = sampled * w_l.unsqueeze(1)
            sampled = sampled.view(B*self.n_heads, self.head_dim, Nq, self.n_points).sum(-1)
            acc = acc + sampled
        acc = acc.view(B, self.n_heads*self.head_dim, Nq).permute(0,2,1).contiguous()
        out = self.out_proj(acc)
        return out
