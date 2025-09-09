
import torch, torch.nn as nn
from .spatial import SpatialTransformer
from .temporal import TemporalDeformableTransformerEncoder, TemporalQueryEncoder, TemporalDeformableTransformerDecoder

class TransVOD(nn.Module):
    def __init__(self, num_classes=91, num_queries=100, backbone_name='resnet50',
                 d_model=256, n_heads=8, n_points=4,
                 tqe_layers=2, tqe_topk=(80,40), tdtd_layers=3):
        super().__init__()
        self.spatial = SpatialTransformer(d_model, num_queries, num_classes, backbone_name, dec_layers=6)
        self.tdte    = TemporalDeformableTransformerEncoder(d_model, n_heads, n_points, n_frames=3)
        self.tqe     = TemporalQueryEncoder(d_model, tqe_layers, tqe_topk)
        self.tdtd    = TemporalDeformableTransformerDecoder(d_model, n_heads, n_points, num_classes, num_layers=tdtd_layers)

    def forward(self, video_tensor):
        B, T, _, _, _ = video_tensor.shape
        mid = T // 2
        mem_maps, mem_tokens, ref_grids = [], [], []
        for t in range(T):
            st = self.spatial(video_tensor[:, t])
            mem_maps.append(st["memory_map"])
            mem_tokens.append(st["memory_tokens"])
            ref_grids.append(st["ref_grid_tokens"])
        spatial_outputs_mid = self.spatial(video_tensor[:, mid])["spatial_outputs"]

        frames_for_tdte = []
        if mid-1 >= 0: frames_for_tdte.append(mem_maps[mid-1])
        frames_for_tdte.append(mem_maps[mid])
        if mid+1 < T: frames_for_tdte.append(mem_maps[mid+1])
        e_temp_tok  = self.tdte(mem_tokens[mid], frames_for_tdte, ref_grids[mid])
        e_temp_map  = e_temp_tok.permute(1,2,0).contiguous().view_as(mem_maps[mid])

        q_curr = self.spatial.query_embed.weight.unsqueeze(1).repeat(1, B, 1)
        q_refs = torch.cat([self.spatial.query_embed.weight.unsqueeze(1).repeat(1, B, 1)
                            for t in range(T) if t != mid], dim=0)
        with torch.no_grad():
            confs = []
            for t in range(T):
                if t == mid: continue
                cs = self.spatial(video_tensor[:, t])["spatial_outputs"]["pred_logits"]
                confs.append(cs.softmax(-1)[..., :-1].max(-1).values.permute(1,0))
            s_refs = torch.cat(confs, dim=0) if len(confs)>0 else torch.zeros(1, B, device=video_tensor.device)
        q_temp = self.tqe(q_curr, q_refs, s_refs)
        temporal_outputs = self.tdtd(q_temp, e_temp_map)
        return {"temporal": temporal_outputs, "spatial": spatial_outputs_mid}
