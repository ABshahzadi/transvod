
import torch
import torch.nn as nn
from torchvision.ops import roi_align
from .spatial import SpatialTransformer, MLP
from .temporal import TemporalDeformableTransformerEncoder, TemporalQueryEncoder, TemporalDeformableTransformerDecoder

def cxcywh_to_xyxy(x):
    cx, cy, w, h = x.unbind(-1)
    return torch.stack([cx-0.5*w, cy-0.5*h, cx+0.5*w, cy+0.5*h], dim=-1)

def norm_to_feat_xyxy(boxes_norm, Hf, Wf):
    x1y1x2y2 = boxes_norm.clone()
    x1y1x2y2[..., 0::2] = x1y1x2y2[..., 0::2] * Wf
    x1y1x2y2[..., 1::2] = x1y1x2y2[..., 1::2] * Hf
    return x1y1x2y2

class QRF(nn.Module):
    def __init__(self, d_model=256, roi_channels=256, roi_size=3):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, num_heads=8, batch_first=False)
        self.roi_proj  = nn.Linear(roi_channels * roi_size * roi_size, d_model)
        self.gate_mlp  = MLP(d_model * 2, d_model, d_model, 2)
        self.out_norm  = nn.LayerNorm(d_model)
        self.roi_size  = roi_size

    def forward(self, queries, roi_feats):
        Nq, B, C = queries.shape
        q_sa, _ = self.self_attn(queries, queries, queries)
        B2, Nq2, C2, H, W = roi_feats.shape
        assert (B2 == B) and (Nq2 == Nq)
        rf = roi_feats.view(B, Nq, C2*H*W)
        rf = self.roi_proj(rf).permute(1,0,2).contiguous()
        gate = torch.sigmoid(self.gate_mlp(torch.cat([q_sa, rf], dim=-1)))
        return self.out_norm(queries + gate * rf)

class QFH(nn.Module):
    def __init__(self, d_model=256, num_classes=91):
        super().__init__()
        self.temp_cls_head = nn.Linear(d_model, num_classes)

    def forward(self, q_curr, q_refs, logits_curr_spatial, logits_refs_spatial, k, step_id):
        B = q_curr.shape[1]
        if step_id == 0:
            curr_scores = logits_curr_spatial.softmax(-1)[..., :-1].max(-1).values
            refs_scores = logits_refs_spatial.softmax(-1)[..., :-1].max(-1).values
        else:
            curr_scores = self.temp_cls_head(q_curr.permute(1,0,2)).softmax(-1)[..., :-1].max(-1).values
            refs_scores = self.temp_cls_head(q_refs.permute(1,0,2)).softmax(-1)[..., :-1].max(-1).values
        curr_sel, refs_sel = [], []
        for b in range(B):
            k_c = min(k, q_curr.shape[0]); k_r = min(k, q_refs.shape[0])
            ic = torch.topk(curr_scores[b], k=k_c).indices
            ir = torch.topk(refs_scores[b], k=k_r).indices
            curr_sel.append(q_curr[ic, b:b+1, :])
            refs_sel.append(q_refs[ir, b:b+1, :])
        return torch.cat(curr_sel, 1), torch.cat(refs_sel, 1)

class TransVODPP(nn.Module):
    def __init__(self, num_classes=91, num_queries=300, backbone_name='resnet50',
                 d_model=256, n_heads=8, n_points=4, tqe_topk=(200,120,80), roi_size=3):
        super().__init__()
        self.spatial = SpatialTransformer(d_model, num_queries, num_classes, backbone_name, dec_layers=6)
        self.tdte    = TemporalDeformableTransformerEncoder(d_model, n_heads, n_points, n_frames=3)
        self.tdtd    = TemporalDeformableTransformerDecoder(d_model, n_heads, n_points, num_classes, num_layers=1)
        self.qrf     = QRF(d_model=d_model, roi_channels=d_model, roi_size=roi_size)
        self.qfh     = QFH(d_model=d_model, num_classes=num_classes+1)
        self.tqe     = TemporalQueryEncoder(d_model, num_layers=len(tqe_topk), topk_schedule=tqe_topk)
        self.roi_size= roi_size

    def _roi_features(self, memory_map, boxes_cxcywh):
        B, C, Hf, Wf = memory_map.shape
        xyxy = norm_to_feat_xyxy(cxcywh_to_xyxy(boxes_cxcywh), Hf, Wf)
        rois = []
        for b in range(B):
            bb = xyxy[b]
            idx = torch.full((bb.shape[0], 1), float(b), device=bb.device)
            rois.append(torch.cat([idx, bb], dim=1))
        rois = torch.cat(rois, 0)
        pooled = roi_align(memory_map, rois, output_size=(self.roi_size, self.roi_size),
                           spatial_scale=1.0, aligned=True)
        return pooled.view(B, -1, C, self.roi_size, self.roi_size)

    def forward(self, video_tensor):
        device = video_tensor.device
        B, T, _, _, _ = video_tensor.shape
        mid = T // 2

        mem_maps, mem_tokens, ref_grids, spat_logits, spat_boxes = [], [], [], [], []
        for t in range(T):
            st = self.spatial(video_tensor[:, t])
            mem_maps.append(st["memory_map"])
            mem_tokens.append(st["memory_tokens"])
            ref_grids.append(st["ref_grid_tokens"])
            spat_logits.append(st["spatial_outputs"]["pred_logits"])
            spat_boxes.append(st["spatial_outputs"]["pred_boxes"])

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

        roi_curr = self._roi_features(mem_maps[mid], spat_boxes[mid])
        roi_refs_list = [self._roi_features(mem_maps[t], spat_boxes[t]) for t in range(T) if t != mid]
        roi_refs = torch.cat(roi_refs_list, dim=1) if len(roi_refs_list) else                    roi_curr.new_zeros((B, 1, roi_curr.shape[2], self.roi_size, self.roi_size))

        q_curr = self.qrf(q_curr, roi_curr)
        q_refs = self.qrf(q_refs, roi_refs)

        refs_logits = torch.cat([spat_logits[t] for t in range(T) if t != mid], dim=1)                       if len(roi_refs_list) else spat_logits[mid].new_zeros((B,1,spat_logits[mid].shape[-1]))

        aux_outputs = []
        q = q_curr
        for step_id, topk in enumerate(self.tqe.tks):
            q_c_k, q_r_k = self.qfh(q, q_refs, spat_logits[mid], refs_logits, k=topk, step_id=step_id)
            q = self.tqe.self_layers[step_id](q_c_k, q_c_k, q_c_k)[0]
            q, _ = self.tqe.cross_layers[step_id](q, q_r_k, q_r_k)
            q = self.tqe.ffns[step_id](q) + q
            out_step = self.tdtd(q, e_temp_map)
            aux_outputs.append(out_step)

        final_out = aux_outputs[-1]
        final = {"pred_logits": final_out["pred_logits"],
                 "pred_boxes":  final_out["pred_boxes"],
                 "aux_outputs": [{"pred_logits": o["pred_logits"], "pred_boxes": o["pred_boxes"]} for o in aux_outputs[:-1]]}
        return {"temporal": final, "spatial": spatial_outputs_mid}
