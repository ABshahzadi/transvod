
import torch, torch.nn as nn
from .attention import DeformableTemporalAttention

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        layers = []
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            out_dim = output_dim if i == num_layers - 1 else hidden_dim
            layers.append(nn.Linear(in_dim, out_dim))
        self.layers = nn.ModuleList(layers)
    def forward(self, x):
        for i, l in enumerate(self.layers):
            x = l(x)
            if i < len(self.layers) - 1:
                x = torch.relu(x)
        return x

class TemporalDeformableTransformerEncoder(nn.Module):
    def __init__(self, d_model=256, n_heads=8, n_points=4, n_frames=3):
        super().__init__()
        self.attn = DeformableTemporalAttention(d_model, n_heads, n_points, n_frames)
        self.ffn  = MLP(d_model, d_model, d_model, 2)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, e_curr_tokens, ref_maps, ref_points_tokens):
        q = e_curr_tokens.permute(1,0,2).contiguous()
        out = self.attn(q, ref_points_tokens, ref_maps)
        out = self.ffn(out) + q
        out = self.norm(out)
        return out.permute(1,0,2).contiguous()

class TemporalQueryEncoder(nn.Module):
    def __init__(self, d_model=256, num_layers=2, topk_schedule=(80, 40)):
        super().__init__()
        assert num_layers == len(topk_schedule)
        self.self_layers  = nn.ModuleList([nn.MultiheadAttention(d_model, 8, batch_first=False) for _ in range(num_layers)])
        self.cross_layers = nn.ModuleList([nn.MultiheadAttention(d_model, 8, batch_first=False) for _ in range(num_layers)])
        self.ffns         = nn.ModuleList([MLP(d_model, d_model, d_model, 2) for _ in range(num_layers)])
        self.tks = topk_schedule

    def forward(self, q_curr, q_refs, ref_scores):
        B = q_curr.shape[1]
        q = q_curr
        for layer_id, topk in enumerate(self.tks):
            q_upd = []
            for b in range(B):
                scores_b = ref_scores[:, b]
                k = min(topk, q_refs.shape[0])
                idx = torch.topk(scores_b, k=k, dim=0).indices
                refs_b = q_refs[idx, b:b+1, :]
                refs_b_attn, _ = self.self_layers[layer_id](refs_b, refs_b, refs_b)
                q_b, _         = self.cross_layers[layer_id](q[:, b:b+1, :], refs_b_attn, refs_b_attn)
                q_b = self.ffns[layer_id](q_b) + q[:, b:b+1, :]
                q_upd.append(q_b)
            q = torch.cat(q_upd, dim=1)
        return q

class TemporalDeformableTransformerDecoder(nn.Module):
    def __init__(self, d_model=256, n_heads=8, n_points=4, num_classes=91, num_layers=3):
        super().__init__()
        self.layers = nn.ModuleList([DeformableTemporalAttention(d_model, n_heads, n_points, n_frames=1) for _ in range(num_layers)])
        self.ffns   = nn.ModuleList([MLP(d_model, d_model, d_model, 2) for _ in range(num_layers)])
        self.norms  = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.ref_point_head = nn.ModuleList([nn.Linear(d_model, 2) for _ in range(num_layers)])
        self.class_embed = nn.ModuleList([nn.Linear(d_model, num_classes + 1) for _ in range(num_layers)])
        self.bbox_embed  = nn.ModuleList([MLP(d_model, d_model, 4, 3) for _ in range(num_layers)])

    def forward(self, q_temp, e_temp_map):
        B = e_temp_map.shape[0]
        logits, boxes = [], []
        q = q_temp
        for i, (attn, ffn, norm, rhead, cls, box) in enumerate(zip(self.layers, self.ffns, self.norms, self.ref_point_head, self.class_embed, self.bbox_embed)):
            q_b = q.permute(1,0,2).contiguous()
            ref_pts = torch.sigmoid(rhead(q_b))
            out = attn(q_b, ref_pts, [e_temp_map])
            out = norm(ffn(out) + q_b)
            q = out.permute(1,0,2).contiguous()
            logits.append(cls(out))
            boxes.append(torch.sigmoid(box(out)))
        out = {"pred_logits": logits[-1], "pred_boxes": boxes[-1],
               "aux_outputs": [{"pred_logits": l, "pred_boxes": b} for l,b in zip(logits[:-1], boxes[:-1])]}
        return out
