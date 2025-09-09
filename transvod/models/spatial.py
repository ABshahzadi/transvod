
import torch, torch.nn as nn, torch.nn.functional as F
from ..utils.misc import build_backbone, make_ref_grid
from ..utils.position import PositionEmbeddingSine2D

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
                x = F.relu(x, inplace=True)
        return x

class SpatialTransformer(nn.Module):
    def __init__(self, hidden_dim=256, num_queries=100, num_classes=91, backbone_name='resnet50', dec_layers=6):
        super().__init__()
        self.backbone = build_backbone(backbone_name, trainable_layers=3)
        self.input_proj = nn.Conv2d(self.backbone.out_channels, hidden_dim, kernel_size=1)
        self.pos = PositionEmbeddingSine2D(num_pos_feats=hidden_dim//2)

        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=8, batch_first=False)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=6)

        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.dec_layers = nn.ModuleList([nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=8, batch_first=False) for _ in range(dec_layers)])
        self.class_embed = nn.Linear(hidden_dim, num_classes + 1)
        self.bbox_embed  = MLP(hidden_dim, hidden_dim, 4, 3)

    def forward(self, images):
        feats = self.backbone(images)['0']
        feats = self.input_proj(feats)
        B, C, Hf, Wf = feats.shape

        pos = self.pos(B, Hf, Wf, feats.device)
        src = feats.flatten(2).permute(2,0,1)
        src = src + pos.permute(1,0,2)

        mem = self.encoder(src)
        memory_map = mem.permute(1,2,0).contiguous().view(B, C, Hf, Wf)
        ref_grid_tokens = make_ref_grid(B, Hf, Wf, feats.device)

        q = self.query_embed.weight.unsqueeze(1).repeat(1, B, 1)
        hs = []
        for layer in self.dec_layers:
            q = layer(q, mem)
            hs.append(q)

        outputs_class = [self.class_embed(h) for h in hs]
        outputs_boxes = [self.bbox_embed(h).sigmoid() for h in hs]

        out = {"pred_logits": outputs_class[-1].permute(1,0,2).contiguous(),
               "pred_boxes":  outputs_boxes[-1].permute(1,0,2).contiguous(),
               "aux_outputs": [{"pred_logits": c.permute(1,0,2).contiguous(),
                                "pred_boxes":  b.permute(1,0,2).contiguous()} for c,b in zip(outputs_class[:-1], outputs_boxes[:-1])]}
        return {"memory_map": memory_map, "memory_tokens": mem, "ref_grid_tokens": ref_grid_tokens,
                "spatial_outputs": out}
