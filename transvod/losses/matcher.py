
import torch, torch.nn as nn
from scipy.optimize import linear_sum_assignment
from .box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh, generalized_box_iou

class HungarianMatcher(nn.Module):
    def __init__(self, cost_class=2.0, cost_bbox=5.0, cost_giou=2.0, num_classes=91):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.num_classes = num_classes

    @torch.no_grad()
    def forward(self, outputs, targets):
        bs, num_queries = outputs["pred_logits"].shape[:2]
        out_prob = outputs["pred_logits"].softmax(-1)
        out_bbox = outputs["pred_boxes"]
        out_bbox_xyxy = box_cxcywh_to_xyxy(out_bbox.view(-1,4)).view(bs, num_queries, 4)

        indices = []
        for b in range(bs):
            tgt_ids = targets[b]["labels"]
            tgt_bbox = targets[b]["boxes"]
            if tgt_bbox.numel() == 0:
                indices.append((torch.as_tensor([], dtype=torch.int64), torch.as_tensor([], dtype=torch.int64)))
                continue

            prob = out_prob[b]
            cost_class = -prob[:, tgt_ids]
            pb = out_bbox[b]
            tb = box_xyxy_to_cxcywh(tgt_bbox)
            cost_bbox = torch.cdist(pb, tb, p=1)
            giou = generalized_box_iou(out_bbox_xyxy[b], tgt_bbox)
            cost_giou = -giou

            C = self.cost_class * cost_class + self.cost_bbox * cost_bbox + self.cost_giou * cost_giou
            C = C.cpu()
            idx_q, idx_t = linear_sum_assignment(C)
            indices.append((torch.as_tensor(idx_q, dtype=torch.int64),
                            torch.as_tensor(idx_t, dtype=torch.int64)))
        return indices
