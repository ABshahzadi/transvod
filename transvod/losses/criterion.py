
import torch, torch.nn as nn, torch.nn.functional as F
from .box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh, generalized_box_iou

def focal_loss_from_logits(logits, targets, alpha=0.25, gamma=2.0):
    num_classes = logits.shape[-1]
    logp = F.log_softmax(logits, dim=-1)
    p = logp.exp()
    onehot = F.one_hot(targets, num_classes=num_classes).float()
    pt = (p * onehot).sum(-1) + 1e-9
    logpt = torch.log(pt)
    alpha_t = onehot * alpha + (1 - onehot) * (1 - alpha)
    alpha_t = alpha_t.sum(-1)
    loss = -alpha_t * (1 - pt) ** gamma * logpt
    return loss

class SetCriterion(nn.Module):
    def __init__(self, matcher, weight_dict={'cls':2.0,'l1':5.0,'giou':2.0},
                 focal_alpha=0.25, focal_gamma=2.0):
        super().__init__()
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    def loss_labels(self, outputs, targets, indices):
        src_logits = outputs["pred_logits"]
        bs, num_queries, num_classes = src_logits.shape
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)], dim=0)
        target_classes = torch.full((bs, num_queries), num_classes-1, dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o
        loss = focal_loss_from_logits(src_logits.flatten(0,1), target_classes.flatten(0,1),
                                      alpha=self.focal_alpha, gamma=self.focal_gamma).mean()
        return self.weight_dict['cls'] * loss

    def loss_boxes(self, outputs, targets, indices):
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs["pred_boxes"][idx]
        target_boxes = torch.cat([t["boxes"][J] for t, (_, J) in zip(targets, indices)], dim=0)
        target_boxes_cxcywh = box_xyxy_to_cxcywh(target_boxes)
        loss_bbox = F.l1_loss(src_boxes, target_boxes_cxcywh, reduction='none').sum() / (src_boxes.shape[0] + 1e-6)
        src_boxes_xyxy = box_cxcywh_to_xyxy(src_boxes)
        giou = generalized_box_iou(src_boxes_xyxy, target_boxes)
        loss_giou = (1.0 - giou).sum() / (src_boxes.shape[0] + 1e-6)
        return self.weight_dict['l1'] * loss_bbox + self.weight_dict['giou'] * loss_giou

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return (batch_idx, src_idx)

    def _loss_single(self, outputs, targets):
        indices = self.matcher(outputs, targets)
        loss = self.loss_labels(outputs, targets, indices) + self.loss_boxes(outputs, targets, indices)
        for aux in outputs.get("aux_outputs", []):
            indices_i = self.matcher(aux, targets)
            loss = loss + self.loss_labels(aux, targets, indices_i) + self.loss_boxes(aux, targets, indices_i)
        return loss

    def forward(self, outputs_all, targets):
        loss_spatial = self._loss_single(outputs_all["spatial"], targets)
        loss_temporal = self._loss_single(outputs_all["temporal"], targets)
        return {"loss_spatial": loss_spatial, "loss_temporal": loss_temporal,
                "loss_total": loss_spatial + loss_temporal}
