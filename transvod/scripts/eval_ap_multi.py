
import argparse, torch
from torch.utils.data import DataLoader
from torchvision import transforms
from ..transforms.resize import Resize
from ..data.dataset import DetectionDataset
from ..models.build import build_model_and_criterion

def collate(batch):
    videos, targets = zip(*batch)
    videos = torch.stack(videos, dim=0)  # [B,T,C,H,W]
    return videos, list(targets)

def cxcywh_to_xyxy(x):
    cx, cy, w, h = x.unbind(-1)
    return torch.stack([cx-0.5*w, cy-0.5*h, cx+0.5*w, cy+0.5*h], dim=-1)

def box_iou(a, b):
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2]-a[:, 0]).clamp(min=0) * (a[:, 3]-a[:, 1]).clamp(min=0)
    area_b = (b[:, 2]-b[:, 0]).clamp(min=0) * (b[:, 3]-b[:, 1]).clamp(min=0)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / (union + 1e-9)

def compute_ap(prec, rec):
    ap = 0.0
    for t in [i/10 for i in range(0,11)]:
        p = prec[rec >= t].max().item() if (rec >= t).any() else 0.0
        ap += p / 11.0
    return ap

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', type=str, required=True)
    p.add_argument('--variant', type=str, default='transvodpp')
    p.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--score-th', type=float, default=0.0)
    args = p.parse_args()

    transform = transforms.Compose([
        Resize(800, 1333),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

    ds = DetectionDataset(root=args.data_root, train=False, transform=transform, sequence_length=5)
    num_classes = len(ds.classes)
    model, _ = build_model_and_criterion(num_classes=num_classes, num_queries=300 if args.variant.lower().startswith('transvodpp') else 100, variant=args.variant)
    model.to(args.device).eval()

    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate)
    all_scores, all_dets, all_gt = [], [], 0

    with torch.no_grad():
        for videos, targets in loader:
            videos = videos.to(args.device)
            outputs = model(videos)
            pred = outputs["temporal"]
            logits = pred["pred_logits"].cpu()  # [B,Nq,C]
            boxes  = pred["pred_boxes"].cpu()   # [B,Nq,4] (cxcywh)
            B = videos.shape[0]
            for b in range(B):
                probs = logits[b].softmax(-1)[..., :-1].max(-1).values
                keep = probs >= args.score_th
                scores = probs[keep]
                pb = cxcywh_to_xyxy(boxes[b][keep])
                H, W = videos.shape[-2], videos.shape[-1]
                gt = targets[b]["boxes"]
                gt_norm = gt / torch.tensor([W, H, W, H])
                all_gt += gt_norm.shape[0]
                for s, bb in zip(scores, pb):
                    all_scores.append(float(s))
                    all_dets.append((bb, gt_norm))

    order = sorted(range(len(all_scores)), key=lambda i: all_scores[i], reverse=True)

    def eval_at_thresh(iou_th):
        tp_count, fp_count = 0, 0
        used = set()
        cum_tp, cum_fp = [], []
        for idx in order:
            bb, gt = all_dets[idx]
            if gt.numel() == 0:
                fp_count += 1
                cum_tp.append(tp_count); cum_fp.append(fp_count); continue
            ious = box_iou(bb.unsqueeze(0), gt).squeeze(0)
            j = int(torch.argmax(ious).item())
            if float(ious[j]) >= iou_th and (id(gt), j) not in used:
                tp_count += 1; used.add((id(gt), j))
            else:
                fp_count += 1
            cum_tp.append(tp_count); cum_fp.append(fp_count)
        import torch as _t
        tp = _t.tensor(cum_tp, dtype=_t.float32)
        fp = _t.tensor(cum_fp, dtype=_t.float32)
        rec = tp / max(1, all_gt)
        prec = tp / _t.clamp(tp + fp, min=1)
        ap = compute_ap(prec, rec)
        return ap, (prec[-1].item() if len(prec)>0 else 0.0), (rec[-1].item() if len(rec)>0 else 0.0)

    ap10, p10, r10 = eval_at_thresh(0.1)
    ap30, p30, r30 = eval_at_thresh(0.3)
    ap50, p50, r50 = eval_at_thresh(0.5)
    print(f"AP@0.1={ap10:.4f} (P={p10:.3f}, R={r10:.3f})  AP@0.3={ap30:.4f} (P={p30:.3f}, R={r30:.3f})  AP@0.5={ap50:.4f} (P={p50:.3f}, R={r50:.3f})")

if __name__ == "__main__":
    main()
