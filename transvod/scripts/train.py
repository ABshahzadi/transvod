
import argparse, torch, random, numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from ..transforms.resize import Resize
from ..data.dataset import DetectionDataset
from ..models.build import build_model_and_criterion

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def collate(batch):
    videos, targets = zip(*batch)
    videos = torch.stack(videos, dim=0)  # [B,T,C,H,W]
    return videos, list(targets)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', type=str, required=True)
    p.add_argument('--variant', type=str, default='transvod')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--amp', action='store_true', help='Enable PyTorch AMP mixed precision')
    p.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    set_seed(args.seed)

    transform = transforms.Compose([
        Resize(800, 1333),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

    train_set = DetectionDataset(root=args.data_root, train=True, transform=transform, sequence_length=5)
    num_classes = len(train_set.classes)
    model, criterion = build_model_and_criterion(num_classes=num_classes, num_queries=300 if args.variant.lower().startswith('transvodpp') else 100, variant=args.variant)
    model.to(args.device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=collate)

    model.train()
    for epoch in range(args.epochs):
        for i, (videos, targets) in enumerate(loader):
            videos = videos.to(args.device)
            targets = [{k: v.to(args.device) if torch.is_tensor(v) else v for k,v in t.items()} for t in targets]
            with torch.cuda.amp.autocast(enabled=args.amp):
                outputs = model(videos)
                loss_dict = criterion(outputs, targets)
                loss = loss_dict["loss_total"]
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if i % 10 == 0:
                print(f"Epoch {epoch} Iter {i}: total={loss.item():.4f} spatial={loss_dict['loss_spatial'].item():.4f} temporal={loss_dict['loss_temporal'].item():.4f}")
    print("Training done.")

if __name__ == "__main__":
    main()
