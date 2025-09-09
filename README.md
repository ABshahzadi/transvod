
# TransVOD & TransVOD++ (Modular PyTorch)

This repo contains a modular implementation of **TransVOD** (base) and **TransVOD++** (QRF + HQM + per-stage TDTD).

## System Setup
- **GPU:** single NVIDIA RTX 4090 (16GB VRAM)
- **RAM:** 16GB
- **Software:** PyTorch 2.x, **CUDA 12**, **cuDNN 9**
- **AMP:** mixed precision **enabled**
- **Reproducibility:** random seeds fixed (`--seed`), and non-deterministic cuDNN ops **disabled**

## Install
```bash
pip install -e .
```

## Train
```bash
# Base TransVOD
python -m transvod.scripts.train --data-root /path/to/root --variant transvod --epochs 50 --batch-size 1 --amp --seed 42

# TransVOD++
python -m transvod.scripts.train --data-root /path/to/root --variant transvodpp --epochs 50 --batch-size 1 --amp --seed 42
```

## Evaluate (AP@0.1 / AP@0.3 / AP@0.5)
```bash
python -m transvod.scripts.eval_ap_multi --data-root /path/to/root --variant transvodpp
```

## Dataset layout
```
<data-root>/
├─ obj.names                 # class names, one per line
└─ train/
   ├─ set1/*.jpg + *.txt     # YOLO-format labels per image
   └─ set2/*.jpg + *.txt
```
