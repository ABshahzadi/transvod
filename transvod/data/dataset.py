
import torch, numpy as np, glob, math
from PIL import Image
import torchvision.transforms.functional as F
import torch.utils.data as data

def read_file(path, full_test):
    try:
        with open(path, 'r') as f:
            lines = f.readlines()
    except:
        lines = None
    if lines is None and full_test:
        return [[0.25, 0.25, 0.75, 0.75, -1]]
    if not lines:
        return None
    lines = [line.split(' ') for line in lines if len(line) > 0]
    out_data = []
    for line in lines:
        line_entries = [float(entry) for entry in line]
        line_entries = [line_entries[1], line_entries[2], line_entries[3], line_entries[4], line_entries[0]]
        out_data.append(line_entries)
    return out_data

def read_labels(image_files, full_test):
    labels = []
    for img_path in image_files:
        label_file = img_path.replace('.jpg', '.txt')
        label = read_file(label_file, full_test)
        if label is not None:
            labels.append([img_path, label])
    return labels

def read_sets(path, input_sets=['train/set1','train/set2'], full_test=False):
    all_files = []
    for set_name in input_sets:
        set_path = path + set_name
        image_files = glob.glob(set_path + '/*.jpg')
        all_files.extend(image_files)
    labels = read_labels(all_files, full_test)
    print('length of labels', len(labels))
    return labels

def make_object_lists(rootpath, input_sets=['train/set1','train/set2'], full_test=False):
    with open(rootpath + 'obj.names', 'r') as fil:
        cls_list = fil.read().split('\n')
    cls_list = [name for name in cls_list if len(name) > 0]
    final_labels = read_sets(rootpath, input_sets, full_test)
    return cls_list, final_labels

class DetectionDataset(data.Dataset):
    def __init__(self, root, train=False, input_sets=['train/set1','train/set2'],
                 transform=None, anno_transform=None, full_test=False, sequence_length=5):
        self.train = train
        self.root = root
        self.input_sets = input_sets
        self.transform = transform
        self.anno_transform = anno_transform
        self.classes, self.ids = make_object_lists(self.root, input_sets=input_sets, full_test=full_test)
        self.sequence_length = sequence_length
        self.half_len = sequence_length // 2

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        center_idx = index
        start_idx = max(center_idx - self.half_len, 0)
        end_idx = min(center_idx + self.half_len + 1, len(self.ids))

        seq_imgs = []
        for i in range(start_idx, end_idx):
            img_path = self.ids[i][0]
            try:
                img = Image.open(img_path).convert('RGB')
            except FileNotFoundError:
                img = Image.new('RGB', (224, 224), (0, 0, 0))
            if self.transform is not None:
                img = self.transform(img)
            else:
                img = F.to_tensor(img)
            seq_imgs.append(img)

        while len(seq_imgs) < self.sequence_length:
            pad_img = torch.zeros_like(seq_imgs[-1]) if len(seq_imgs)>0 else torch.zeros(3,800,1333)
            seq_imgs.append(pad_img)

        video_tensor = torch.stack(seq_imgs, dim=0)  # [T,C,H,W]

        annot_info = self.ids[center_idx]
        bbox_info = np.array(annot_info[1])  # [x_center, y_center, w, h, class_id]

        if bbox_info.size == 0:
            boxes = torch.empty((0, 4), dtype=torch.float32)
            labels = torch.empty((0,), dtype=torch.int64)
            areas = torch.empty((0,), dtype=torch.float32)
            iscrowd = torch.empty((0,), dtype=torch.int64)
        else:
            labels = bbox_info[:, 4]
            x1 = bbox_info[:, 0] - bbox_info[:, 2] / 2
            y1 = bbox_info[:, 1] - bbox_info[:, 3] / 2
            x2 = bbox_info[:, 0] + bbox_info[:, 2] / 2
            y2 = bbox_info[:, 1] + bbox_info[:, 3] / 2
            _, height, width = video_tensor[self.half_len].shape if len(seq_imgs)>0 else (3,800,1333)
            x1 *= width; x2 *= width; y1 *= height; y2 *= height
            import numpy as np
            boxes = torch.as_tensor(np.stack([x1, y1, x2, y2], axis=1), dtype=torch.float32)
            areas = (x2 - x1) * (y2 - y1)
            iscrowd = torch.zeros(len(labels), dtype=torch.int64)
        target = {
            "boxes": boxes,
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([center_idx], dtype=torch.int64),
            "area": torch.as_tensor(areas, dtype=torch.float32),
            "iscrowd": torch.as_tensor(iscrowd, dtype=torch.int64)
        }
        return video_tensor, target
