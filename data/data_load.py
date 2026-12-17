import os

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from model.config import GEOMETRIES


def train_dataloader(args):
    return DataLoader(PETDataset(args, 'train'), batch_size=args.batch_size,
                      shuffle=True, num_workers=args.num_worker, pin_memory=True)


def valid_dataloader(args):
    return DataLoader(PETDataset(args, 'valid'), batch_size=1,
                      shuffle=False, num_workers=args.num_worker, pin_memory=True)


def test_dataloader(args):
    return DataLoader(PETDataset(args, 'test'), batch_size=1,
                      shuffle=False, num_workers=args.num_worker, pin_memory=True)


class PETDataset(Dataset):
    def __init__(self, args, mode):
        self.format = args.data_format
        self.pet_max = args.pet_max
        split = {'train': 'Train', 'valid': 'Valid', 'test': 'Test'}[mode]
        self.input_path = os.path.join(args.data_dir, f'{split}_input{args.dose}.{self.format}')
        self.label_path = os.path.join(args.data_dir, f'{split}_label.{self.format}')
        if self.format == 'h5':
            with h5py.File(self.input_path, 'r') as inputs, h5py.File(self.label_path, 'r') as labels:
                input_shape = inputs['input'].shape
                label_shape = labels['label'].shape
        else:
            input_shape = np.load(self.input_path, mmap_mode='r', allow_pickle=False).shape
            label_shape = np.load(self.label_path, mmap_mode='r', allow_pickle=False).shape

        size = GEOMETRIES[args.geometry][0]
        for path, shape in ((self.input_path, input_shape), (self.label_path, label_shape)):
            if len(shape) not in (3, 4) or shape[0] == 0 or shape[1:] not in ((size, size), (1, size, size)):
                raise ValueError(f'{path}: expected nonempty [N,{size},{size}] or [N,1,{size},{size}], got {shape}')
        if input_shape[0] != label_shape[0]:
            raise ValueError(f'{split}: input/label sample counts differ: {input_shape[0]} != {label_shape[0]}')
        self.length = input_shape[0]

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        # 每个 worker 单独打开文件，投影不在 DataLoader 内做。
        if not hasattr(self, 'inputs'):
            if self.format == 'h5':
                self.inputs = h5py.File(self.input_path, 'r')['input']
                self.labels = h5py.File(self.label_path, 'r')['label']
            else:
                self.inputs = np.load(self.input_path, mmap_mode='r', allow_pickle=False)
                self.labels = np.load(self.label_path, mmap_mode='r', allow_pickle=False)

        label = np.array(self.labels[index], dtype=np.float32, copy=True)
        image = np.array(self.inputs[index], dtype=np.float32, copy=True)
        for item in (label, image):
            if self.format == 'h5':
                np.clip(item, 0, self.pet_max, out=item)
            item /= self.pet_max
        return torch.from_numpy(label.reshape(1, *label.shape[-2:])), torch.from_numpy(image.reshape(1, *image.shape[-2:]))
