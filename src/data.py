from pathlib import Path
import torch 
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.utils.data import Dataset
import torchvision
from torchvision import transforms
import numpy as np
import pandas as pd
import copy, math, random, time
import matplotlib.pyplot as plt
import h5py # .h5 dosyaları için
from PIL import Image
from pathlib import Path

BASE_DIR = Path("data") if Path("data").exists() else Path("../data")

device = 'cuda' if torch.cuda.is_available() else 'cpu'
USE_AMP = device == 'cuda'   
print('PyTorch', torch.__version__, '| torchvision', torchvision.__version__, '| device:', device)

def set_seed(seed=53):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
set_seed()

train_img = BASE_DIR / "pcam/training_split.h5"
train_label = BASE_DIR / "Labels/Labels/camelyonpatch_level_2_split_train_y.h5"

val_img = BASE_DIR / "pcam/validation_split.h5"
val_label = BASE_DIR / "Labels/Labels/camelyonpatch_level_2_split_valid_y.h5"

test_img = BASE_DIR / "pcam/test_split.h5"
test_label = BASE_DIR / "Labels/Labels/camelyonpatch_level_2_split_test_y.h5"

class DataFramework(Dataset):
    def __init__ (self, img_path, label_path, transform = None, mean=None, std=None): # Augmentation yapılıp yapılmadığı ilk başta yok sayılır
        self.transform = transform
        
        # h5 kullanarak görselleri açıyoruz, hepsi array olarak katılıyor
        with h5py.File(img_path, 'r') as f:
            self.images = f['x'][:]

        with h5py.File(label_path, 'r') as f:
            self.labels = f['y'][:].squeeze()

        self.length = len(self.images)
            
        # Burası augmentation kontrolü, augmentation yoksa direkt tensor'e çevriliyor varsa augmentation fonksiyonları ile tensor'e çevrilir
        if transform:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transform,
                transforms.ToTensor()
            ])
        else:
            self.transform = transforms.ToTensor()

        # Sadece mean ve std verildiyse sona normalize ekle
        if mean is not None and std is not None:
            self.transform = transforms.Compose([
                self.transform,
                transforms.Normalize(mean=mean, std=std)
            ])

    def __len__ (self):
        return self.length

    def __getitem__ (self, idx):
        img = self.images[idx]
        label = int(self.labels[idx])
        img = self.transform(img)
        return img, label

train_aug = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=90),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)
])

stat_dataset = DataFramework(train_img, train_label)
stat_loader = DataLoader(stat_dataset, batch_size=128, shuffle=False)

toplam = torch.zeros(3)
kare_toplam = torch.zeros(3)
piksel_sayisi = 0

for images, _ in stat_loader:
    toplam += images.sum(dim=(0, 2, 3))
    kare_toplam += (images ** 2).sum(dim=(0, 2, 3))
    piksel_sayisi += images.shape[0] * images.shape[2] * images.shape[3]

mean = toplam / piksel_sayisi
std = torch.sqrt((kare_toplam / piksel_sayisi) - (mean ** 2))

MEAN = mean.tolist()
STD = std.tolist()

print("MEAN:", MEAN)
print("STD:", STD)

del stat_dataset, stat_loader # Geçici nesneleri temizler

# Çerçeveden verisetleri(nesneleri) oluşturuyoruz
train_dataset = DataFramework(train_img, train_label, train_aug, mean=MEAN, std=STD)
val_dataset   = DataFramework(val_img, val_label, mean=MEAN, std=STD)
test_dataset  = DataFramework(test_img, test_label, mean=MEAN, std=STD)

BATCH = 128

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH,
    shuffle=True,       
    num_workers=0,       
    pin_memory=True,
    drop_last=True
)

valid_loader = DataLoader(
    val_dataset,
    batch_size=BATCH,
    shuffle=False,
    num_workers=0,
    pin_memory=True,
    drop_last=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH,
    shuffle=False,
    num_workers=0,
    pin_memory=True,
    drop_last=True
)