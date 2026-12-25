import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import random
import shutil
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms

device = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = device == "cuda"
print("PyTorch", torch.__version__, "| torchvision", torchvision.__version__, "| device:", device)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

KAGGLE_DATASET = "andrewmvd/metastatic-tissue-classification-patchcamelyon"
REQUIRED_DIRS = [
    "camelyonpatch_level_2_split_train_mask",
    "Labels",
    "Metadata",
    "pcam",
]

def ensure_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    eksik = [d for d in REQUIRED_DIRS if not (DATA_DIR / d).is_dir()]
    if not eksik:
        return

    print(f"Eksik veri klasörleri tespit edildi: {eksik}")
    print(f"Kaggle üzerinden indiriliyor: {KAGGLE_DATASET} ...")

    try:
        import kagglehub
    except ImportError as exc:
        raise ImportError(
            "Otomatik indirme için 'kagglehub' paketi gerekli. Kurmak için: pip install kagglehub"
        ) from exc

    indirilen_yol = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    print(f"İndirme tamamlandı: {indirilen_yol}")

    for klasor in eksik:
        kaynak = indirilen_yol / klasor
        hedef = DATA_DIR / klasor
        if not kaynak.exists():
            # Arşiv içi ekstra alt klasör varsa onu ara
            eslesmeler = list(indirilen_yol.rglob(klasor))
            kaynak = eslesmeler[0] if eslesmeler else kaynak

        if not kaynak.exists():
            raise FileNotFoundError(f"İndirilen veride '{klasor}' klasörü bulunamadı: {indirilen_yol}")

        if hedef.exists() or hedef.is_symlink():
            continue

        if os.name != "nt":
            os.symlink(kaynak, hedef)
        else:
            shutil.move(str(kaynak), str(hedef))

    print("Veri klasörleri hazır:", DATA_DIR)

ensure_dataset()

train_img   = str(DATA_DIR / "pcam" / "training_split.h5")
train_label = str(DATA_DIR / "Labels" / "Labels" / "camelyonpatch_level_2_split_train_y.h5")

val_img     = str(DATA_DIR / "pcam" / "validation_split.h5")
val_label   = str(DATA_DIR / "Labels" / "Labels" / "camelyonpatch_level_2_split_valid_y.h5")

test_img    = str(DATA_DIR / "pcam" / "test_split.h5")
test_label  = str(DATA_DIR / "Labels" / "Labels" / "camelyonpatch_level_2_split_test_y.h5")

class DataFramework(Dataset):
    def __init__(self, img_path, label_path, transform=None, mean=None, std=None):
        self.img_path = img_path
        self.images = None  # RAM'i doldurmamak için ilk erişimde açılır

        with h5py.File(label_path, "r") as f:
            self.labels = f["y"][:].squeeze().astype(np.int64)

        self.length = len(self.labels)

        if transform:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transform,
                transforms.ToTensor(),
            ])
        else:
            self.transform = transforms.ToTensor()

        if mean is not None and std is not None:
            self.transform = transforms.Compose([
                self.transform,
                transforms.Normalize(mean=mean, std=std),
            ])

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if self.images is None:
            self.images = h5py.File(self.img_path, "r")["x"]
        img = self.images[idx]
        label = int(self.labels[idx])
        img = self.transform(img)
        return img, label


MEAN = [0.7007563710212708, 0.5383577346801758, 0.6916203498840332]
STD  = [0.23497706651687622, 0.27740922570228577, 0.21289539337158203]

train_aug = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=90),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
])

train_dataset = DataFramework(train_img, train_label, transform=train_aug, mean=MEAN, std=STD)
val_dataset   = DataFramework(val_img,   val_label,   mean=MEAN, std=STD)
test_dataset  = DataFramework(test_img,  test_label,  mean=MEAN, std=STD)

BATCH = 128
NUM_WORKERS = 0 if os.name == "nt" else 2

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    drop_last=True,
)

valid_loader = DataLoader(
    val_dataset,
    batch_size=BATCH,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    drop_last=False,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    drop_last=False,
)