import sys
sys.path.append("..")
import os
WEIGHTS_DIR = "../weights"
os.makedirs(WEIGHTS_DIR, exist_ok=True)
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import copy
import seaborn as sns
# verileri grafiğe/matrix'e dökmek için
from sklearn.metrics import classification_report, confusion_matrix
# src/data.py'dan loader'ları alıyoruz
from src.data import train_loader, valid_loader, test_loader, device, set_seed

class BasicCNN(nn.Module):
    def __init__(self, num_classes=2, dropout=0.2):
        super().__init__()

        # hamallık yapıp tek tek katmanları yazmak yerine sıralı olarak katmanı tanımlıyoruz
        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2)
            )
        # özellikleri ayıştıran katmanımız
        self.features = nn.Sequential(
            conv_block(3, 32),     
            conv_block(32, 64),    
            conv_block(64, 128),   
            conv_block(128, 128),  
        )
        # sınıflandırma yapacak olan katmanımız
        self.classifier = nn.Sequential(
            nn.Flatten(),                  
            nn.Linear(128 * 6 * 6, 128),   
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),           
            nn.Linear(128, num_classes)   
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
            
EPOCHS = 15
LR = 1e-3
WEIGHT_DECAY = 5e-4
LABEL_SMOOTHING = 0.1  # overfitting engellemek istiyoruz
USE_AMP = (device == 'cuda')

def train_one_epoch(model, loader, optimizer, scaler):
    model.train()  # dropout açar

    # ortalama kaybı ve doğruluğu hesaplamak için
    total_loss = 0.0
    correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # önceki adımdan kalan gradyanları temizler
        optimizer.zero_grad(set_to_none=True)
        
        # bellek kullanımını ve hesaplama hızını arttırmak için
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=USE_AMP):
            outputs = model(images)
            loss = F.cross_entropy(outputs, labels, label_smoothing=LABEL_SMOOTHING)

        # backward pass ve ağırlık güncelleme burada yapılıyor
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = len(labels)
        # burada batch_size ile çarpmamızın sebebi bir pakette tam bölünmediğinden ötürü aynı sayıda görüntü olmayabilir. ortalama alabilmek için
        total_loss += loss.item() * batch_size
        # sağlıklı/hasta sütunundan en büyüğünü al argmax kullan
        # argmax burada en büyük değerin sütundaki indeksini döndürür buradaki sütunumuzda sıfır sağlıklı bir ise hasta
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total_samples += batch_size

    avg_loss = total_loss / total_samples
    accuracy = correct / total_samples
    return avg_loss, accuracy


# model A1 temel model olduğu için scheduler yok, learning rate sabit
model_a1 = BasicCNN().to(device)
# gradyan inişi olarak tercihimiz adam
optimizer_a1 = torch.optim.AdamW(model_a1.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scaler_a1 = torch.amp.GradScaler('cuda', enabled=USE_AMP)

def validate(model, loader):
    model.eval()  # dropout kapatır

    # ortalama kaybı ve doğruluğu hesaplamak için
    total_loss = 0.0
    correct = 0
    total_samples = 0

    with torch.no_grad():  # gradyan hesaplamasını kapatır
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=USE_AMP):
                outputs = model(images)
                loss = F.cross_entropy(outputs, labels, label_smoothing=0.0)

            batch_size = len(labels)
            # burada batch_size ile çarpmamızın sebebi bir pakette tam bölünmediğinden ötürü aynı sayıda görüntü olmayabilir. ortalama alabilmek için
            total_loss += loss.item() * batch_size
            # sağlıklı/hasta sütunundan en büyüğünü al argmax kullan
            # argmax burada en büyük değerin sütundaki indeksini döndürür buradaki sütunumuzda sıfır sağlıklı bir ise hasta
            predictions = outputs.argmax(dim=1)
            # tahmin ile etiket eşitse correct'e ekle
            correct += (predictions == labels).sum().item()
            total_samples += batch_size

    avg_loss = total_loss / total_samples
    accuracy = correct / total_samples
    return avg_loss, accuracy

PATIENCE = 8
best_val_acc_a1 = 0.0
best_weights_a1 = None
patience_count = 0
# sabır parametresini kod esnekliği ve sonradan epoch sayısı artınca modelin tıkandığı zamanlarda vakit kazanması için ekledik

for epoch in range(1, EPOCHS + 1):
    # eğitim ve doğrulama
    train_loss, train_acc = train_one_epoch(model_a1, train_loader, optimizer_a1, scaler_a1)
    val_loss, val_acc = validate(model_a1, valid_loader)

    # daha iyi bir doğrulama skoru geldi mi kontrol et
    if val_acc > best_val_acc_a1:
        best_val_acc_a1 = val_acc
        best_weights_a1 = copy.deepcopy(model_a1.state_dict())
        patience_count = 0    # yeni rekor geldi sayacı sıfırla
    else:
        patience_count += 1   # gelişme yok sayacı 1 artır

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.3f} Acc: {train_acc:.3f} | "
        f"Val Loss: {val_loss:.3f} Acc: {val_acc:.3f} | "
        f"Patience: {patience_count}/{PATIENCE}"
    )

    # sabır limitine ulaşıldıysa döngüden çık
    if patience_count >= PATIENCE:
        print(f"{PATIENCE} epoch boyunca val_acc artmadı eğitim durduruldu")
        break

model_a1.load_state_dict(best_weights_a1)
torch.save(best_weights_a1, f"{WEIGHTS_DIR}/a1_weights.pth")
print(f"en iyi doğrulama başarısı (Model A1): {best_val_acc_a1:.3f}")

model_a1 = BasicCNN().to(device)
model_a1.load_state_dict(torch.load(f"{WEIGHTS_DIR}/a1_weights.pth", map_location=device, weights_only=True))
model_a1.eval()

y_pred_a1 = []   # tahmin
y_true_a1 = []   # doğrular
y_probs_a1 = []  # olasılıklar

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device, non_blocking=True)

        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=USE_AMP):
            outputs = model_a1(images)

        # training'de ikili çapraz entropi softmax yapıyordu burada kendimiz koyuyoruz
        probs = F.softmax(outputs.float(), dim=1)

        # en yüksek tahmin skoru olan sınıfın indeksini seç
        preds = torch.argmax(probs, dim=1)

        y_pred_a1.extend(preds.cpu().tolist())
        y_true_a1.extend(labels.tolist())
        y_probs_a1.extend(probs[:, 1].cpu().tolist())  # sadece hasta olma olasılığını sakla

# 2. modele geçmeden GPU belleğini temizle
del model_a1
torch.cuda.empty_cache()

class BasicBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()

        # 1. katman - özellik çıkar
        self.conv1 = nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
    
        # 2. katman - özellikleri derinlestir
        self.conv2 = nn.Conv2d(c_out, c_out, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)

        # buranın amacı girişteki bilgiyi ana yolun çıktısıyla toplanabilir hale getirmek
        if stride == 1 and c_in == c_out:
            # boyut ve kanal aynıysa hiç dokunma
            self.shortcut = nn.Identity()
        else:
            # boyut küçüldü (stride=2) veya kanal arttı conv ile girişi yeni şekle uyarla
            self.shortcut = nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out)
            )

    def forward(self, x):
        # sıfırdan yeni değer üretmek yerine, eldeki bilginin üstüne eklenecek ince ayarı (örn. +0.1) öğrenir
        # 1. katman - özellik çıkar
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        # 2. katman - özellikleri derinlestir
        out = self.conv2(out)
        out = self.bn2(out)

        # bilgi kaybını önlemek için ham girişi sonuca ekle
        # öğrenilen fark + eski bilgi -> örn. 0.3 + 0.1 = 0.4
        out = out + self.shortcut(x)

        # aktivasyon
        out = F.relu(out)
        return out

class ResNETStyleCNN(nn.Module):
    def __init__(self, num_classes=2, width=32, p_drop=0.2):
        # num_classes=2 olmasının sebebi hem kod esnekliği hem de label smoothing için
        super().__init__()
        # convolutional katmanlar burada
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True)
        )

        self.stage1 = nn.Sequential(
            BasicBlock(width, width, stride=1),
            BasicBlock(width, width, stride=1)
        )

        self.stage2 = nn.Sequential(
            BasicBlock(width, width*2, stride=2),
            BasicBlock(width*2, width*2, stride=1)
        )

        self.stage3 = nn.Sequential(
            BasicBlock(width*2, width*4, stride=2),
            BasicBlock(width*4, width*4, stride=1)
        )

        self.stage4 = nn.Sequential(
            BasicBlock(width*4, width*8, stride=2),
            BasicBlock(width*8, width*8, stride=1)
        )

        # fully connected layer burada
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p_drop),
            nn.Linear(width*8, num_classes)
        )
        # ağırlık belirleme
        self._init_weights()

    def _init_weights(self):
        # modeldeki tüm katmanları gez conv2d olanların başlangıç ağırlıklarını dengeli ayarla
        # burada kaiming ağırlıklara rastgele değerler dağıtmak yerine dengeli değerler verir
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        x=self.stem(x)
        x=self.stage1(x)
        x=self.stage2(x)
        x=self.stage3(x)
        x=self.stage4(x)
        x=self.head(x)
        return x

EPOCHS = 15
LR = 1e-3
WEIGHT_DECAY = 5e-4           
LABEL_SMOOTHING = 0.1 # overfitting engellemek istiyoruz
USE_AMP = (device == 'cuda')

model = ResNETStyleCNN().to(device)
# gradyan inişi olarak tercihimiz adam
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

# learning rate sabit değişken olmaması için scheduler kullanıyoruz
total_steps = EPOCHS * len(train_loader)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=LR,
    total_steps=total_steps
)

scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)

def train_one_epoch(model, loader, optimizer, scheduler, scaler):
    model.train() # dropout açar

    # ortalama kaybı ve doğruluğu hesaplamak için
    total_loss = 0.0
    correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # önceki adımdan kalan gradyanları temizler
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=USE_AMP):
            outputs = model(images)
            loss = F.cross_entropy(outputs, labels, label_smoothing=LABEL_SMOOTHING)

        # backward pass ve ağırlık güncelleme burada yapılıyor
        scaler.scale(loss).backward()  
        scaler.step(optimizer)         
        scaler.update()                

        # learning rate değişmesi için
        scheduler.step()

        batch_size = len(labels)
        # burada batch_size ile çarpmamızın sebebi bir pakette tam bölünmediğinden ötürü aynı sayıda görüntü olmayabilir. ortalama alabilmek için
        total_loss += loss.item() * batch_size
        # sağlıklı/hasta sütunundan en büyüğünü al argmax kullan
        # argmax burada en büyük değerin sütundaki indeksini döndürür buradaki sütunumuzda sıfır sağlıklı bir ise hasta
        predictions = outputs.argmax(dim=1)             
        correct += (predictions == labels).sum().item()      
        total_samples += batch_size

    avg_loss = total_loss / total_samples
    accuracy = correct / total_samples
    return avg_loss, accuracy

def validate(model, loader):
    model.eval()  # dropout kapatır
    
    # ortalama kaybı ve doğruluğu hesaplamak için
    total_loss = 0.0
    correct = 0
    total_samples = 0

    with torch.no_grad(): # gradyan hesaplamasını kapatır
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=USE_AMP):
                outputs = model(images)
                loss = F.cross_entropy(outputs, labels, label_smoothing=0.0)

            batch_size = len(labels)
            # burada batch_size ile çarpmamızın sebebi bir pakette tam bölünmediğinden ötürü aynı sayıda görüntü olmayabilir. ortalama alabilmek için
            total_loss += loss.item() * batch_size
            # sağlıklı/hasta sütunundan en büyüğünü al argmax kullan
            # argmax burada en büyük değerin sütundaki indeksini döndürür buradaki sütunumuzda sıfır sağlıklı bir ise hasta
            predictions = outputs.argmax(dim=1)
            # tahmin ile etiket eşitse correct'e ekle
            correct += (predictions == labels).sum().item()
            total_samples += batch_size

    avg_loss = total_loss / total_samples
    accuracy = correct / total_samples
    return avg_loss, accuracy

PATIENCE = 8
best_val_acc = 0.0
best_weights = None
patience_count = 0
# sabır parametresini kod esnekliği ve sonradan epoch sayısı artınca modelin tıkandığı zamanlarda vakit kazanması için ekledik

for epoch in range(1, EPOCHS + 1):
    # eğitim ve doğrulama
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, scheduler, scaler)
    val_loss, val_acc = validate(model, valid_loader)

    # daha iyi bir doğrulama skoru geldi mi kontrol et
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_weights = copy.deepcopy(model.state_dict())
        patience_count = 0    # yeni rekor geldi sayacı sıfırla
    else:
        patience_count += 1   # gelişme yok sayacı 1 artır

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.3f} Acc: {train_acc:.3f} | "
        f"Val Loss: {val_loss:.3f} Acc: {val_acc:.3f} | "
        f"Patience: {patience_count}/{PATIENCE}"
    )

    # sabır limitine ulaşıldıysa döngüden çık
    if patience_count >= PATIENCE:
        print(f"{PATIENCE} epoch boyunca val_acc artmadı eğitim durduruldu")
        break

model.load_state_dict(best_weights)
torch.save(best_weights, f"{WEIGHTS_DIR}/a2_weights.pth")
print(f"en iyi doğrulama başarısı (Model A2): {best_val_acc:.3f}")

model = ResNETStyleCNN().to(device)
model.load_state_dict(torch.load(f"{WEIGHTS_DIR}/a2_weights.pth", map_location=device, weights_only=True))
model.eval()

y_pred_a2 = []   # tahmin
y_true_a2 = []   # doğrular
y_probs_a2 = []  # olasılıklar

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device, non_blocking=True)

        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=USE_AMP):
            outputs = model(images)

        # training'de ikili çapraz entropi softmax yapıyordu burada kendimiz koyuyoruz
        probs = F.softmax(outputs.float(), dim=1)

        # en yüksek tahmin skoru olan sınıfın indeksini seç
        preds = torch.argmax(probs, dim=1)

        y_pred_a2.extend(preds.cpu().tolist())
        y_true_a2.extend(labels.tolist())
        y_probs_a2.extend(probs[:, 1].cpu().tolist())  # sadece hasta olma olasılığını sakla

target_names = ["Sağlıklı (0)", "Hasta (1)"]

print("MODEL A1 (BasicCNN)")
print(classification_report(y_true=y_true_a1, y_pred=y_pred_a1, target_names=target_names))

# ilk 5 örneğin gerçeği ve tahmini (Model A1)
for i in range(5):
    print(f"A1 Örnek {i+1} - Gerçek: {y_true_a1[i]} | Tahmin: {y_pred_a1[i]}")

print("MODEL A2 (ResNETStyleCNN)")
print(classification_report(y_true=y_true_a2, y_pred=y_pred_a2, target_names=target_names))

# ilk 5 örneğin gerçeği ve tahmini (Model A2)
for i in range(5):
    print(f"A2 Örnek {i+1} - Gerçek: {y_true_a2[i]} | Tahmin: {y_pred_a2[i]}")

# yan yana Confusion Matrix çizimi
cm_a1 = confusion_matrix(y_true=y_true_a1, y_pred=y_pred_a1)
cm_a2 = confusion_matrix(y_true=y_true_a2, y_pred=y_pred_a2)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.heatmap(
    cm_a1, annot=True, fmt='d', cmap='Greens',
    xticklabels=["0", "1"], yticklabels=["0", "1"], ax=axes[0]
)
axes[0].set_xlabel("Tahmin")
axes[0].set_ylabel("Etiket")
axes[0].set_title("Confusion Matrix - Model A1 (BasicCNN)")

sns.heatmap(
    cm_a2, annot=True, fmt='d', cmap='Purples',
    xticklabels=["0", "1"], yticklabels=["0", "1"], ax=axes[1]
)
axes[1].set_xlabel("Tahmin")
axes[1].set_ylabel("Etiket")
axes[1].set_title("Confusion Matrix - Model A2 (ResNETStyleCNN)")

plt.tight_layout()
plt.show()

