**Histopatoloji Görüntülerinde Lenf Nodu Metastazı Tespiti: Sıfırdan Evrişimli Ağlar ve ResNet-50 Aktarım Öğrenmesi Karşılaştırması**

Bu depo, **PatchCamelyon (PCam)** histopatoloji veri seti üzerinde lenf nodu metastazı tespiti için temel modellerin (Çoğunluk Sınıfı, Lojistik Regresyon), sıfırdan eğitilen özel CNN mimarilerinin (`BasicCNN`, `ResNETStyleCNN`) ve ImageNet ön eğitimli `ResNet-50` (`IMAGENET1K_V2`) aktarım öğrenmesi senaryolarının (`B1`, `B2`, `B3`) ortak ve sızıntısız bir protokolle karşılaştırılmasını içerir.

* **Ekip Üyeleri:** Utku Kantar, Tanay Altıkoğlu

---

## 1. Depo Yapısı

```text
.
├── src/
│   └── data.py                # Ortak Dataset, normalizasyon, veri artırma ve DataLoader modülü
├── notebooks/
│   ├── 01_Data.ipynb          # Veri yolları, istatistik hesabı, sınıf dengesi ve örnek görseller
│   ├── 02_Baseline.ipynb      # Çoğunluk sınıfı ve 3 tohumlu Lojistik Regresyon temel modelleri
│   ├── 03_Model_A.ipynb       # Sıfırdan BasicCNN (A1) ve ResNETStyleCNN (A2) eğitimi & hata analizi
│   └── 04_Model_B.ipynb       # ResNet-50 aktarım öğrenmesi (B1, B2, B3), özet tablo & hata analizi
├── data/                      # (.h5 veri dosyaları — GitHub 100 MB sınırı nedeniyle depoya eklenmez)
├── weights/                   # (.pth model ağırlıkları — eğitim sırasında otomatik oluşturulur)
├── requirements.txt           # Python kütüphane gereksinimleri
└── README.md                  # Kurulum ve yeniden üretim talimatları
```

---

## 2. Kurulum ve Ortam

Deneyler **Python 3.14**, **PyTorch 2.15.0+cu132** ve **torchvision 0.29.2+cu132** ile NVIDIA GPU (CUDA) üzerinde karma hassasiyet (`torch.amp`) kullanılarak yürütülmüştür.

### Yerel Kurulum
```bash
git clone https://github.com/<kullanici-adi>/<depo-adi>.git
cd <depo-adi>

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

> **Not (CUDA):** GPU hızlandırması için PyTorch'u sisteminizdeki CUDA sürümüne uygun olarak [pytorch.org](https://pytorch.org/get-started/locally/) üzerinden kurmanız önerilir.

### Google Colab Üzerinde Çalıştırma
1. Depoyu veya not defterlerini Google Drive'a yükleyip bağlayın (`drive.mount('/content/drive')`).
2. Çalışma dizinini proje kök klasörüne alın ve `pip install -r requirements.txt` komutunu çalıştırın.
3. Aşağıdaki veri klasörü yapısını oluşturduktan sonra not defterlerini sırasıyla çalıştırın.

---

## 3. Veri Setini Edinme (PatchCamelyon — PCam)

GitHub'ın 100 MB dosya sınırı nedeniyle `.h5` veri dosyaları depoda barındırılmamaktadır.

1. Resmi **PatchCamelyon (PCam)** veri setini [github.com/basveeling/pcam](https://github.com/basveeling/pcam) veya Kaggle üzerinden indirin (Lisans: **CC0**).
2. Dosyaları proje kök dizininde aşağıdaki yapıya yerleştirin:

```text
data/
├── pcam/
│   ├── training_split.h5
│   ├── validation_split.h5
│   └── test_split.h5
└── Labels/
    └── Labels/
        ├── camelyonpatch_level_2_split_train_y.h5
        ├── camelyonpatch_level_2_split_valid_y.h5
        └── camelyonpatch_level_2_split_test_y.h5
```

---

## 4. Deneyleri Yeniden Üretme

Tüm modellerde ortak protokol uygulanır:
* **Sabit Tohumlar (Seeds):** `53`, `34`, `48` (`src/data.py` içindeki `set_seed` ile `random`, `numpy`, `torch`, `torch.cuda` sabitlenir)
* **Girdi ve Normalizasyon:** `3 × 96 × 96` RGB; yalnızca eğitim setinden hesaplanan `MEAN` ve `STD` değerleri kullanılır.
* **Eğitim Bütçesi:** `batch_size = 128`, en fazla `15 epoch` (`B1: 5` + `B2/B3: 10`), `model.eval()` ve `torch.no_grad()` ile değerlendirme.

Not defterlerini **sırasıyla** baştan sona (*Restart & Run All*) çalıştırın:

1. **`notebooks/01_Data.ipynb`** — Veri bütünlüğünü (`NaN: False`), sınıf dengesini ve örnek görüntüleri doğrular.
2. **`notebooks/02_Baseline.ipynb`** — Çoğunluk sınıfı ve 3 tohumlu Lojistik Regresyon sonuçlarını üretir, ağırlıkları `weights/baseline_seed*.pth` olarak kaydeder.
3. **`notebooks/03_Model_A.ipynb`** — 3 tohumlu `BasicCNN` (A1) ve `ResNETStyleCNN` (A2) modellerini eğitir, öğrenme eğrilerini, karışıklık matrislerini ve FN/FP hata analizini üretir.
4. **`notebooks/04_Model_B.ipynb`** — ImageNet (`ResNet50_Weights.IMAGENET1K_V2`) ağırlıklarını otomatik indirir; `B1` (Öznitelik Çıkarma), `B2` (Kısmi İnce Ayar: `layer4 + fc`) ve `B3` (Tam İnce Ayar) senaryolarını 3 tohumla eğitir, özet tabloyu, öğrenme eğrilerini ve hata analizini üretir.

---

## 5. Özet Sonuçlar (3 Tohum: Ortalama ± SS)

| Model / Senaryo | Eğitilebilir Parametre | Val Acc (Ort ± SS) | Test Acc (Ort ± SS) | Macro F1 (Ort ± SS) | Hasta Recall (Ort ± SS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Çoğunluk Sınıfı | `0` | — | `0.5002 ± 0.0000` | `0.3334 ± 0.0000` | `0.0000 ± 0.0000` |
| Lojistik Regresyon | `55.298` | `0.7054 ± 0.0021` | `0.6653 ± 0.0081` | `0.6643 ± 0.0081` | `0.6112 ± 0.0092` |
| A1: `BasicCNN` | `831.394` | `0.9000 ± 0.0026` | `0.8702 ± 0.0121` | `0.8695 ± 0.0125` | `0.8002 ± 0.0292` |
| A2: `ResNETStyleCNN` | `2.795.554` | `[Eğitim sonrası]` | `[Eğitim sonrası]` | `[Eğitim sonrası]` | `[Eğitim sonrası]` |
| B1: ResNet-50 (Öznitelik Çıkarma) | `4.098` | `[Eğitim sonrası]` | `[Eğitim sonrası]` | `[Eğitim sonrası]` | `[Eğitim sonrası]` |
| B2: ResNet-50 (Kısmi İnce Ayar) | `14.968.834` | `[Eğitim sonrası]` | `[Eğitim sonrası]` | `[Eğitim sonrası]` | `[Eğitim sonrası]` |
| B3: ResNet-50 (Tam İnce Ayar) | `23.512.130` | `[Eğitim sonrası]` | `[Eğitim sonrası]` | `[Eğitim sonrası]` | `[Eğitim sonrası]` |

---

## 6. Kaynaklar
* **Veri Seti:** B. S. Veeling *et al.*, "Rotation equivariant CNNs for digital pathology," *MICCAI*, 2018.
* **Ön Eğitimli Ağırlıklar:** TorchVision `ResNet50_Weights.IMAGENET1K_V2` (ImageNet-1K).