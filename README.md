# PatchCamelyon (PCam) Üzerinde Metastatik Doku Tespiti: Sıfırdan CNN vs. ResNet-50 Aktarım Öğrenmesi

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-PatchCamelyon%20(CC0)-00877D.svg)](https://www.kaggle.com/datasets/andrewmvd/metastatic-tissue-classification-patchcamelyon)

Bu depo, **96 × 96 RGB mikroskop doku görüntülerinde** kanserli (metastatik) doku tespiti için **sıfırdan tasarlanan özel evrişimli sinir ağları (CNN)** ile **ImageNet ön eğitimli ResNet-50 aktarım öğrenmesi** stratejilerini sızıntısız, tekrarlanabilir ve adil bir deney protokolü altında karşılaştıran bağımsız bir çalışmayı içerir.

> **Temel Araştırma Sorusu:** 262.144 eğitim örneğine sahip PatchCamelyon veri setinde, ImageNet üzerinde önceden eğitilmiş ResNet-50 ile kademeli aktarım öğrenmesi uygulamak (öznitelik çıkarma, kısmi ince ayar, tam ince ayar), aynı eğitim bütçesi altında sıfırdan eğitilen hafif bir artık bağlantılı CNN mimarisine (`ResNETStyleCNN`) kıyasla daha yüksek genelleme başarımı ve hasta yakalama (Recall) oranı sağlar mı?

---

## Öne Çıkan Bulgular

* **Sıfırdan hafif artık ağ, ImageNet ön eğitimli ResNet-50’yi geçti:** 3 tohum (`53, 34, 48`) ortalamasında `ResNETStyleCNN` (**2,80M** parametre), en iyi aktarım öğrenmesi senaryosu olan tam ince ayarlı ResNet-50 `B3` (**23,51M** parametre) modelini **8,4 kat daha az parametreyle** Test Accuracy (**+0,89 puan**), Macro-F1 (**+0,94 puan**) ve Hasta Recall (**+2,50 puan**) ölçütlerinin tamamında geride bıraktı.
* **Kademeli ince ayar Model B içinde kritik fark yarattı:** Yalnızca son doğrusal katmanın (`fc`) eğitildiği `B1` (`0.7746`) sınırlı kalırken, `layer4` çözümlemesi (`B2`) skoru `0.8520`’ye, tüm ağa düşük öğrenme oranıyla ince ayar (`B3`) ise `0.8623`’e taşıdı.
* **Neden sıfırdan eğitim kazandı?**
  1. **Büyük hedef veri seti:** 262.144 eğitim yaması, sıfırdan CNN eğitimi için yeterli çeşitliliği sağlıyor.
  2. **Alan farkı (Domain Shift):** ImageNet’teki günlük nesneler ile mikroskop doku görüntüleri arasında güçlü dağılım farkı bulunuyor.
  3. **Giriş ölçeği etkisi:** ResNet-50’nin `224 × 224` giriş için tasarlanan `7×7 (stride=2) + MaxPool` bloğu, `96 × 96` yamaları ilk adımda `24 × 24`’e sıkıştırırken; sıfırdan tasarlanan `3×3` filtreli ağlar ince hücresel detayları daha iyi koruyor.
* **Ortak hata örüntüsü ve eşik kalibrasyonu:** Hem `A2` (`3.462 FN` / `823 FP`) hem `B3` (`3.975 FN` / `739 FP`) yüksek kesinliğe (%94 Precision) ve özgüllüğe (%95) ulaşsa da, standart `0.5` karar eşiğinde kaçırılan hasta sayısı yanlış alarmların **4–5 katı** seviyesinde. İlk 5 yanlış alarm (FP) örneğinin **4’ü iki modelde de birebir aynı görüntüler** olup, hataların temel kaynağının PCam’in yalnızca orta `32 × 32` piksele bakan etiket kuralı olduğu görüldü.

---

## Deney Sonuçları (3 Tohum Ortalaması ± SS)

Tüm modeller aynı resmi PCam bölünmesi, ortak `96 × 96` girdi, `batch_size=128`, en fazla `15` toplam epoch bütçesi ve sabit `[53, 34, 48]` tohumlarıyla değerlendirilmiştir. Test kümesi yalnızca en sonda bir kez kullanılmıştır.

| Model / Senaryo | Eğitilebilir Parametre | Dondurulan Katmanlar | Ort. Epoch | Val Acc (Ort ± SS) | Test Acc (Ort ± SS) | Macro F1 (Ort ± SS) | Hasta Recall (Ort ± SS) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Çoğunluk Sınıfı (Baseline) | `0` | — | `0` | — | `0.5002 ± 0.0000` | `0.3334 ± 0.0000` | `0.0000 ± 0.0000` |
| Lojistik Regresyon (Baseline) | `55.298` (%100) | Yok | `13,0` | `0.7054 ± 0.0021` | `0.6653 ± 0.0081` | `0.6643 ± 0.0081` | `0.6112 ± 0.0092` |
| A1: `BasicCNN` (Sıfırdan) | `831.394` (%100) | Yok | `15,0` | `0.9000 ± 0.0026` | `0.8702 ± 0.0121` | `0.8695 ± 0.0125` | **`0.8002 ± 0.0292`** |
| **A2: `ResNETStyleCNN` (Sıfırdan)** | **`2.795.554` (%100)** | **Yok** | **`15,0`** | **`0.9047 ± 0.0032`** | **`0.8712 ± 0.0151`** | **`0.8704 ± 0.0155`** | `0.7932 ± 0.0308` |
| B1: ResNet-50 (Öznitelik Çıkarma) | `4.098` (%0,02) | Tüm omurga (`fc` hariç) | `4,7` | `0.8311 ± 0.0007` | `0.7746 ± 0.0112` | `0.7732 ± 0.0122` | `0.6992 ± 0.0417` |
| B2: ResNet-50 (Kısmi İnce Ayar) | `14.968.834` (%63,66) | `stem + layer1–3` | `5 + 8,7` | `0.8871 ± 0.0076` | `0.8520 ± 0.0090` | `0.8507 ± 0.0097` | `0.7627 ± 0.0339` |
| **B3: ResNet-50 (Tam İnce Ayar)** | **`23.512.130` (%100)** | **Yok (`3e-5` / `1e-4`)** | **`5 + 7,7`** | `0.8987 ± 0.0048` | `0.8623 ± 0.0123` | `0.8610 ± 0.0128` | `0.7682 ± 0.0300` |

---

## Veri Seti ve Sızıntısız Ön İşleme

* **Veri seti:** [PatchCamelyon (PCam)](https://www.kaggle.com/datasets/andrewmvd/metastatic-tissue-classification-patchcamelyon) — CAMELYON16 türevi, **CC0 (Kamu Malı)** lisanslı, `327.680` adet `96 × 96 × 3` RGB doku yaması.
* **Resmi bölünmeler (hasta bazlı ayrım korunmuştur):**
  * Eğitim: `262.144` (`131.072` Sağlıklı / `131.072` Hasta — %50,00)
  * Doğrulama: `32.768` (`16.399` Sağlıklı / `16.369` Hasta — %50,05)
  * Test: `32.768` (`16.391` Sağlıklı / `16.377` Hasta — %50,02)
* **Normalizasyon (yalnızca eğitim setinden hesaplandı):**
  * `MEAN = [0.7008, 0.5384, 0.6916]`
  * `STD  = [0.2350, 0.2774, 0.2129]`
* **Veri artırma (yalnızca eğitim setine uygulandı):** `RandomHorizontalFlip(0.5)`, `RandomVerticalFlip(0.5)`, `RandomRotation(90)`, `ColorJitter(0.1, 0.1, 0.1)`.
* **Bellek dostu yükleme:** `src/data.py` içindeki `DataFramework`, `.h5` görüntü dosyalarını tek seferde RAM’e yüklemek yerine anlık (lazy HDF5) okur; bu sayede 12 GB RAM’li bulut ortamlarında (ör. Google Colab) bellek taşması yaşanmaz.

---

## Depo Yapısı

```text
pcam-metastasis-detection/
├── src/
│   └── data.py                 # Ortak Dataset, otomatik Kaggle veri indirme, ön işleme ve DataLoader'lar
├── notebooks/
│   ├── 01_Data.ipynb           # Veri keşfi, istatistik hesabı, kalite kontrolü ve örnek görseller
│   ├── 02_Baseline.ipynb       # Çoğunluk sınıfı ve 3 tohumlu lojistik regresyon temel modelleri
│   ├── 03_Model_A.ipynb        # Sıfırdan BasicCNN (A1) & ResNETStyleCNN (A2), eğriler ve hata analizi
│   └── 04_Model_B.ipynb        # ResNet-50 (IMAGENET1K_V2) B1, B2, B3 deneyleri, eğriler ve hata analizi
├── data/                       # Otomatik indirilen PCam klasörleri (Git'e dahil değildir)
├── weights/                    # Eğitilen .pth model ağırlıkları (Git'e dahil değildir)
├── requirements.txt            # Bağımlılıklar
└── README.md
```

---

## Kurulum ve Yeniden Üretim

### 1. Yerel Ortamda Çalıştırma

```bash
git clone https://github.com/utkukntr/pcam-metastasis-detection.git
cd pcam-metastasis-detection

# Sanal ortam oluşturun (isteğe bağlı)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Bağımlılıkları kurun (GPU için PyTorch'u CUDA sürümünüze göre kurun)
pip install -r requirements.txt
```

### 2. Google Colab Üzerinde Çalıştırma

```python
!git clone https://github.com/utkukntr/pcam-metastasis-detection.git
%cd pcam-metastasis-detection
!pip install -q h5py kagglehub seaborn scikit-learn
%cd notebooks
```

### 3. Veri Setinin Edinilmesi

`data/` klasörü altında beklenen 4 PCam alt klasörü (`pcam`, `Labels`, `Metadata`, `camelyonpatch_level_2_split_train_mask`) mevcut değilse, `src/data.py` import edildiği anda `kagglehub` üzerinden yaklaşık 8 GB’lık veri setini API anahtarı gerektirmeden otomatik olarak indirip klasör yapısını hazırlar. Manuel indirmek isterseniz [Kaggle veri seti sayfasından](https://www.kaggle.com/datasets/andrewmvd/metastatic-tissue-classification-patchcamelyon) indirip `data/` dizinine açabilirsiniz.

### 4. Not Defterlerinin Çalıştırma Sırası

1. `notebooks/01_Data.ipynb` — Veri seti doğrulaması, sınıf dengesi ve eğitim normalizasyon istatistikleri.
2. `notebooks/02_Baseline.ipynb` — Çoğunluk sınıfı ve 3 tohumlu Lojistik Regresyon alt sınırı.
3. `notebooks/03_Model_A.ipynb` — 3 tohumlu `BasicCNN` (A1) ve `ResNETStyleCNN` (A2) eğitimi, öğrenme eğrileri ve FN/FP hata analizi.
4. `notebooks/04_Model_B.ipynb` — 3 tohumlu ResNet-50 `B1`, `B2` ve `B3` eğitimi, karşılaştırma tablosu, öğrenme eğrileri ve FN/FP hata analizi.

---

## Deney Ortamı ve Teknik Protokol

* **Donanım & Yazılım:** NVIDIA GeForce RTX 5060 (8 GB VRAM), Python `3.14.6`, PyTorch `2.15.0+cu132`, torchvision `0.29.2+cu132`, karma hassasiyet (`torch.amp` FP16).
* **Optimizasyon:** `AdamW`, eğitimde `CrossEntropyLoss(label_smoothing=0.1)` / doğrulamada `0.0`, `OneCycleLR` (A2 ve B1–B3), dondurulmuş `BatchNorm2d` katmanları için `eval()` kilidi.
* **Tekrarlanabilirlik:** Tüm deneylerde `random`, `numpy`, `torch` ve `torch.cuda` için `SEEDS = [53, 34, 48]` sabitlenmiştir.

---

## Sınırlılıklar ve Gelecek Çalışmalar

* **Alan farkı ve çözünürlük:** ImageNet ön eğitimi yerine doğrudan patoloji görüntüleriyle ön eğitilmiş öz-gözetimli omurgaların denenmesi ve `224 × 224` ölçekleme etkisinin ölçülmesi.
* **Karar eşiği kalibrasyonu:** Tarama senaryolarında kaçırılan pozitif vakaları (FN) azaltmak için doğrulama kümesinde PR/ROC eğrisine göre karar eşiğinin (`0.35–0.40` bandı) optimize edilmesi.
* **Renk normalizasyonu ve açıklanabilirlik:** Farklı hastane tarayıcıları arasındaki renk kaymasını azaltmak için renk normalizasyonu ve model kararlarını doğrulamak için Grad-CAM görselleştirmesi eklenmesi.

> **Sorumluluk Reddi:** Bu çalışma yalnızca araştırma ve yöntem karşılaştırması amaçlıdır; klinik tanı aracı olarak kullanılamaz.

---

## Kaynakça

1. B. S. Veeling, J. Linmans, J. Winkens, T. Cohen, and M. Welling, *"Rotation equivariant CNNs for digital pathology,"* MICCAI 2018, pp. 210–218.
2. B. E. Bejnordi et al., *"Diagnostic assessment of deep learning algorithms for detection of lymph node metastases in women with breast cancer,"* JAMA, vol. 318, no. 22, pp. 2199–2210, 2017.
3. K. He, X. Zhang, S. Ren, and J. Sun, *"Deep residual learning for image recognition,"* CVPR 2016, pp. 770–778.
4. J. Deng et al., *"ImageNet: A large-scale hierarchical image database,"* CVPR 2009, pp. 248–255.
5. A. Paszke et al., *"PyTorch: An imperative style, high-performance deep learning library,"* NeurIPS 2019.
6. TorchVision Contributors, *"TorchVision (`ResNet50_Weights.IMAGENET1K_V2`),"* https://github.com/pytorch/vision.

---

## Yazarlar

* **Utku Kantar** — [@utkukntr](https://github.com/utkukntr)
* **Tanay Altıkoğlu** — [@Tanayy1](https://github.com/Tanayy1)
