# MedScan-AI 🩺

Deri lezyonu (dermoskopik) görüntülerinden **iyi huylu / kötü huylu** sınıflandırması yapan hafif bir derin öğrenme sistemi. Neuropixel'deki MRI segmentasyon tecrübesini farklı bir medikal görüntüleme problemine (sınıflandırma + Grad-CAM açıklanabilirlik) taşıyan, tek başına tamamlanabilir bir portföy projesi.

## 🎯 Amaç
Doktorların/öğrencilerin karar destek amacıyla kullanabileceği, **açıklanabilir** (explainable) bir cilt kanseri ön tarama aracı geliştirmek.

## 🧠 Mimari
- Backbone: `EfficientNetB0` (transfer learning, ImageNet ağırlıkları)
- Fine-tuning: son 30 katman açık, geri kalanı frozen
- Açıklanabilirlik: Grad-CAM ile ısı haritası üretimi (modelin görüntünün hangi bölgesine baktığını gösterir)
- Kayıp fonksiyonu: Focal Loss (sınıf dengesizliği için)

## 📦 Veri Seti
- [ISIC 2019/2020 Skin Lesion Dataset](https://challenge.isic-archive.com/) (herkese açık, ~25k görüntü)
- Sınıflar: Melanoma, Nevus, Basal Cell Carcinoma, Benign Keratosis, vb.

## 🛠 Teknoloji Yığını
| Katman | Araç |
|---|---|
| Model | TensorFlow / Keras |
| Eğitim ortamı | Google Colab (T4 GPU) |
| Açıklanabilirlik | tf-keras-vis / Grad-CAM |
| Arayüz | Streamlit |
| Deploy | Hugging Face Spaces |

## 📁 Proje Yapısı
```
medscan-ai/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_train_efficientnet.ipynb
│   └── 03_gradcam_analysis.ipynb
├── src/
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   └── gradcam.py
├── app/
│   └── streamlit_app.py
├── requirements.txt
└── README.md
```

## 🚀 Kurulum
```bash
git clone https://github.com/<kullanici-adi>/medscan-ai.git
cd medscan-ai
pip install -r requirements.txt
python src/train.py --epochs 30 --batch-size 32
```

## 📊 Hedef Metrikler
- Val Accuracy: ≥ %85
- Val AUC: ≥ 0.90
- Sensitivity (melanoma tespiti): ≥ %88 (yanlış negatif kritik)

## ⚠️ Sorumluluk Reddi
Bu araç **tanı koymaz**, yalnızca ön tarama/eğitim amaçlıdır. Klinik kullanım için değildir.

## 📄 Lisans
MIT
