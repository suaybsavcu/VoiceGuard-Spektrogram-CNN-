# VoiceGuard 🎙️

Ses kayıtlarının **gerçek mi yoksa yapay (deepfake) mi** olduğunu sınıflandıran bir derin öğrenme projesi. Model, mel-spektrogram üzerinde çalışan bir CNN ile MFCC istatistiklerini birleştirir.

## 🧠 Yaklaşım
1. **Ön işleme** (`preprocessing.py`): Ses 16 kHz'e çevrilir, 4 saniyeye kırpılır veya doldurulur. 128 bantlı mel-spektrogram (0–1 normalize) ve 20 MFCC'nin ortalama + varyansı (40 boyutlu vektör) çıkarılır.
2. **Model** (`model.py`): 3 katmanlı CNN (Conv → BatchNorm → ReLU → Pool) mel-spektrogramı işler. Ayrı bir küçük MLP MFCC vektörünü işler. İki kol birleştirilip sınıflandırıcıya verilir (real / fake).
3. **Eğitim** (`train.py`): Adam + CrossEntropy, sabit seed ile tekrarlanabilir ve sınıf bazında katmanlı (stratified) doğrulama ayrımı (varsayılan %15, `--val-ratio`, `--seed`): real/fake oranı eğitim ve doğrulamada aynı kalır, böylece dengesiz veri setlerinde azınlık sınıfı doğrulamadan düşmez; her kümedeki sınıf sayıları eğitim başında yazdırılır. En iyi doğrulama skorundaki model (`--monitor`, varsayılan `val_acc`) `--output` yoluna (varsayılan `checkpoints/voiceguard.pt`) kaydedilir. `--augment` ile sadece eğitim kümesine dalga formu seviyesinde veri artırma uygulanır (`augment.py`: 0.9–1.1x hız değişimi (hız ve pitch birlikte değişir, uzunluk korunur), ±2 yarım ton pitch kaydırma (süre ve konuşma hızı değişmez), 15–35 dB SNR beyaz gürültü, ±6 dB kazanç, %10'a kadar zaman kaydırma); doğrulama kümesi temiz kalır. `--spec-augment` ile eğitim mel-spektrogramlarına SpecAugment uygulanır (`augment.spec_augment`: 16 mel bandına kadar 2 frekans maskesi ve 20 frame'e kadar 2 zaman maskesi; MFCC vektörü maskelenmez), böylece model tek bir frekans bandındaki ipucuna yaslanamaz. `--monitor val_bal_acc` ile checkpoint seçimi ve erken durdurma, sınıf bazlı recall'ların ortalaması olan dengeli doğruluğa (balanced accuracy) göre yapılır: 90 real / 10 fake doğrulamada her şeye "real" diyen model 0.90 val_acc ama 0.50 val_bal_acc alır. `--patience N` ile N epoch boyunca izlenen metrik iyileşmezse eğitim erken durur; `--history-json` ile epoch bazlı train_loss / val_acc / val_bal_acc / lr JSON olarak kaydedilir. `--lr-scheduler plateau` ile izlenen metrik 2 epoch boyunca iyileşmezse öğrenme oranı yarıya iner (`ReduceLROnPlateau`); `--lr-scheduler cosine` ile öğrenme oranı `--epochs` boyunca kosinüs eğrisiyle 0'a düşer (`CosineAnnealingLR`). Her epoch'ta güncel lr yazdırılır. `--class-weights` ile kayıp fonksiyonu eğitim kümesindeki sınıf frekansının tersiyle ağırlıklandırılır (scikit-learn `class_weight="balanced"` formülü); dengesiz veride model her şeye "real" diyerek düşük kayba ulaşamaz.
4. **Değerlendirme** (`evaluate.py`): Ayrı bir test klasöründe confusion matrix, accuracy, sınıf bazlı precision / recall / F1, macro F1, ROC-AUC (fake = pozitif sınıf, softmax olasılığı üzerinden) ve ASVspoof'ta standart olan EER (Equal Error Rate; FPR = FNR noktası ve o noktadaki eşik). Olasılıkların kalibrasyonu için Brier skoru ve 10 eşit aralıklı kutuyla ECE (Expected Calibration Error) da raporlanır; `--threshold` ve API bu olasılıklar üzerinden karar verdiği için önemlidir. `--threshold` ile confusion matrix ve precision / recall / F1, argmax yerine verilen fake olasılığı eşiğine (ör. EER eşiği) göre hesaplanır; böylece `infer.py --threshold` ve API ile aynı karar kuralı ölçülür. `--bootstrap N` ile ROC-AUC ve EER için test setini N kez yeniden örnekleyerek %95 bootstrap güven aralığı raporlar (küçük test setlerinde tek bir sayının ne kadar oynak olduğunu gösterir). İstenirse metrikleri JSON (`--output-json`), ROC eğrisini görsel (`--roc-plot roc.png`) olarak kaydeder. `--errors-csv errors.csv` ile yanlış sınıflanan dosyaları (yol, gerçek/tahmin etiketi, fake olasılığı) modelin en emin olduğu hatalar başta olacak şekilde CSV'ye yazar; hata analizine nereden başlanacağını gösterir.
5. **Çıkarım** (`infer.py`): Bir veya birden fazla dosya ya da klasör (alt klasörlerdeki .wav/.mp3/.flac dosyaları dahil) için etiket ve olasılıklar; `--checkpoint`, `--device`, `--json` ve fake olasılığı için karar eşiği `--threshold` (ör. EER eşiği) seçenekleri. Varsayılan olarak yalnızca kaydın ilk 4 saniyesi incelenir; `--segments` kaydın tamamını 4 sn'lik pencerelere böler (son pencere sıfırla doldurulur, 1 sn'den kısa kuyruk atılır), hepsini tek batch'te modelden geçirir ve kararı ortalama fake olasılığıyla verir. JSON çıktısında pencere sayısı (`segments`), pencere bazlı olasılıklar (`segment_fake_probs`) ve en yüksek pencere olasılığı (`max_fake_prob`) yer alır; uzun bir kayda eklenmiş kısa bir sahte bölüm ortalamada kaybolsa bile böylece görünür kalır. `--max-segments N` yalnızca ilk N pencereyi işler.
6. **API** (`main.py`): FastAPI ile `/predict` endpoint'i (.wav, .mp3, .flac). Karar eşiği istek bazında `?threshold=0.42` ile ya da varsayılan olarak `VOICEGUARD_THRESHOLD` ortam değişkeniyle verilir (ikisi de yoksa argmax). Okunamayan ses dosyaları 422 döner.

## 📁 Proje Yapısı
```
├── preprocessing.py   # ses -> mel-spektrogram + MFCC
├── augment.py         # veri artırma: hız, pitch, gürültü, kazanç, zaman kaydırma, SpecAugment
├── dataset.py         # PyTorch Dataset (data/real, data/fake)
├── model.py           # VoiceGuardNet: CNN + MFCC füzyonu
├── train.py           # eğitim döngüsü
├── evaluate.py        # confusion matrix + precision/recall/F1 + ROC-AUC + EER + Brier/ECE
├── infer.py           # tahmin CLI'ı (çoklu dosya/klasör, JSON çıktı)
├── main.py            # FastAPI servisi
├── tests/             # pytest birim testleri
└── requirements.txt
```

## 📦 Veri Formatı
```
data/
├── real/*.wav
└── fake/*.wav
```

## 🚀 Kurulum ve Çalıştırma
```bash
pip install -r requirements.txt

# Eğitim
python train.py --data-dir data --epochs 20 --batch-size 16 --val-ratio 0.15 --seed 42
python train.py --data-dir data --epochs 20 --augment   # veri artırma ile
python train.py --data-dir data --epochs 20 --augment --spec-augment   # + mel-spektrogramda frekans/zaman maskeleme
python train.py --data-dir data --epochs 50 --patience 5 --history-json history.json   # erken durdurma + geçmiş
python train.py --data-dir data --epochs 20 --class-weights   # dengesiz veri: azınlık sınıfı kayıpta ağırlıklandırılır
python train.py --data-dir data --epochs 50 --class-weights --monitor val_bal_acc --patience 5   # checkpoint'i dengeli doğrulukla seç
python train.py --data-dir data --epochs 50 --lr-scheduler plateau --patience 8   # metrik takılınca lr yarıya iner

# Test setinde değerlendirme (data_test/real, data_test/fake)
python evaluate.py --data-dir data_test --checkpoint checkpoints/voiceguard.pt --output-json metrics.json --roc-plot roc.png
python evaluate.py --data-dir data_test --threshold 0.42   # metrikleri EER eşiğindeki kararlarla hesapla
python evaluate.py --data-dir data_test --bootstrap 1000   # ROC-AUC ve EER için %95 güven aralığı
python evaluate.py --data-dir data_test --errors-csv errors.csv   # yanlış sınıflanan dosyalar, en emin hatalar başta

# Tahmin (bir veya birden fazla dosya; --json ile makine okunur çıktı)
python infer.py ornek.wav
python infer.py a.wav b.flac --checkpoint checkpoints/voiceguard.pt --json
python infer.py ornek.wav --threshold 0.42   # evaluate.py'nin yazdığı EER eşiğiyle karar ver
python infer.py kayitlar/ --json             # klasördeki tüm ses dosyaları
python infer.py uzun_kayit.wav --segments --json   # tüm kaydı 4 sn'lik pencerelerde tahmin et

# API
uvicorn main:app --reload
VOICEGUARD_THRESHOLD=0.42 uvicorn main:app   # varsayılan EER eşiği
curl -F file=@ornek.wav "http://127.0.0.1:8000/predict?threshold=0.42"

# Testler (veri seti gerekmez, sentetik ses kullanır; GitHub Actions her push'ta CPU torch ile çalıştırır)
pytest -q
```

## 🗺 Yol Haritası
- [ ] Açık bir veri setinde (ör. ASVspoof) eğitip sonuçları paylaşmak
- [x] Confusion matrix ve sınıf bazlı metrikler (`evaluate.py`)
- [x] ROC-AUC (`evaluate.py`)
- [x] EER (Equal Error Rate) metriği (`evaluate.py`)
- [x] ROC eğrisini grafik olarak kaydetmek (`evaluate.py --roc-plot`)
- [x] ROC-AUC ve EER için bootstrap güven aralığı (`evaluate.py --bootstrap`)
- [x] Kalibrasyon metrikleri: Brier skoru ve ECE (`evaluate.py`)
- [x] Hata analizi için yanlış sınıflanan dosyaları CSV'ye yazmak (`evaluate.py --errors-csv`)
- [x] Veri artırma: gürültü, kazanç, zaman kaydırma (`augment.py`, `--augment`)
- [x] Hız değişimi ile artırma (`speed_perturb`, hız ve pitch birlikte)
- [x] Hızdan bağımsız pitch kaydırma ile artırma (`pitch_shift`, ±2 yarım ton)
- [x] Mel-spektrogramda SpecAugment frekans/zaman maskeleme (`--spec-augment`)
- [x] Erken durdurma ve eğitim geçmişi kaydı (`--patience`, `--history-json`)
- [x] Dengesiz veri için sınıf ağırlıklı kayıp (`--class-weights`)
- [x] Dengeli doğrulukla checkpoint seçimi ve erken durdurma (`--monitor val_bal_acc`)
- [x] Öğrenme oranı zamanlayıcısı (`--lr-scheduler plateau|cosine`)
