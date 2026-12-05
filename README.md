# Endüstriyel Analog & Dijital/HMI Gösterge Okuma ve Anomali Tespit Sistemi

Bu depo, **YZL-405 Dönem Projesi** kapsamında geliştirilen; endüstriyel ortamlardaki **analog ibreli sayaçları** ve **7-segment / HMI dijital ekranları** tek bir yazılım çatısı altında eş zamanlı okuyabilen ve güvenli çalışma eşikleri aşıldığında gerçek zamanlı anomali uyarısı üreten uç bilişim (edge-ready) uyumlu karar destek sistemini içermektedir.

---

## Temel Özellikler

* **Analog Gösterge Okuma (`YOLOv8n-Pose` + Geometrik Açı):** Kadran sınır kutusu ile birlikte 4 kritik anahtar noktayı (`dial_min`, `dial_max`, `dial_center`, `dial_tip`) tespit eder ve saat yönü açısal oranından fiziksel ölçüm değerini hesaplar. Farklı kadran ölçeklerine yeniden eğitim gerektirmeden uyum sağlar.
* **Hibrit Dijital & HMI Okuma (`7-Segment CV` + `EasyOCR`):** Parçalı 7-segment LCD/LED ekranlar için CLAHE + adaptif eşikleme ve segment doluluk analizi; standart fontlu HMI paneller için ise CLAHE ön işlemeli EasyOCR motorunu kullanır.
* **Çift Katmanlı Anomali Tespiti:** Güvenli çalışma aralığı (`[safe_min, safe_max]`) ihlallerini kural tabanlı olarak denetler, canlı video akışlarında ise kayan pencereli istatistiksel **Z-Score** ($\vert{}Z_t\vert{} > 3.0$) analiziyle ani sıçramaları yakalar.
* **Etkileşimli Web Arayüzü (`Streamlit`):** Tekil görüntü analizi (manuel ROI kırpma destekli) ve canlı video akışı üzerinde gerçek zamanlı zaman serisi grafikleri sunar.

---

## Proje Dizin Yapısı

```text
YZL405-Industrial-Meter-Reading/
├── app.py                      # Streamlit ana web arayüzü
├── requirements.txt            # Python kütüphane bağımlılıkları
├── README.md                   # Proje dokümantasyonu
├── models/
│   └── best.pt                 # Eğitilmiş YOLOv8n-Pose model ağırlıkları
└── src/
    ├── analog_reader.py        # Geometrik açı hesaplama ve görselleştirme
    ├── digital_reader.py       # 7-Segment çözücü ve CLAHE + EasyOCR modülü
    └── anomaly_detector.py     # Kural tabanlı eşik ve Z-Score anomali motoru
```

---

## Deneysel Başarım Metrikleri

Ayrık test veri seti üzerinde eğitilen **YOLOv8n-Pose** modelinin elde ettiği doğrulama sonuçları:

| Değerlendirme Metriği | Sınır Kutusu (Box) | Anahtar Noktalar (Pose) |
| :--- | :---: | :---: |
| **Precision** | 0.9960 | 0.9960 |
| **Recall** | 0.9950 | 0.9950 |
| **mAP@50** | **0.9950** | **0.9950** |
| **mAP@50-95** | **0.9626** | **0.9950** |

---

## Kurulum ve Çalıştırma

1. Depoyu yerel bilgisayarınıza klonlayın:
   ```bash
   git clone [https://github.com/brknaa/YZL405-Industrial-Meter-Reading.git](https://github.com/brknaa/YZL405-Industrial-Meter-Reading.git)
   cd YZL405-Industrial-Meter-Reading
   ```

2. Gerekli Python paketlerini yükleyin:
   ```bash
   pip install -r requirements.txt
   ```

3. Streamlit arayüzünü başlatın:
   ```bash
   streamlit run app.py
   ```