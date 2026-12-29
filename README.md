# Endüstriyel Anomali Tespit Sistemi (Autoencoder)

## Çalıştırma (Python 3.12)
```
pip install -r requirements.txt
python generate_data.py
python train.py
python test_system.py
python predict.py --Temperature 50 --Vibration 0.8 --Pressure 3.5 --Motor_RPM 1400 --Current 10 --Working_Hours 12
```

## Veri
1500 normal + 150 anomali. Arıza senaryoları: aşırı ısınma (sıcaklık + akım), mekanik gevşeme/rulman
(titreşim + düşük devir), basınç kaçağı (düşük basınç + yüksek akım).
Varsayım: veri sentetiktir; normal kayıtlarda sensörler ortak bir yük seviyesine bağlı olarak (verilen
aralıklar içinde) üretilmiştir. Bakım notları rastgele atanmıştır.

## Ön işleme ve mimari
- Normal: 1050 eğitim / 150 doğrulama / 300 test. Test kümesi: 300 normal + 150 anomali = 450.
- StandardScaler yalnızca eğitim verisine uydurulmuştur.
- Girdi = hedef: (1050, 6). Model girdisini yeniden oluşturmayı öğrenir.
- 6-64-32-16-3-16-32-64-6; gizli katmanlar ReLU, bottleneck ve çıkış linear (ölçeklenmiş değerler negatif olabilir).
- Parametre: 448 + 2080 + 528 + 51 + 64 + 544 + 2112 + 390 = **6217** (model.summary() ile aynı).
- Ortak hata ölçüsü: kayıt başına MSE. Eşik: doğrulama hatalarının 95. yüzdeliği. Huber delta = 1.0.

## Sonuçlar (tamamı results.csv içinde)
| Model | Accuracy | Precision | Recall | F1 | Test MSE | Test MAE | Doğrulama hatası | Eşik | Süre (sn) |
|---|---|---|---|---|---|---|---|---|---|
| A (MSE) | 0.969 | 0.915 | 1.000 | 0.955 | 1.297 | 0.559 | 0.0223 | 0.0587 | 3.8 |
| B (MAE) | 0.964 | 0.904 | 1.000 | 0.949 | 1.531 | 0.584 | 0.0287 | 0.0666 | 4.2 |
| C (Huber) | 0.964 | 0.904 | 1.000 | 0.949 | 1.338 | 0.574 | 0.0266 | 0.0626 | 3.9 |

Test MSE/MAE anomalileri de içerir; bu yüzden yüksektir (yalnız normal test değerleri results.csv içinde).
Süreler donanıma göre değişir. Grafikler ve karmaşıklık matrisleri depodaki PNG dosyalarındadır.

## Sistem testleri
Normal değerler normal; aşırı sıcaklık ve yüksek titreşim anomali bulundu. Negatif devir, eksik bilgi,
metin girişi ve tümü sıfır durumlarında kontrollü hata verildi (tümü sıfır, sensör arızası sayıldı).
Sensörleri aynı, notları farklı iki makine **aynı** sonucu verdi (hata 0.00165): model not/arşiv alanlarını
kullanmaz. Ayrıntı: test_results.json

## Sorular
1. **Bottleneck:** 6 sensörü 3 boyutlu temsile sıkıştırır; model normal davranışın yapısını öğrenmek zorunda
   kalır. Bu yapıya uymayan kayıtların yeniden oluşturma hatası yükselir.
2. **MSE / MAE / Huber:** MSE hatanın karesini alır, büyük hataları ağır cezalandırır. MAE mutlak değer alır,
   aykırı değerlere daha dayanıklıdır. Huber, delta altında karesel, üstünde doğrusaldır. Kayıp değerleri
   farklı ölçeklerde olduğundan modeller eğitim kaybıyla değil ortak hatayla karşılaştırılmıştır.
3. **En başarılı:** MSE (en düşük doğrulama hatası, F1 = 0.955). Fark küçüktür ve tek seed ile ölçülmüştür;
   genel bir üstünlük kanıtı değildir. Recall üçünde de 1.0'dır, çünkü sentetik anomaliler belirgindir.
4. **İterasyon:** ceil(1050/32) = 33; 33 x 20 = 660 (model başına); üç model = **1980**.
5. **Dışarıda bırakılanlar:** Record_ID ve Machine_ID (kimlik, fiziksel ölçüm değil), Is_Anomaly (etiket;
   girdi olursa bilgi sızıntısı), Maintenance_Note ve Archived_Task (serbest metin/arşiv; proje yalnızca
   sensörlerden öğrenmeyi istiyor).
6. **Projeye uymayan arşiv kayıtları:** A-102 (NLP, 3 sınıf), A-104 (personel takip arayüzü), A-105 (2 nöron,
   Softmax, Categorical Crossentropy, 100 epoch: eski sınıflandırma ayarı), A-106 (satış tahmini), A-108
   (yemek menüsü). A-101, A-103, A-107 bakım notudur; yalnızca açıklama alanında veri olarak kullanılmıştır.
7. **Eşik yükselirse:** daha az kayıt anomali sayılır. Yanlış alarm azalır (precision genelde artar), kaçan
   arıza artabilir (recall düşebilir).
