# Yapay zekâ kullanım günlüğü
Araç: Claude (Anthropic). Veri üretimi, eğitim, tahmin, test kodları ve README taslağı Claude tarafından
üretildi ve Claude'un çalışma ortamında çalıştırıldı.

## Karşılaşılan sorunlar ve tasarım kararları
- Ortamda TensorFlow yoktu; tensorflow-cpu kuruldu.
- Arşivdeki ilgisiz görevler (A-102, A-104, A-105, A-106, A-108) gereksinim olarak uygulanmadı.
- Ölçekli veride negatif değerler olduğu için çıkış aktivasyonu linear seçildi.

## Yapılan doğrulamalar (kod içinde)
- Parametre sayısı assert ile 6217 olarak doğrulandı.
- Yeniden yüklenen modelin tahminleri kayıt öncesiyle karşılaştırıldı (maks. fark 0.0).
- Notları farklı, sensörleri aynı iki kaydın sonuçlarının eşitliği test edildi.

## Benim yaptığım düzenlemeler ve kontroller
(Teslimden önce kendiniz doldurun.)
