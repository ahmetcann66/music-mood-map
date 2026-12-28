# Müzik Ruh Hâli Haritası (Music Mood Map)

Şarkıların ses özelliklerine (enerji, dans edilebilirlik, tempo, akustiklik vb.) göre ruh hâli kümeleri oluşturan, dört kümeleme algoritmasını ve dört sınıflandırıcıyı etkileşimli biçimde karşılaştıran bir Veri Madenciliği projesidir.

Uygulama **tamamen çevrimdışı** çalışır; Spotify API veya başka bir ağ isteği yapmaz. Arayüz Türkçe ve koyu temalıdır (`layout="wide"`).

## Kurulum

Python 3.11 veya üstü gerekir.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tarayıcıda açılan adres (varsayılan: `http://localhost:8501`) üzerinden kullanılabilir.

## Veri

- Kendi verinizi `data/tracks.csv` konumuna koyun. Beklenen sütunlar: `track_name`, `artists`, `danceability`, `energy`, `valence`, `tempo`, `acousticness`, `instrumentalness`, `speechiness`, `liveness`, `loudness` (isteğe bağlı `track_genre`).
- Sütun adları farklıysa `config.py` içindeki `COLUMN_ALIASES` sözlüğünü düzenleyebilir veya kenar çubuğundan **Kendi CSV'ni yükle** ile dosyayı doğrudan yükleyip sayısal sütunları seçebilirsiniz.
- `data/tracks.csv` yoksa uygulama otomatik olarak 1500 satırlık yapay demo verisi üretir ve ekranda **"Demo verisi kullanılıyor"** uyarısı gösterir. Demo veriyi yeniden üretmek için `python3 make_demo_data.py` çalıştırılabilir.
- Veri kaynağı önceliği: **yüklenen dosya > `data/tracks.csv` > `data/tracks_sample.csv` > demo verisi**.
- 5000 satırdan büyük verilerde hız için rastgele 5000 satır (`random_state=42`) örneklenir; Hierarchical kümeleme en fazla 2000 satır üzerinde çalışır ve bu durum ekranda belirtilir.

## Sekmeler

| Sekme | İçerik |
|---|---|
| **Harita** | PCA 2B ruh hâli haritası, K-means / Hierarchical / DBSCAN / GMM seçimi, şarkı aidiyet yüzdeleri, benzer şarkılar, düzenlenebilir küme adları, küme profili radar grafiği, silhouette skoru ve "en iyi K", sıra dışı şarkılar |
| **Algoritma Karşılaştırma** | Dört algoritma 2×2 yan yana, karşılaştırma tablosu (silhouette dahil), 100 şarkılık dendrogram |
| **Sınıflandırma** | Decision Tree, Random Forest, SVM, Naive Bayes; Accuracy / Precision / Recall / F1, confusion matrix, özellik önemi, karar ağacı ve yeni şarkı tahmini (haritada yıldız) |
| **İyileştirme** | GridSearchCV (cv=5) "önce / sonra", özellik seçimi, PCA bileşen sayısı, overfitting–underfitting eğrisi |
| **K-means Laboratuvarı** | sklearn kullanmadan numpy ile adım adım K-means: "Noktaları ata", "Merkezleri güncelle", "Otomatik çalıştır", inertia grafiği ve merkez izleri |
| **Çalma Listesi** | Enerji ve valence hedefine göre en yakın şarkılar, haritada vurgu ve UTF-8 BOM CSV indirme |
| **Hakkında** | Proje özeti, algoritmalar ve ders konularıyla eşleşme tablosu |

## Yayınlama (Streamlit Community Cloud)

1. Projeyi bir **herkese açık** GitHub deposuna yükleyin.
2. [share.streamlit.io](https://share.streamlit.io) adresinde GitHub hesabınızla giriş yapın ve depoyu seçin.
3. Ana dosya olarak `app.py` seçip dağıtın (Deploy).
4. Oluşan canlı linki hocayla paylaşın.

Büyük veri seti için önce küçük örnek üretin:

```bash
python3 make_sample.py
```

Bu komut `data/tracks.csv` içinden rastgele 5000 satır (`random_state=42`) alarak `data/tracks_sample.csv` dosyasını oluşturur; `.gitignore` sayesinde büyük `tracks.csv` repoya girmez, küçük örnek girer. Yayında veri dosyası bulunamazsa uygulama demo verisine düşer ve çökmez.

> **Uyarı (a):** GitHub tek dosya için 100 MB sınırı koyar. Bu yüzden büyük `tracks.csv` yerine `tracks_sample.csv` yüklenmelidir.
>
> **Uyarı (b):** Kullandığınız veri setinin lisansının çevrimiçi yayınlamaya izin verdiğini kontrol edin; gerekirse kaynak ve lisans bilgisini README'ye ekleyin.
