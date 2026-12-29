# VeriAtlas — Veri Keşif Platformu

## Veri Keşif Platformu

Uygulama ilk ekranda 11 veri alanı sunar: müzik, otomobil, spor, finans,
gayrimenkul, film, e-ticaret, sağlık ve yaşam, hava, teknoloji ve şarap kalitesi.

Her veri alanı kendi özellik adları, hedef alanları ve açıklayıcı başlığıyla
kümeleme, sınıflandırma, PCA haritası ve hedef arama sekmelerine bağlanır.
Aktif veri alanı değiştiğinde eski grafiklerin ve oturum seçimlerinin
yeni veriye sızması önlenir.

Her aktif veri alanında gerçek sütunlardan türeyen değer kartları, 2B PCA
haritası ve kullanıcı tarafından seçilen 3 eksenli 3B Plotly evreni bulunur.

`Müzik` veri alanı hazır Spotify örneğini kullanır; Müzik alanındayken kenar çubuğundan kendi CSV dosyanızı da yükleyebilirsiniz.

Veri setlerinin gerçek CSV örnekleri yerel `data/real/`
klasöründe paketlenmiştir:

| Veri seti | Kaynak |
|---|---|
| Müzik | BayesRules/Rdatasets Spotify verisi |
| Otomobil | Seaborn `mpg.csv` |
| Spor | ddevetak Football Results Dataset |
| Finans | Rdatasets/DJIA |
| Gayrimenkul | Rdatasets/Ecdat Housing |
| Film | Rdatasets/ggplot2movies |
| E-Ticaret | Seaborn `diamonds.csv` |
| Sağlık | Data packages health spending/life expectancy |
| Hava | Rdatasets/mosaicData Weather |
| Teknoloji | Plotly Apple finance charts |
| Şarap Kalitesi | UCI Machine Learning Repository |

Gerçek veri örnekleri `data/real/` altında bulunur ve kaynakları uygulama içinde
bağlantılıdır. Veri setlerinin lisansları ve kaynak koşulları farklı olabilir;
bir paket veya depo lisansı, içindeki üçüncü taraf veriler için tek başına
izin garantisi değildir. Lisans durumu doğrulanmamış kaynaklar uygulamada
özellikle belirtilmiştir.

Kaynak lisansı durumları:

- Spor: Kaynak deposunda CC BY 4.0 belirtilmiştir.
- Sağlık: Kaynakta CC BY 4.0 belirtilmiştir.
- Şarap Kalitesi: UCI kaynak sayfasında CC BY 4.0 belirtilmiştir; Cortez ve
  arkadaşlarının 2009 veri setidir. CSV ayıracı analiz için noktalı virgülden
  otomatik olarak okunur.
- Teknoloji: Plotly datasets deposu MIT lisanslıdır.
- Müzik, otomobil, finans, gayrimenkul, film, e-ticaret ve hava: paket/depo
  lisansları veya kaynak atıfları vardır; veri düzeyindeki yeniden dağıtım
  koşulları ayrıca doğrulanmalıdır.

Şarap verisi atfı: Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J.
(2009). *Wine Quality* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C56S3T. Lisans: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Şarkıların ses özelliklerine (enerji, dans edilebilirlik, tempo, akustiklik vb.) göre ruh hâli kümeleri oluşturan, dört kümeleme algoritmasını ve dört sınıflandırıcıyı etkileşimli biçimde karşılaştıran bir Veri Madenciliği projesidir.

Temel analizler çevrimdışı çalışır; Spotify API kullanılmaz. İsteğe bağlı canlı
hava durumu sorgusu yalnızca kullanıcı istediğinde Open-Meteo'ya ağ isteği yapar
ve API anahtarı gerektirmez. Arayüz Türkçe ve koyu temalıdır (`layout="wide"`).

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

## Sekmeler ve Arayüz

Uygulama modern koyu SaaS tasarımı kullanır (`Inter` fontu, Material Symbols ikonları, cyan-mor vurgular).
`Inter` fontu `static/fonts/` altından yerel olarak (`server.enableStaticServing = true` ve `theme.fontFaces` ile) yüklenir; harici Google Fonts isteği yoktur.
Sekmeler **tembel yüklenir**: yalnızca açık sekmenin analizleri ve grafikleri hesaplanıp çizilir;
sekme değiştirildiğinde kapalı sekmelerin modelleri veya grafikleri arka planda üretilmez.
Kümeleme sonuçları, silhouette skorları, sınıflandırıcı modeller (karar ağacı derinliği değişse de RF/SVM/NB
yeniden eğitilmez), karar ağacı/dendrogram görselleri ve iyileştirme eğrileri önbelleklenir.

| Sekme | İçerik |
|---|---|
| **Harita** | PCA 2B haritası (2B / 3B evren), K-means / Hierarchical / DBSCAN / GMM seçimi, aidiyet yüzdeleri, benzer kayıtlar, düzenlenebilir küme adları, küme profili radar grafiği, silhouette skoru ve kalıcı "en iyi K" taraması, sıra dışı kayıtlar, isteğe bağlı alan karşılaştırma grafiği |
| **Karşılaştırma** | Dört algoritma 2×2 yan yana, karşılaştırma tablosu (tek seferde hesaplanan silhouette dahil), 100 kayıtlık dendrogram |
| **Sınıflandırma** | Decision Tree, Random Forest, SVM, Naive Bayes; Accuracy / Precision / Recall / F1, confusion matrix, özellik önemi, karar ağacı ve yeni kayıt tahmini (haritada yıldız) |
| **İyileştirme** | GridSearchCV (uyarlanabilir `cv`: `min(5, en küçük sınıf örneği)`; 2'den az örnekte CV'siz) kalıcı "önce / sonra" sonucu, gürültüden arındırılmış özellik seçimi, eğitim verisine fit edilen PCA bileşen eğrisi, overfitting–underfitting eğrisi |
| **K-means Laboratuvarı** | sklearn kullanmadan numpy ile adım adım K-means: "Noktaları ata", "Merkezleri güncelle", "Otomatik çalıştır", inertia grafiği ve merkez izleri |
| **Hedef Arama** | Alanın hedef özellik çiftine (Müzik'te enerji ve valence, Otomobil'de mpg ve beygir gücü vb.) en yakın kayıtlar, haritada vurgu ve UTF-8 BOM CSV indirme |
| **Hakkında** | Veri kaynağı ve lisans şeffaflığı, proje özeti, algoritmalar ve ders konularıyla eşleşme tablosu |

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
