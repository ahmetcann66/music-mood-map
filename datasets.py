"""Çevrimdışı, tekrar üretilebilir hazır veri setleri ve katalog tanımları."""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from config import RANDOM_STATE


@dataclass(frozen=True)
class DatasetSpec:
    """Bir hazır veri setinin kimliği, sütunları ve görsel etiketleri."""
    id: str
    name: str
    icon: str
    description: str
    item_name: str
    group_name: str
    features: tuple
    labels: dict
    target_features: tuple
    target_title: str
    centers: tuple
    source_name: str = "Sentetik demo veri"
    source_kind: str = "Sentetik"
    source_url: str = ""
    source_license: str = "Belirtilmedi"
    source_accessed: str = ""
    real_file: str = ""


DATASET_CATALOG = (
    DatasetSpec(
        id="muzik", name="Müzik Ruh Hâli", icon="🎵",
        description="Şarkıları ses özelliklerine göre ruh hâllerine ayırır (varsayılan).",
        item_name="Şarkı", group_name="Sanatçı",
        features=("danceability", "energy", "valence", "tempo", "acousticness",
                  "instrumentalness", "speechiness", "liveness", "loudness"),
        labels={"danceability": "Dans edilebilirlik", "energy": "Enerji", "valence": "Neşe (Valence)",
                "tempo": "Tempo (BPM)", "acousticness": "Akustiklik", "instrumentalness": "Enstrümantallik",
                "speechiness": "Konuşma", "liveness": "Canlılık", "loudness": "Ses şiddeti (dB)"},
        target_features=("energy", "valence"),
        target_title="Ruh hâli çalma listesi",
        centers=(),
        source_name="Yerel CSV veya yerleşik demo veri",
        source_kind="Yerel veri / Demo",
    ),
    DatasetSpec(
        id="musteri", name="Müşteri Segmentasyonu", icon="🛍️",
        description="Alışveriş davranışlarına göre müşteri grupları oluşturur.",
        item_name="Müşteri", group_name="Şehir",
        features=("yas", "gelir", "alisveris_sikligi", "sepet_tutari", "sadakat",
                  "cevrimici_saat", "iade_orani", "kampanya_tepkisi", "uyelik_yili"),
        labels={"yas": "Yaş", "gelir": "Gelir", "alisveris_sikligi": "Alışveriş sıklığı",
                "sepet_tutari": "Sepet tutarı", "sadakat": "Sadakat puanı",
                "cevrimici_saat": "Çevrimiçi saat", "iade_orani": "İade oranı",
                "kampanya_tepkisi": "Kampanya tepkisi", "uyelik_yili": "Üyelik yılı"},
        target_features=("gelir", "sadakat"),
        target_title="Hedef profildeki müşteriler",
        centers=((0.25, 0.30, 0.25, 0.25, 0.25, 0.20, 0.20, 0.30, 0.20),
                 (0.35, 0.85, 0.80, 0.75, 0.85, 0.70, 0.20, 0.80, 0.75),
                 (0.70, 0.60, 0.45, 0.55, 0.50, 0.30, 0.75, 0.40, 0.60),
                 (0.45, 0.45, 0.70, 0.40, 0.65, 0.90, 0.30, 0.65, 0.35),
                 (0.80, 0.85, 0.30, 0.85, 0.90, 0.25, 0.15, 0.35, 0.90)),
    ),
    DatasetSpec(
        id="ogrenci", name="Öğrenci Performansı", icon="🎓",
        description="Çalışma alışkanlıklarına göre öğrenci profillerini gruplar.",
        item_name="Öğrenci", group_name="Bölüm",
        features=("ders_saatleri", "odev_notu", "sinav_notu", "devam_orani",
                  "uyku_saati", "sosyal_saat", "motivasyon", "stres", "kutuphane_saatleri"),
        labels={"ders_saatleri": "Ders saatleri", "odev_notu": "Ödev notu", "sinav_notu": "Sınav notu",
                "devam_orani": "Devam oranı", "uyku_saati": "Uyku", "sosyal_saat": "Sosyal saat",
                "motivasyon": "Motivasyon", "stres": "Stres", "kutuphane_saatleri": "Kütüphane"},
        target_features=("sinav_notu", "motivasyon"),
        target_title="Hedef performanstaki öğrenciler",
        centers=((0.85, 0.85, 0.85, 0.90, 0.75, 0.25, 0.85, 0.35, 0.85),
                 (0.35, 0.40, 0.35, 0.45, 0.80, 0.80, 0.40, 0.30, 0.25),
                 (0.60, 0.65, 0.60, 0.70, 0.50, 0.45, 0.60, 0.85, 0.60),
                 (0.25, 0.30, 0.25, 0.30, 0.35, 0.85, 0.25, 0.75, 0.20),
                 (0.75, 0.75, 0.70, 0.80, 0.65, 0.35, 0.75, 0.55, 0.70)),
    ),
    DatasetSpec(
        id="eticaret", name="E-Ticaret Ürünleri", icon="📦",
        description="Satış ve iade verileriyle ürün segmentleri bulur.",
        item_name="Ürün", group_name="Kategori",
        features=("fiyat", "degerlendirme", "satis_adedi", "iade_orani",
                  "kargo_suresi", "stok_devri", "indirim", "goruntulenme", "donusum"),
        labels={"fiyat": "Fiyat", "degerlendirme": "Değerlendirme", "satis_adedi": "Satış adedi",
                "iade_orani": "İade oranı", "kargo_suresi": "Kargo süresi", "stok_devri": "Stok devri",
                "indirim": "İndirim", "goruntulenme": "Görüntülenme", "donusum": "Dönüşüm"},
        target_features=("degerlendirme", "satis_adedi"),
        target_title="Hedef özelliklerdeki ürünler",
        centers=((0.85, 0.90, 0.80, 0.15, 0.30, 0.75, 0.20, 0.85, 0.80),
                 (0.25, 0.55, 0.75, 0.40, 0.70, 0.85, 0.75, 0.75, 0.55),
                 (0.70, 0.40, 0.25, 0.75, 0.80, 0.25, 0.60, 0.35, 0.25),
                 (0.20, 0.80, 0.35, 0.20, 0.25, 0.40, 0.15, 0.50, 0.65),
                 (0.55, 0.65, 0.60, 0.30, 0.45, 0.60, 0.40, 0.60, 0.60)),
    ),
    DatasetSpec(
        id="saglik", name="Sağlık ve Yaşam", icon="❤️",
        description="Yaşam tarzı ölçümlerinden sağlık profilleri çıkarır.",
        item_name="Kişi", group_name="Grup",
        features=("yas", "bmi", "adim", "uyku", "kalp_hizi", "kan_basinci",
                  "stres", "egzersiz", "beslenme"),
        labels={"yas": "Yaş", "bmi": "BMI", "adim": "Adım", "uyku": "Uyku",
                "kalp_hizi": "Kalp hızı", "kan_basinci": "Kan basıncı",
                "stres": "Stres", "egzersiz": "Egzersiz", "beslenme": "Beslenme"},
        target_features=("egzersiz", "beslenme"),
        target_title="Hedef yaşam tarzındaki kişiler",
        centers=((0.25, 0.30, 0.85, 0.80, 0.30, 0.30, 0.25, 0.85, 0.85),
                 (0.75, 0.75, 0.25, 0.40, 0.75, 0.75, 0.75, 0.25, 0.35),
                 (0.45, 0.45, 0.55, 0.65, 0.50, 0.45, 0.45, 0.55, 0.60),
                 (0.60, 0.65, 0.40, 0.30, 0.60, 0.65, 0.80, 0.30, 0.40),
                 (0.35, 0.35, 0.70, 0.75, 0.35, 0.35, 0.30, 0.70, 0.75)),
    ),
    DatasetSpec(
        id="banka", name="Banka İşlemleri", icon="🏦",
        description="Hesap ve kredi alışkanlıklarına göre müşteri kümeleri verir.",
        item_name="Hesap", group_name="Şube",
        features=("bakiye", "aylik_gelir", "kredi", "islem_sayisi", "gecikme",
                  "tasarruf", "yatirim", "kart_kullanim", "musteri_yasi"),
        labels={"bakiye": "Bakiye", "aylik_gelir": "Aylık gelir", "kredi": "Kredi tutarı",
                "islem_sayisi": "İşlem sayısı", "gecikme": "Gecikme günü", "tasarruf": "Tasarruf",
                "yatirim": "Yatırım", "kart_kullanim": "Kart kullanımı", "musteri_yasi": "Yaş"},
        target_features=("bakiye", "tasarruf"),
        target_title="Hedef finansal profildeki hesaplar",
        centers=((0.85, 0.85, 0.20, 0.60, 0.10, 0.90, 0.85, 0.55, 0.55),
                 (0.25, 0.35, 0.80, 0.75, 0.75, 0.20, 0.15, 0.80, 0.40),
                 (0.45, 0.50, 0.45, 0.35, 0.30, 0.50, 0.45, 0.35, 0.70),
                 (0.70, 0.75, 0.30, 0.85, 0.15, 0.70, 0.60, 0.90, 0.35),
                 (0.30, 0.40, 0.60, 0.25, 0.50, 0.35, 0.25, 0.25, 0.60)),
    ),
    DatasetSpec(
        id="spor", name="Sporcu Performansı", icon="🏃",
        description="Fiziksel test sonuçlarıyla sporcu profillerini ayırır.",
        item_name="Sporcu", group_name="Takım",
        features=("hiz", "dayaniklilik", "guc", "ceviklik", "esneklik",
                  "toparlanma", "antrenman_yuku", "uyku_kalitesi", "motivasyon"),
        labels={"hiz": "Hız", "dayaniklilik": "Dayanıklılık", "guc": "Güç", "ceviklik": "Çeviklik",
                "esneklik": "Esneklik", "toparlanma": "Toparlanma", "antrenman_yuku": "Antrenman yükü",
                "uyku_kalitesi": "Uyku kalitesi", "motivasyon": "Motivasyon"},
        target_features=("hiz", "dayaniklilik"),
        target_title="Hedef performanstaki sporcular",
        centers=((0.90, 0.85, 0.70, 0.85, 0.55, 0.80, 0.75, 0.80, 0.85),
                 (0.45, 0.90, 0.40, 0.45, 0.70, 0.75, 0.85, 0.75, 0.70),
                 (0.75, 0.45, 0.90, 0.50, 0.40, 0.55, 0.65, 0.60, 0.75),
                 (0.35, 0.35, 0.35, 0.80, 0.90, 0.45, 0.40, 0.55, 0.50),
                 (0.50, 0.55, 0.50, 0.55, 0.55, 0.30, 0.90, 0.35, 0.40)),
    ),
    DatasetSpec(
        id="otel", name="Otel Misafirleri", icon="🏨",
        description="Konaklama ve harcama alışkanlıklarına göre misafir grupları.",
        item_name="Misafir", group_name="Otel",
        features=("gun_sayisi", "oda_fiyati", "degerlendirme", "hizmet_kullanim",
                  "restoran_harcama", "iptal_sayisi", "sadakat", "oncelik", "sikayet"),
        labels={"gun_sayisi": "Konaklama günü", "oda_fiyati": "Oda fiyatı", "degerlendirme": "Değerlendirme",
                "hizmet_kullanim": "Hizmet kullanımı", "restoran_harcama": "Restoran harcaması",
                "iptal_sayisi": "İptal sayısı", "sadakat": "Sadakat", "oncelik": "Rezervasyon önceliği",
                "sikayet": "Şikayet"},
        target_features=("degerlendirme", "sadakat"),
        target_title="Hedef profildeki misafirler",
        centers=((0.80, 0.85, 0.90, 0.80, 0.85, 0.10, 0.90, 0.85, 0.10),
                 (0.25, 0.30, 0.65, 0.30, 0.25, 0.55, 0.30, 0.25, 0.45),
                 (0.55, 0.55, 0.55, 0.65, 0.55, 0.25, 0.60, 0.50, 0.25),
                 (0.70, 0.40, 0.40, 0.50, 0.45, 0.75, 0.35, 0.40, 0.80),
                 (0.35, 0.70, 0.80, 0.75, 0.75, 0.15, 0.75, 0.70, 0.15)),
    ),
    DatasetSpec(
        id="hava", name="Şehir Hava Kalitesi", icon="🌫️",
        description="Kirletici ölçümlerine göre şehir/hava profillerini kümeler.",
        item_name="Ölçüm", group_name="İstasyon",
        features=("pm25", "pm10", "no2", "o3", "so2", "co", "nem", "sicaklik", "ruzgar"),
        labels={"pm25": "PM2.5", "pm10": "PM10", "no2": "NO₂", "o3": "O₃", "so2": "SO₂",
                "co": "CO", "nem": "Nem", "sicaklik": "Sıcaklık", "ruzgar": "Rüzgâr"},
        target_features=("pm25", "ruzgar"),
        target_title="Hedef hava koşullarındaki ölçümler",
        centers=((0.85, 0.85, 0.80, 0.35, 0.75, 0.80, 0.65, 0.40, 0.20),
                 (0.20, 0.25, 0.25, 0.80, 0.20, 0.25, 0.75, 0.75, 0.85),
                 (0.45, 0.50, 0.50, 0.55, 0.45, 0.50, 0.50, 0.55, 0.50),
                 (0.65, 0.60, 0.75, 0.25, 0.60, 0.65, 0.30, 0.25, 0.25),
                 (0.30, 0.35, 0.35, 0.65, 0.30, 0.35, 0.85, 0.60, 0.70)),
    ),
    DatasetSpec(
        id="film", name="Film / Dizi Önerisi", icon="🎬",
        description="İçerik özelliklerine göre benzer yapımları gruplar.",
        item_name="Yapım", group_name="Yönetmen",
        features=("sure", "puan", "yil", "butce", "hasilat", "oy_sayisi",
                  "aksiyon", "dram", "komedi"),
        labels={"sure": "Süre", "puan": "Puan", "yil": "Yıl", "butce": "Bütçe", "hasilat": "Hasılat",
                "oy_sayisi": "Oy sayısı", "aksiyon": "Aksiyon", "dram": "Dram", "komedi": "Komedi"},
        target_features=("puan", "aksiyon"),
        target_title="Hedef özelliklerdeki yapımlar",
        centers=((0.80, 0.90, 0.70, 0.85, 0.90, 0.85, 0.90, 0.35, 0.20),
                 (0.65, 0.85, 0.45, 0.35, 0.45, 0.75, 0.15, 0.90, 0.25),
                 (0.35, 0.70, 0.60, 0.25, 0.30, 0.55, 0.20, 0.25, 0.90),
                 (0.85, 0.60, 0.85, 0.60, 0.55, 0.50, 0.55, 0.55, 0.45),
                 (0.45, 0.50, 0.30, 0.45, 0.40, 0.35, 0.75, 0.40, 0.60)),
    ),
)

DATASET_CATALOG = (
    DatasetSpec(
        id="muzik", name="Müzik", icon="🎵",
        description="Spotify ses özellikleriyle şarkı profilleri ve benzer kayıtları keşfedin.",
        item_name="Şarkı", group_name="Sanatçı",
        features=("danceability","energy","valence","tempo","acousticness","instrumentalness","speechiness","liveness","loudness"),
        labels={"danceability":"Dans edilebilirlik","energy":"Enerji","valence":"Neşe","tempo":"Tempo (BPM)",
                "acousticness":"Akustiklik","instrumentalness":"Enstrümantallik","speechiness":"Konuşma",
                "liveness":"Canlılık","loudness":"Ses şiddeti (dB)"},
        target_features=("energy","valence"), target_title="Ruh hâli çalma listesi", centers=(),
        source_name="BayesRules Spotify verisi", source_kind="Gerçek veri",
        source_url="https://github.com/vincentarelbundock/Rdatasets/blob/master/csv/bayesrules/spotify.csv",
        source_license="R package data license varies; verify source", real_file="spotify.csv",
    ),
    DatasetSpec(
        id="otomobil", name="Otomobil", icon="🚗",
        description="Benzin tüketimi, motor hacmi, ağırlık ve yıllara göre araç profilleri.",
        item_name="Araç", group_name="Ülke",
        features=("mpg","cylinders","displacement","horsepower","weight","acceleration","model_year"),
        labels={"mpg":"Yakıt verimliliği (MPG)","cylinders":"Silindir","displacement":"Motor hacmi",
                "horsepower":"Beygir gücü","weight":"Ağırlık","acceleration":"İvme","model_year":"Model yılı"},
        target_features=("mpg","horsepower"), target_title="Verimli araç benzerleri", centers=(),
        source_name="Seaborn mpg veri seti", source_kind="Gerçek veri",
        source_url="https://github.com/mwaskom/seaborn-data/blob/master/mpg.csv",
        source_license="Seaborn repository does not assert one license for every sample", real_file="mpg.csv",
    ),
    DatasetSpec(
        id="spor", name="Spor", icon="⚽",
        description="Lig, takım, sezon, gol ve maç sonuçlarını karşılaştırın.",
        item_name="Maç", group_name="Lig",
        features=("home_goals","away_goals","total_goals","first_goal_time"),
        labels={"home_goals":"Ev sahibi golü","away_goals":"Deplasman golü","total_goals":"Toplam gol",
                "first_goal_time":"İlk gol dakikası"},
        target_features=("home_goals","away_goals"), target_title="Benzer maç profilleri", centers=(),
        source_name="Football Results Dataset", source_kind="Gerçek veri",
        source_url="https://github.com/ddevetak/football-results-dataset",
        source_license="CC BY 4.0",
        real_file="football.csv",
    ),
    DatasetSpec(
        id="finans", name="Finans", icon="📈",
        description="DJIA endeksi tarihsel kapanış değerini ve değişimini inceleyin.",
        item_name="Gün", group_name="Endeks",
        features=("value","year","month"),
        labels={"value":"DJIA değeri","year":"Yıl","month":"Ay"},
        target_features=("value","month"), target_title="Benzer piyasa günleri", centers=(),
        source_name="Dow Jones Industrial Average", source_kind="Gerçek veri",
        source_url="https://github.com/vincentarelbundock/Rdatasets/blob/master/csv/stevedata/DJIA.csv",
        source_license="R package data license varies; verify source", real_file="djia.csv",
    ),
    DatasetSpec(
        id="gayrimenkul", name="Gayrimenkul", icon="🏠",
        description="Fiyat, arsa büyüklüğü, oda ve bina özelliklerine göre konutları keşfedin.",
        item_name="Konut", group_name="Bölge",
        features=("price","lotsize","bedrooms","bathrms","stories","garagepl"),
        labels={"price":"Fiyat","lotsize":"Arsa büyüklüğü","bedrooms":"Yatak odası","bathrms":"Banyo",
                "stories":"Kat","garagepl":"Garaj kapasitesi"},
        target_features=("price","lotsize"), target_title="Benzer konutlar", centers=(),
        source_name="Ecdat Housing", source_kind="Gerçek veri",
        source_url="https://github.com/vincentarelbundock/Rdatasets/blob/master/csv/Ecdat/Housing.csv",
        source_license="R package data license varies; verify source", real_file="housing.csv",
    ),
    DatasetSpec(
        id="film", name="Film ve Sinema", icon="🎬",
        description="Film yılı, süresi, bütçesi, puanı ve oy sayısını karşılaştırın.",
        item_name="Film", group_name="MPAA",
        features=("year","length","budget","rating","votes"),
        labels={"year":"Yıl","length":"Süre (dk)","budget":"Bütçe","rating":"Puan","votes":"Oy sayısı"},
        target_features=("rating","votes"), target_title="Benzer yapımlar", centers=(),
        source_name="ggplot2movies", source_kind="Gerçek veri",
        source_url="https://github.com/vincentarelbundock/Rdatasets/blob/master/csv/ggplot2movies/movies.csv",
        source_license="R package data license varies; verify source", real_file="movies.csv",
    ),
    DatasetSpec(
        id="eticaret", name="E-Ticaret", icon="📦",
        description="Gerçek elmas ürün özellikleriyle fiyat, ağırlık ve kalite segmentlerini keşfedin.",
        item_name="Ürün", group_name="Kesim",
        features=("carat","depth","table","price","x","y","z"),
        labels={"carat":"Karat","depth":"Derinlik","table":"Tabla","price":"Fiyat","x":"Boyut X","y":"Boyut Y","z":"Boyut Z"},
        target_features=("price","carat"), target_title="Benzer ürünler", centers=(),
        source_name="Seaborn diamonds", source_kind="Gerçek veri",
        source_url="https://github.com/mwaskom/seaborn-data/blob/master/diamonds.csv",
        source_license="Seaborn repository does not assert one license for every sample", real_file="diamonds.csv",
    ),
    DatasetSpec(
        id="saglik", name="Sağlık ve Yaşam", icon="❤️",
        description="Ülkelerin sağlık harcaması ve yaşam beklentisi zaman serisini inceleyin.",
        item_name="Ülke-Yıl", group_name="Ülke",
        features=("year","health_spending_per_person_ppp","health_spending_pct_gdp","life_expectancy_years"),
        labels={"year":"Yıl","health_spending_per_person_ppp":"Kişi başı sağlık harcaması",
                "health_spending_pct_gdp":"GSYİH içindeki sağlık payı","life_expectancy_years":"Yaşam beklentisi"},
        target_features=("health_spending_per_person_ppp","life_expectancy_years"), target_title="Benzer sağlık profilleri", centers=(),
        source_name="Health spending and life expectancy", source_kind="Gerçek veri",
        source_url="https://github.com/datasets/health-spending-and-life-expectancy",
        source_license="CC BY 4.0",
        real_file="health.csv",
    ),
    DatasetSpec(
        id="hava", name="Hava ve Çevre", icon="🌦️",
        description="Şehir ve gün bazında sıcaklık, nem, rüzgar ve yağış ölçümlerini karşılaştırın.",
        item_name="Gözlem", group_name="Şehir",
        features=("year","month","day","high_temp","avg_temp","low_temp","avg_humidity","avg_wind","precip"),
        labels={"year":"Yıl","month":"Ay","day":"Gün","high_temp":"Yüksek sıcaklık","avg_temp":"Ortalama sıcaklık",
                "low_temp":"Düşük sıcaklık","avg_humidity":"Ortalama nem","avg_wind":"Ortalama rüzgar","precip":"Yağış"},
        target_features=("avg_temp","precip"), target_title="Benzer hava koşulları", centers=(),
        source_name="Mosaic Weather", source_kind="Gerçek veri",
        source_url="https://github.com/vincentarelbundock/Rdatasets/blob/master/csv/mosaicData/Weather.csv",
        source_license="R package data license varies; verify source", real_file="weather.csv",
    ),
    DatasetSpec(
        id="teknoloji", name="Teknoloji", icon="💻",
        description="Apple hissesi açılış, kapanış, hacim ve hareketli ortalama verilerini inceleyin.",
        item_name="Gün", group_name="Sektör",
        features=("AAPL.Open","AAPL.High","AAPL.Low","AAPL.Close","AAPL.Volume","AAPL.Adjusted","dn","mavg","up"),
        labels={"AAPL.Open":"Açılış","AAPL.High":"En yüksek","AAPL.Low":"En düşük","AAPL.Close":"Kapanış",
                "AAPL.Volume":"İşlem hacmi","AAPL.Adjusted":"Düzeltilmiş kapanış","dn":"Alt bant",
                "mavg":"Hareketli ortalama","up":"Üst bant"},
        target_features=("AAPL.Close","AAPL.Volume"), target_title="Benzer piyasa günleri", centers=(),
        source_name="Plotly Apple finance charts", source_kind="Gerçek veri",
        source_url="https://github.com/plotly/datasets/blob/master/finance-charts-apple.csv",
        source_license="MIT",
        real_file="apple.csv",
    ),
    DatasetSpec(
        id="sarap", name="Şarap Kalitesi", icon="🍷",
        description="Portekiz kırmızı şarap örneklerini kimyasal ölçümler ve kalite puanıyla inceleyin.",
        item_name="Şarap örneği", group_name="Kalite",
        features=("fixed acidity","volatile acidity","citric acid","residual sugar","chlorides",
                  "free sulfur dioxide","total sulfur dioxide","alcohol","density","pH","sulphates"),
        labels={"fixed acidity":"Sabit asitlik","volatile acidity":"Uçucu asitlik","citric acid":"Sitrik asit",
                "residual sugar":"Kalan şeker","chlorides":"Klorür","free sulfur dioxide":"Serbest SO₂",
                "total sulfur dioxide":"Toplam SO₂","alcohol":"Alkol (%)","density":"Yoğunluk",
                "pH":"pH","sulphates":"Sülfat","quality":"Kalite puanı"},
        target_features=("alcohol","quality"), target_title="Alkol ve kalite hedefindeki şarap örnekleri",
        centers=(),
        source_name="UCI Wine Quality · Cortez et al. (2009)", source_kind="Gerçek veri",
        source_url="https://archive.ics.uci.edu/dataset/186/wine+quality",
        source_license="CC BY 4.0 · Cortez et al. (2009)", real_file="winequality-red.csv",
    ),
)

DATASET_BY_ID = {spec.id: spec for spec in DATASET_CATALOG}
GROUPS = ("Merkez", "Kuzey", "Güney", "Doğu", "Batı", "Kıyı", "İç Bölge")


def get_spec(dataset_id: str) -> DatasetSpec:
    """Veri seti kimliğine göre katalog kaydını döndürür."""
    return DATASET_BY_ID.get(dataset_id, DATASET_CATALOG[0])


def generate_dataset(dataset_id: str, n_rows: int = 800) -> pd.DataFrame:
    """Seçilen hazır veri setini 0-1 aralığında, 5 küme + %2 aykırı ile üretir."""
    spec = get_spec(dataset_id)
    centers = np.array(spec.centers, dtype=float)
    rng = np.random.default_rng(RANDOM_STATE)
    groups = rng.integers(0, len(centers), size=n_rows)
    noise = rng.random(n_rows) < 0.02
    data = centers[groups] + rng.normal(0, 0.065, (n_rows, len(spec.features)))
    data[noise] = rng.random((int(noise.sum()), len(spec.features)))
    data = np.clip(data, 0.0, 1.0)

    df = pd.DataFrame(data, columns=list(spec.features))
    df.insert(0, "artists", rng.choice(GROUPS, size=n_rows))
    df.insert(0, "track_name", [f"{spec.item_name} {i + 1}" for i in range(n_rows)])
    return df
