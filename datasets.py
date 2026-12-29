"""Çevrimdışı, tekrar üretilebilir hazır veri setleri ve katalog tanımları."""

from dataclasses import dataclass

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


def get_spec(dataset_id: str) -> DatasetSpec:
    """Veri seti kimliğine göre katalog kaydını döndürür."""
    return DATASET_BY_ID.get(dataset_id, DATASET_CATALOG[0])
