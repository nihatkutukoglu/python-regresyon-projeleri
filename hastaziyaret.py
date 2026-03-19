import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import preprocessing
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# os.path.abspath(__file__) ile bu dosyanın tam yolunu buluyoruz.
# os.path.dirname ile dosyanın bulunduğu klasörün yolunu current_dir değişkenine atıyoruz.
current_dir = os.path.dirname(os.path.abspath(__file__))

# current_dir ile veri setinin adını birleştirerek verisetinin tam yolunu elde ediyoruz.
# Dosya 07 REGRESSION klasöründe olduğu için yolu düzeltiyoruz
file_path = os.path.join(current_dir, "07 REGRESSION", "community_health.csv")

# pandas'ın read_csv fonksiyonunu kullanarak veri setini okuyor ve df (dataframe) değişkenine atıyoruz.
df = pd.read_csv(file_path)

# ========================================================================================================
# KEŞİFÇİ VERİ ANALİZİ (EDA - EXPLORATORY DATA ANALYSIS)
# ========================================================================================================
# Bu bölümde veriyi anlamaya çalışıyoruz. Satır sayısı kaç? Sütunlar ne? Eksik veri var mı?
# Modeli kurmadan önce veriyi tanımak çok önemlidir.

# 1. Veriye İlk Bakış (Head)
# df.head(): Tablonun ilk 5 satırını gösterir. Verinin neye benzediğini hızlıca görmek içindir.
print("\n##################### İlk 5 Satır (Head) #####################")
print("Bu kod (df.head()), verisetinin en başındaki 5 satırı ekrana basar.")
print(df.head())
print("-----------------------------------------------------------\n")

# 2. Sütun İsimleri (Columns)
# df.columns: Tablodaki başlıkları (özellik isimlerini) listeler.
print("##################### Sütun İsimleri (Columns) #####################")
print(
    "Bu kod (df.columns), verisetindeki tüm sütunların (değişkenlerin) isimlerini listeler."
)
print(df.columns)
print("-----------------------------------------------------------\n")

# 3. Boyut Bilgisi (Shape)
# df.shape: Verinin boyutunu (satır sayısı, sütun sayısı) söyler. Örn: (1000, 11) -> 1000 satır, 11 sütun.
print("##################### Boyut Bilgisi (Shape) #####################")
print(
    "Bu kod (df.shape), verisetinin kaç satır ve kaç sütundan oluştuğunu (satır, sütun) şeklinde gösterir."
)
print(df.shape)
print("-----------------------------------------------------------\n")

# 4. Genel Bilgiler (Info)
# df.info(): Sütunların veri tiplerini (int, float, object), boş değer olup olmadığını ve bellek kullanımını gösterir.
# Özet bir röntgen gibidir.
print("##################### Genel Bilgiler (Info) #####################")
print(
    "Bu kod (df.info()), her sütunun veri tipini (sayı mı yazı mı) ve dolu/boş durumunu özetler."
)
print(df.info())
print("-----------------------------------------------------------\n")

# 5. Eksik Değerler (Null Values)
# df.isnull().sum(): Her sütunda kaç tane boş hücre (NaN) olduğunu sayar.
# Makine öğrenmesi modelleri genelde boş değer sevmez, bunları doldurmak veya silmek gerekir.
print("##################### Eksik Değerler (Null Values) #####################")
print("Bu kod (df.isnull().sum()), sütunlarda kaç tane eksik/boş veri olduğunu sayar.")
print(df.isnull().sum())
print("-----------------------------------------------------------\n")

# 6. İstatistiksel Özet (Describe)
# df.describe(): Sadece sayısal sütunlar için ortalama, standart sapma, minimum, maksimum, çeyreklikler gibi istatistikleri verir.
# Verideki anormallikleri veya dağılımı anlamak için kritiktir.
print("##################### İstatistiksel Özet (Describe) #####################")
print(
    "Bu kod (df.describe()), sayısal verilerin ortalamasını, minimumunu, maksimumunu hesaplar."
)
print(df.describe())
print("-----------------------------------------------------------\n")

# 7. Tekrar Eden Veriler (Duplicates)
# df.duplicated().sum(): Tamamen aynı olan satırları bulur ve sayısını verir.
# Aynı veri iki kere yazıldıysa modelin dengesini bozabilir.
print("##################### Tekrar Eden Veriler (Duplicated) #####################")
print("Bu kod, verisetinde birbirinin aynısı olan (kopya) satır sayısını gösterir.")
print(f"Toplam Tekrar Eden Satır Sayısı: {df.duplicated().sum()}")
print("-----------------------------------------------------------\n")

# 8. Eşsiz Değer Sayısı (Nunique)
# df.nunique(): Her sütunda kaç farklı değer olduğunu gösterir.
# Örneğin "cinsiyet" sütununda 2 (kadın, erkek) gibi. Kategorik değişkenleri anlamak için iyidir.
print("##################### Eşsiz Değer Sayısı (Nunique) #####################")
print("Bu kod, her sütunda kaç farklı çeşit değer olduğunu sayar.")
print(df.nunique())
print("-----------------------------------------------------------\n")

# 11. Eksik Değerlerin Yüzdelik Oranı
# Eksik değer miktarının verisetinin tamamına oranını görmek, silip silmemeye karar vermede yardımcı olur.
print("##################### Eksik Değerlerin Yüzdesi #####################")

# Eksik verilerin (null) sayısını df uzunluğuna bölüm 100 ile çarparak yüzde çıkarıyoruz.
eksik_yuzde = (df.isnull().sum() / len(df)) * 100

# Sadece yüzdenin 0'dan büyük olduğu yani eksik veri ihtiva edenleri ayırıyoruz.
eksik_olanlar = eksik_yuzde[eksik_yuzde > 0]

# Eğer bu ayrılan listede en az 1 tane bile sütun varsa;
if len(eksik_olanlar) > 0:
    # Bu sütunları sahip oldukları eksiklik yüzdesine göre yüksekten düşüğe doğru (descending) sıralayıp yazdırıyoruz.
    print(eksik_olanlar.sort_values(ascending=False))
else:
    # Eğer listede hiçbir sütun yoksa doğrudan eksik verinin bulunmadığını yazdırıyoruz.
    print("Veri setinde eksik veri bulunmamaktadır!")
print("-----------------------------------------------------------\n")

# =================================================================================================
# 2. VERİ VİZÜELLEŞTİRME (DATA VISUALIZATION)
# =================================================================================================
# Bu bölümde veriyi grafiklerle görselleştiriyoruz ve daha iyi anlamaya çalışıyoruz.

# 1. Korelasyon Heatmap (Sayısal değişkenler arasındaki ilişkiler)
print("\n##################### Korelasyon Heatmap #####################")
print(
    "Sayısal değişkenler arasındaki korelasyonu gösteren ısı haritası oluşturuluyor..."
)

plt.figure(figsize=(10, 8))
sns.heatmap(
    df.corr(numeric_only=True), annot=True, cmap="coolwarm", center=0, fmt=".2f"
)
plt.title("Sayısal Değişkenler Arasındaki Korelasyon", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(
    os.path.join(current_dir, "01_korelasyon_heatmap.png"), dpi=300, bbox_inches="tight"
)

print("Grafik kaydedildi: 01_korelasyon_heatmap.png\n")

# 2. Sayısal Değişkenlerin Dağılım Grafikleri (Distribution Plots)
print("##################### Sayısal Değişkenlerin Dağılımı #####################")
print("Her sayısal değişkenin dağılım histogramı oluşturuluyor...")

numeric_cols = df.select_dtypes(include=[np.number]).columns
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.ravel()

for idx, col in enumerate(numeric_cols):
    axes[idx].hist(df[col], bins=30, color="skyblue", edgecolor="black", alpha=0.7)
    axes[idx].set_title(f"{col} Dağılımı", fontweight="bold")
    axes[idx].set_xlabel(col)
    axes[idx].set_ylabel("Frekans")
    axes[idx].grid(axis="y", alpha=0.3)

# Son boş subplot'ı gizle
axes[-1].axis("off")

plt.suptitle(
    "Sayısal Değişkenlerin Dağılımları", fontsize=16, fontweight="bold", y=1.00
)
plt.tight_layout()
plt.savefig(
    os.path.join(current_dir, "02_dagılım_histogramları.png"),
    dpi=300,
    bbox_inches="tight",
)

print("Grafik kaydedildi: 02_dagılım_histogramları.png\n")

# 3. Box Plot (Aykırı Değer Tespiti)
print("##################### Box Plot - Aykırı Değer Tespiti #####################")
print("Her sayısal değişkenin kutu grafiği oluşturuluyor...")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.ravel()

for idx, col in enumerate(numeric_cols):
    axes[idx].boxplot(df[col], vert=True)
    axes[idx].set_title(f"{col} Box Plot", fontweight="bold")
    axes[idx].set_ylabel(col)
    axes[idx].grid(axis="y", alpha=0.3)

axes[-1].axis("off")

plt.suptitle("Aykırı Değer Analizi (Box Plot)", fontsize=16, fontweight="bold", y=1.00)
plt.tight_layout()
plt.savefig(
    os.path.join(current_dir, "03_boxplot_aykırı_değerler.png"),
    dpi=300,
    bbox_inches="tight",
)

print("Grafik kaydedildi: 03_boxplot_aykırı_değerler.png\n")

# 4. Kategorik Değişkenlerin Frekans Dağılımı
print(
    "##################### Kategorik Değişkenlerin Frekans Dağılımı #####################"
)
print("Kategorik değişkenlerin dağılımı oluşturuluyor...")

categorical_cols = df.select_dtypes(include=["object", "string"]).columns
fig, axes = plt.subplots(1, len(categorical_cols), figsize=(12, 4))

if len(categorical_cols) == 1:
    axes = [axes]

for idx, col in enumerate(categorical_cols):
    value_counts = df[col].value_counts()
    axes[idx].bar(
        value_counts.index,
        value_counts.values,
        color="coral",
        edgecolor="black",
        alpha=0.7,
    )
    axes[idx].set_title(f"{col} Frekansı", fontweight="bold")
    axes[idx].set_xlabel(col)
    axes[idx].set_ylabel("Sayı")
    axes[idx].tick_params(axis="x", rotation=45)
    axes[idx].grid(axis="y", alpha=0.3)

plt.suptitle(
    "Kategorik Değişkenlerin Frekans Dağılımları",
    fontsize=16,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout()
plt.savefig(
    os.path.join(current_dir, "04_kategorik_frekans.png"), dpi=300, bbox_inches="tight"
)

print("Grafik kaydedildi: 04_kategorik_frekans.png\n")

# 5. Pair Plot (Değişkenler Arası İlişkiler)
print(
    "##################### Pair Plot - Değişkenler Arası İlişkiler #####################"
)
print(
    "Tüm değişkenlerin birbirleriyle olan ilişkileri gösteren pair plot oluşturuluyor..."
)

sns.set_style("whitegrid")
pairplot = sns.pairplot(df, diag_kind="kde", plot_kws={"alpha": 0.6, "s": 50})
pairplot.fig.suptitle(
    "Pair Plot - Değişkenler Arası İlişkiler", fontsize=16, fontweight="bold", y=0.995
)
plt.savefig(os.path.join(current_dir, "05_pairplot.png"), dpi=300, bbox_inches="tight")

print("Grafik kaydedildi: 05_pairplot.png\n")

# 6. Sayısal Değişkenlerin KDE Grafikleri
print(
    "##################### KDE Grafikleri (Kernel Density Estimation) #####################"
)
print("Sayısal değişkenlerin olasılık yoğunluk fonksiyonu oluşturuluyor...")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.ravel()

for idx, col in enumerate(numeric_cols):
    df[col].plot(kind="kde", ax=axes[idx], color="green", linewidth=2)
    axes[idx].set_title(f"{col} KDE Grafiği", fontweight="bold")
    axes[idx].set_xlabel(col)
    axes[idx].set_ylabel("Yoğunluk")
    axes[idx].grid(alpha=0.3)

axes[-1].axis("off")

plt.suptitle(
    "KDE Grafikleri (Kernel Density Estimation)", fontsize=16, fontweight="bold", y=1.00
)
plt.tight_layout()
plt.savefig(
    os.path.join(current_dir, "06_kde_grafikleri.png"), dpi=300, bbox_inches="tight"
)

print("Grafik kaydedildi: 06_kde_grafikleri.png\n")

# 7. Eksik Verilerin Görselleştirilmesi
print("##################### Eksik Verilerin Görselleştirilmesi #####################")
missing_data = df.isnull().sum()
if missing_data.sum() > 0:
    plt.figure(figsize=(10, 5))
    missing_data.plot(kind="bar", color="red", alpha=0.7, edgecolor="black")
    plt.title("Eksik Verilerin Dağılımı", fontsize=14, fontweight="bold")
    plt.xlabel("Sütunlar")
    plt.ylabel("Eksik Veri Sayısı")
    plt.tight_layout()
    plt.savefig(
        os.path.join(current_dir, "07_eksik_veriler.png"), dpi=300, bbox_inches="tight"
    )

    print("Grafik kaydedildi: 07_eksik_veriler.png\n")
else:
    print("Veri setinde eksik veri bulunmadığı için bu grafik oluşturulmadı.\n")

print("Tüm EDA görselleştirmeleri tamamlandı!\n")

# =================================================================================================
# 3. Veri Temizleme (Data Cleaning)
# =================================================================================================
# Veri setinde hatalı, boş veya gereksiz satırları temizleme aşamasıdır.

# -------------------------------------------------------------------------------------------------
# 122. Satırın (ve diğer bozuklukların) Nasıl Tespit Edileceğini Gösteren Taramalar:
# -------------------------------------------------------------------------------------------------

# Yöntem 1: Tamamı Boş Olan Satırları Aratarak (Tüm sütunları NaN olanlar)
print("\n##################### Tamamı Boş Olan Satırlar #####################")
print("Bütün sütunları boş (NaN) olan işlevsiz satırları gösterir:")

# axis=1 belirterek satır bazında tüm değerleri NaN olan satırları filtreleyip gösteriyoruz.
print(df[df.isnull().all(axis=1)])
print("-----------------------------------------------------------\n")

# Yöntem 2: İçinde En Az Bir Tane Boşluk Olan Satırlara Bakarak
print("##################### En Az Bir Kayıp Veri Olan Satırlar #####################")
print(
    "İçinde en az bir eksik/bozuk veri olan tüm satırları yakalar (örneğin 122, 123 ve diğerleri):"
)

# axis=1 bazında satırlarda en az bir (any) tane bile NaN veri bulunduran satırları gösteriyoruz.
print(df[df.isnull().any(axis=1)])
print("-----------------------------------------------------------\n")

# Yöntem 3: Belirli Bir Sütundaki Anormallikleri Tespit Ederek (Örn: 'day' sütunu)
print(
    "##################### 'day' Sütunundaki Farklı Değerler (Unique) #####################"
)
print(
    "Gün değerlerinin arasında kelime veya NaN varsa verinin ortasında bozukluk/başlık var demektir:"
)

# Sadece 'day' isimli sütunu seçip o sütunun içerdiği tüm farklı değer tiplerini benzersiz(unique) olarak sıralatıyoruz.
print(df["age"].unique())
print("-----------------------------------------------------------\n")

print(df["gender"].unique())
print("-----------------------------------------------------------\n")

print(df["race/ethnicity"].unique())
print("-----------------------------------------------------------\n")

# =================================================================================================
# 4. AYKIRI DEGERLERI IŞLEME (OUTLIER HANDLING)
# =================================================================================================
print(
    "\n##################### AYKIRI DEGER ANALIZI VE IŞLEMESI #####################\n"
)

# Sayısal sütunlar için aykırı değer analizi
numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

print(f"Aykiri deger analizi yapilan sutunlar: {numeric_columns}\n")

# IQR yöntemi ile aykırı değerleri bulma
outlier_indices_list = []

for col in numeric_columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Bu sutundaki aykırı değerleri bul
    col_outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)].index.tolist()
    outlier_indices_list.extend(col_outliers)

    n_outliers = len(col_outliers)
    if n_outliers > 0:
        print(f"Sutun: {col}")
        print(f"  Alt Sinir: {lower_bound:.2f}, Ust Sinir: {upper_bound:.2f}")
        print(f"  Aykiri deger sayisi: {n_outliers} ({n_outliers/len(df)*100:.2f}%)\n")

# Ayni satırda birden fazla aykırı deger varsa sayı azalabilir
unique_outlier_indices = list(set(outlier_indices_list))
print(f"Toplam Benzersiz Aykiri Deger Satiri: {len(unique_outlier_indices)}")
print(f"Veri Setinin %: {len(unique_outlier_indices)/len(df)*100:.2f}%\n")

# Aykırı değerleri silme (IQR yöntemi kullanarak)
print("Aykiri Degerler Işlensin Metodu: IQR + Silme (Aykiri satırlar kaldırılacak)")
print(f"Orijinal veri setinin boyutu: {df.shape}")

# Silme metodu - aykırı değer içeren tüm satırları kaldır
df_cleaned = df.drop(unique_outlier_indices)

print(f"Temizlenen veri setinin boyutu: {df_cleaned.shape}")
print(f"Silinen satir sayisi: {len(df) - len(df_cleaned)}")
print(f"Kalan veri %: {len(df_cleaned)/len(df)*100:.2f}%\n")

# Aykırı değer işlemesinden sonra veri hakkında bilgi
print("Temizlenen Verinin İstatistikleri:")
print(df_cleaned.describe())
print()

# Veriyi güncelle
df = df_cleaned

print("Aykiri deger isleme tamamlandi!\n")
print("=" * 80 + "\n")

# =================================================================================================
# 4. VERİ ENCODİNG VE PREPROSESİNG
# =================================================================================================
# Kategorik değişkenleri sayısal forma dönüştürmek gerekir çünkü makine öğrenmesi modelleri
# sadece sayısal verilerle çalışabilir.

print("\n##################### Veri Encoding #####################\n")

# 1. Gender Encoding (Binary: Female=0, Male=1)
print("1. Gender Encoding (Binary Encoding)")
print("   Oncesi - Gender Degerleri:", df["gender"].unique())
df["gender"] = df["gender"].map({"female": 0, "male": 1})
print("   Sonrasi - Gender Degerleri:", df["gender"].unique())
print("   Female --> 0, Male --> 1\n")

# 2. Race/Ethnicity Encoding (One-Hot Encoding)
# Race/Ethnicity nominal bir degiskendir (siralansı yoktur), bu yuzden One-Hot Encoding kullanıyoruz
print("2. Race/Ethnicity Encoding (One-Hot Encoding)")
print("   Oncesi - Race/Ethnicity Degerleri:", df["race/ethnicity"].unique())
print("   Yontem: One-Hot Encoding (Her kategori icin ayri sutun olustur)")

# One-Hot Encoding: get_dummies kullanarak
df_encoded = pd.get_dummies(
    df, columns=["race/ethnicity"], prefix="race", drop_first=False
)

print("   Sonrasi - Olusturulan Sutunlar:")
race_columns = [col for col in df_encoded.columns if col.startswith("race_")]
for col in race_columns:
    print(f"     - {col}")
print()

# Encoding sonrasi veriyi guncelle
df = df_encoded

print("##################### Encoding Sonrasi Veri Yapisi #####################")
print(f"Veri Şekli (Shape): {df.shape}")
print(f"Sütun Sayısı: {len(df.columns)}")
print(f"Sütun İsimleri: {list(df.columns)}\n")

print("Encodlenen Verisetinin İlk 5 Satırı:")
print(df.head())
print("-----------------------------------------------------------\n")

# =================================================================================================
# 5. FEATURE ENGINEERING (OZELLIK MIMARISI)
# =================================================================================================
print("\n##################### FEATURE ENGINEERING #####################\n")

# Orijinal feature sayısını kaydet
n_original_features = len(df.columns) - 1  # visits dişında

print(f"Orijinal Feature Sayısı: {n_original_features}")
print(f"Orijinal Sutunlar: {list(df.drop('visits', axis=1).columns)}\n")

# 1. Polynomial Features (2. derece polinom - kareleri ekle)
print("1. Polynomial Features (Derecesi: 2) eklenyor...")

# Sayısal sutunları seç (one-hot encoded kategorik sutunlar hariç)
numeric_cols_for_poly = ["age", "gender", "weight", "height"]

# Polynomial features oluştur
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly_features = poly.fit_transform(df[numeric_cols_for_poly])
X_poly_features_df = pd.DataFrame(
    X_poly_features,
    columns=poly.get_feature_names_out(numeric_cols_for_poly),
    index=df.index,
)

print(f"   Olusturulan Polynomial Features: {X_poly_features_df.shape[1]}")
print(f"   Ornekler: {list(X_poly_features_df.columns[-5:])}\n")

# 2. Interaction Features (Manuel olarak bazı önemli etkileşimler)
print("2. Interaction Features (Manuel) eklenyor...")

# BMI hesapla: weight / (height^2)
# Assume: height is in inches, so convert to meters first
df["BMI"] = df["weight"] / (df["height"] ** 2 // 12) ** 2

# Age ve Weight etkileşimi
df["Age_Weight_Interaction"] = df["age"] * df["weight"]

# Age ve Height etkileşimi
df["Age_Height_Interaction"] = df["age"] * df["height"]

print("   BMI = weight / height^2")
print("   Age_Weight_Interaction = age * weight")
print("   Age_Height_Interaction = age * height\n")

# 3. Polynomial Features'ı orijinal dataframe'e ekle
print("3. Polynomial Features orijinal veri setine ekleniyor...")

# Polynomial features'ı orijinal features'a ekle
for col in X_poly_features_df.columns:
    if col not in numeric_cols_for_poly:  # Orijinal sutunları tekrar ekleme
        df[col] = X_poly_features_df[col]

print(f"   Toplam Feature Sayısı (Engineered): {len(df.columns) - 1}")
print(f"   Eklenen Feature Sayısı: {len(df.columns) - 1 - n_original_features}\n")

print("Feature Engineering Tamamlandi!\n")
print("=" * 80 + "\n")


X = df.drop("visits", axis=1)
y = df["visits"]

print("##################### Train-Test Ayrilmasi #####################")
print(f"X Sekli (Tum Features - Engineered): {X.shape}")
print(f"y Sekli (Target - visits): {y.shape}")
print(f"Feature Sayisi: {X.shape[1]}")
print(f"Gozlem Sayisi: {X.shape[0]}\n")

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
print(f"Mean Squared Error: {mse:.2f}")
print(f"R^2 Score: {r2:.2f}")
print(f"Mean Absolute Error: {mae:.2f}")

# Regularizasyon modelleri: Lasso, Ridge ve ElasticNet
from sklearn.linear_model import Lasso, Ridge, ElasticNet

# Modelleri ve metrikleri saymak icin sözlük olustur
models_results = {
    "Linear Regression": {"model": model, "predictions": y_pred},
}

print("\n========== Lasso Regression ==========")
lasso = Lasso(alpha=0.1)
lasso.fit(X_train_scaled, y_train)
y_pred_lasso = lasso.predict(X_test_scaled)
mse_lasso = mean_squared_error(y_test, y_pred_lasso)
r2_lasso = r2_score(y_test, y_pred_lasso)
mae_lasso = mean_absolute_error(y_test, y_pred_lasso)
models_results["Lasso"] = {"model": lasso, "predictions": y_pred_lasso}
print(f"Mean Squared Error: {mse_lasso:.2f}")
print(f"R^2 Score: {r2_lasso:.2f}")
print(f"Mean Absolute Error: {mae_lasso:.2f}")

print("\n========== Ridge Regression ==========")
ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train)
y_pred_ridge = ridge.predict(X_test_scaled)
mse_ridge = mean_squared_error(y_test, y_pred_ridge)
r2_ridge = r2_score(y_test, y_pred_ridge)
mae_ridge = mean_absolute_error(y_test, y_pred_ridge)
models_results["Ridge"] = {"model": ridge, "predictions": y_pred_ridge}
print(f"Mean Squared Error: {mse_ridge:.2f}")
print(f"R^2 Score: {r2_ridge:.2f}")
print(f"Mean Absolute Error: {mae_ridge:.2f}")

print("\n========== ElasticNet Regression ==========")
elasticnet = ElasticNet(alpha=0.1, l1_ratio=0.5)
elasticnet.fit(X_train_scaled, y_train)
y_pred_enet = elasticnet.predict(X_test_scaled)
mse_enet = mean_squared_error(y_test, y_pred_enet)
r2_enet = r2_score(y_test, y_pred_enet)
mae_enet = mean_absolute_error(y_test, y_pred_enet)
models_results["ElasticNet"] = {"model": elasticnet, "predictions": y_pred_enet}
print(f"Mean Squared Error: {mse_enet:.2f}")
print(f"R^2 Score: {r2_enet:.2f}")
print(f"Mean Absolute Error: {mae_enet:.2f}")

# Cross-Validation ile Hiperparametre Secimi
from sklearn.linear_model import LassoCV, RidgeCV, ElasticNetCV

print("\n========== LassoCV (Cross-Validated Lasso) ==========")
lasso_cv = LassoCV(cv=5)
lasso_cv.fit(X_train_scaled, y_train)
y_pred_lasso_cv = lasso_cv.predict(X_test_scaled)
mse_lasso_cv = mean_squared_error(y_test, y_pred_lasso_cv)
r2_lasso_cv = r2_score(y_test, y_pred_lasso_cv)
mae_lasso_cv = mean_absolute_error(y_test, y_pred_lasso_cv)
models_results["LassoCV"] = {"model": lasso_cv, "predictions": y_pred_lasso_cv}
print(f"Mean Squared Error: {mse_lasso_cv:.2f}")
print(f"R^2 Score: {r2_lasso_cv:.2f}")
print(f"Mean Absolute Error: {mae_lasso_cv:.2f}")
print(f"En Iyi Alpha: {lasso_cv.alpha_:.4f}")

print("\n========== RidgeCV (Cross-Validated Ridge) ==========")
ridge_cv = RidgeCV(cv=5)
ridge_cv.fit(X_train_scaled, y_train)
y_pred_ridge_cv = ridge_cv.predict(X_test_scaled)
mse_ridge_cv = mean_squared_error(y_test, y_pred_ridge_cv)
r2_ridge_cv = r2_score(y_test, y_pred_ridge_cv)
mae_ridge_cv = mean_absolute_error(y_test, y_pred_ridge_cv)
models_results["RidgeCV"] = {"model": ridge_cv, "predictions": y_pred_ridge_cv}
print(f"Mean Squared Error: {mse_ridge_cv:.2f}")
print(f"R^2 Score: {r2_ridge_cv:.2f}")
print(f"Mean Absolute Error: {mae_ridge_cv:.2f}")
print(f"En Iyi Alpha: {ridge_cv.alpha_:.4f}")

print("\n========== ElasticNetCV (Cross-Validated ElasticNet) ==========")
elasticnet_cv = ElasticNetCV(cv=5, l1_ratio=[0.1, 0.5, 0.9])
elasticnet_cv.fit(X_train_scaled, y_train)
y_pred_enet_cv = elasticnet_cv.predict(X_test_scaled)
mse_enet_cv = mean_squared_error(y_test, y_pred_enet_cv)
r2_enet_cv = r2_score(y_test, y_pred_enet_cv)
mae_enet_cv = mean_absolute_error(y_test, y_pred_enet_cv)
models_results["ElasticNetCV"] = {"model": elasticnet_cv, "predictions": y_pred_enet_cv}
print(f"Mean Squared Error: {mse_enet_cv:.2f}")
print(f"R^2 Score: {r2_enet_cv:.2f}")
print(f"Mean Absolute Error: {mae_enet_cv:.2f}")
print(f"En Iyi Alpha: {elasticnet_cv.alpha_:.4f}")

# =================================================================================================
# 5. MODEL KARSILASTIRMASI (MODEL COMPARISON)
# =================================================================================================
print("\n" + "=" * 80)
print("MODEL KARSILASTIRMASI - TÜM MODELLER ZUSAMMEN")
print("=" * 80 + "\n")

# Comparision tablosu hazirla
comparison_df = pd.DataFrame(
    {
        "Model": [
            "Linear Regression",
            "Lasso",
            "Ridge",
            "ElasticNet",
            "LassoCV",
            "RidgeCV",
            "ElasticNetCV",
        ],
        "MSE": [
            mse,
            mse_lasso,
            mse_ridge,
            mse_enet,
            mse_lasso_cv,
            mse_ridge_cv,
            mse_enet_cv,
        ],
        "R2 Score": [
            r2,
            r2_lasso,
            r2_ridge,
            r2_enet,
            r2_lasso_cv,
            r2_ridge_cv,
            r2_enet_cv,
        ],
        "MAE": [
            mae,
            mae_lasso,
            mae_ridge,
            mae_enet,
            mae_lasso_cv,
            mae_ridge_cv,
            mae_enet_cv,
        ],
    }
)

# En iyi model hangileri?
comparison_df = comparison_df.sort_values("R2 Score", ascending=False).reset_index(
    drop=True
)
print(comparison_df.to_string())
print()

# En iyi modeli bul
best_model_name = comparison_df.iloc[0]["Model"]
best_r2 = comparison_df.iloc[0]["R2 Score"]
print(f"\nEn Iyi Model: {best_model_name} (R2 Score: {best_r2:.4f})")

# Karsilastirma grafigi
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# R2 Score grafigi
axes[0].barh(
    comparison_df["Model"],
    comparison_df["R2 Score"],
    color="green",
    alpha=0.7,
    edgecolor="black",
)
axes[0].set_xlabel("R2 Score")
axes[0].set_title("Model Karsilastirmasi - R2 Score", fontweight="bold")
axes[0].grid(axis="x", alpha=0.3)

# MSE grafigi
axes[1].barh(
    comparison_df["Model"],
    comparison_df["MSE"],
    color="red",
    alpha=0.7,
    edgecolor="black",
)
axes[1].set_xlabel("Mean Squared Error")
axes[1].set_title("Model Karsilastirmasi - MSE", fontweight="bold")
axes[1].grid(axis="x", alpha=0.3)

# MAE grafigi
axes[2].barh(
    comparison_df["Model"],
    comparison_df["MAE"],
    color="orange",
    alpha=0.7,
    edgecolor="black",
)
axes[2].set_xlabel("Mean Absolute Error")
axes[2].set_title("Model Karsilastirmasi - MAE", fontweight="bold")
axes[2].grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig(
    os.path.join(current_dir, "08_model_karsilastirmasi.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.close()

print("Grafik kaydedildi: 08_model_karsilastirmasi.png\n")

# =================================================================================================
# 6. GRIDSEARCH HIPERPARAMETRE TUNING
# =================================================================================================
print("\n" + "=" * 80)
print("GRIDSEARCH - HIPERPARAMETRE OPTIMIZASYONU")
print("=" * 80 + "\n")

from sklearn.model_selection import GridSearchCV

# Lasso modeli icin GridSearch
print("1. LASSO GRIDSEARCH (En Iyi Model)")
print("-" * 80)

# Hiperparametre grid'i
lasso_params = {
    "alpha": [0.001, 0.01, 0.1, 0.5, 1.0],
}

# GridSearchCV
lasso_grid = GridSearchCV(
    Lasso(random_state=42), lasso_params, cv=5, scoring="r2", n_jobs=-1, verbose=1
)

lasso_grid.fit(X_train_scaled, y_train)
y_pred_lasso_grid = lasso_grid.predict(X_test_scaled)

mse_lasso_grid = mean_squared_error(y_test, y_pred_lasso_grid)
r2_lasso_grid = r2_score(y_test, y_pred_lasso_grid)
mae_lasso_grid = mean_absolute_error(y_test, y_pred_lasso_grid)

print(f"\nEn Iyi Parametreler: {lasso_grid.best_params_}")
print(f"En Iyi CV Skoru (Mean): {lasso_grid.best_score_:.4f}")
print(f"Test Set Sonuclari:")
print(f"  MSE: {mse_lasso_grid:.4f}")
print(f"  R2 Score: {r2_lasso_grid:.4f}")
print(f"  MAE: {mae_lasso_grid:.4f}\n")

# Ridge modeli icin GridSearch
print("\n2. RIDGE GRIDSEARCH")
print("-" * 80)

ridge_params = {
    "alpha": [0.001, 0.01, 0.1, 1.0, 10.0],
}

ridge_grid = GridSearchCV(
    Ridge(random_state=42), ridge_params, cv=5, scoring="r2", n_jobs=-1, verbose=1
)

ridge_grid.fit(X_train_scaled, y_train)
y_pred_ridge_grid = ridge_grid.predict(X_test_scaled)

mse_ridge_grid = mean_squared_error(y_test, y_pred_ridge_grid)
r2_ridge_grid = r2_score(y_test, y_pred_ridge_grid)
mae_ridge_grid = mean_absolute_error(y_test, y_pred_ridge_grid)

print(f"\nEn Iyi Parametreler: {ridge_grid.best_params_}")
print(f"En Iyi CV Skoru (Mean): {ridge_grid.best_score_:.4f}")
print(f"Test Set Sonuclari:")
print(f"  MSE: {mse_ridge_grid:.4f}")
print(f"  R2 Score: {r2_ridge_grid:.4f}")
print(f"  MAE: {mae_ridge_grid:.4f}\n")

# ElasticNet modeli icin GridSearch
print("\n3. ELASTICNET GRIDSEARCH")
print("-" * 80)

enet_params = {
    "alpha": [0.001, 0.01, 0.1, 0.5],
    "l1_ratio": [0.1, 0.5, 0.9],
}

enet_grid = GridSearchCV(
    ElasticNet(random_state=42), enet_params, cv=5, scoring="r2", n_jobs=-1, verbose=1
)

enet_grid.fit(X_train_scaled, y_train)
y_pred_enet_grid = enet_grid.predict(X_test_scaled)

mse_enet_grid = mean_squared_error(y_test, y_pred_enet_grid)
r2_enet_grid = r2_score(y_test, y_pred_enet_grid)
mae_enet_grid = mean_absolute_error(y_test, y_pred_enet_grid)

print(f"\nEn Iyi Parametreler: {enet_grid.best_params_}")
print(f"En Iyi CV Skoru (Mean): {enet_grid.best_score_:.4f}")
print(f"Test Set Sonuclari:")
print(f"  MSE: {mse_enet_grid:.4f}")
print(f"  R2 Score: {r2_enet_grid:.4f}")
print(f"  MAE: {mae_enet_grid:.4f}\n")

# =================================================================================================
# 7. FINAL MODEL KARSILASTIRMASI - ORIJINAL vs OPTIMIZE
# =================================================================================================
print("\n" + "=" * 80)
print("FINAL KARSILASTIRMA - BAYESTIAN vs GRIDSEARCH OPTIMIZED")
print("=" * 80 + "\n")

# Final comparison
final_comparison_df = pd.DataFrame(
    {
        "Model": [
            "Linear Regression (Baseline)",
            "Lasso (CV)",
            "Ridge (CV)",
            "ElasticNet (CV)",
            "Lasso (GridSearch)",
            "Ridge (GridSearch)",
            "ElasticNet (GridSearch)",
        ],
        "MSE": [
            mse,
            mse_lasso_cv,
            mse_ridge_cv,
            mse_enet_cv,
            mse_lasso_grid,
            mse_ridge_grid,
            mse_enet_grid,
        ],
        "R2 Score": [
            r2,
            r2_lasso_cv,
            r2_ridge_cv,
            r2_enet_cv,
            r2_lasso_grid,
            r2_ridge_grid,
            r2_enet_grid,
        ],
        "MAE": [
            mae,
            mae_lasso_cv,
            mae_ridge_cv,
            mae_enet_cv,
            mae_lasso_grid,
            mae_ridge_grid,
            mae_enet_grid,
        ],
    }
)

final_comparison_df = final_comparison_df.sort_values(
    "R2 Score", ascending=False
).reset_index(drop=True)

print("FINAL SONUC TABLOSU:")
print(final_comparison_df.to_string())
print()

# Best model
best_final_model = final_comparison_df.iloc[0]
print(f"\n{'*'*80}")
print(f"EN ITIBAR VERILMESI GEREKEN MODEL: {best_final_model['Model']}")
print(f"R2 Score: {best_final_model['R2 Score']:.4f}")
print(f"MSE: {best_final_model['MSE']:.4f}")
print(f"MAE: {best_final_model['MAE']:.4f}")
print(f"{'*'*80}\n")

# Final comparison grafigi
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# R2 Score karsilastirmasi
axes[0].barh(
    final_comparison_df["Model"],
    final_comparison_df["R2 Score"],
    color=["gold" if i == 0 else "steelblue" for i in range(len(final_comparison_df))],
    alpha=0.8,
    edgecolor="black",
)
axes[0].set_xlabel("R2 Score", fontsize=11, fontweight="bold")
axes[0].set_title(
    "Final Model Karsilastirmasi - R2 Score", fontweight="bold", fontsize=12
)
axes[0].grid(axis="x", alpha=0.3)
for i, v in enumerate(final_comparison_df["R2 Score"]):
    axes[0].text(
        v - 0.01,
        i,
        f"{v:.4f}",
        va="center",
        ha="right",
        fontweight="bold",
        color="white",
    )

# MSE karsilastirmasi
axes[1].barh(
    final_comparison_df["Model"],
    final_comparison_df["MSE"],
    color=["gold" if i == 0 else "coral" for i in range(len(final_comparison_df))],
    alpha=0.8,
    edgecolor="black",
)
axes[1].set_xlabel("Mean Squared Error (MSE)", fontsize=11, fontweight="bold")
axes[1].set_title("Final Model Karsilastirmasi - MSE", fontweight="bold", fontsize=12)
axes[1].grid(axis="x", alpha=0.3)
for i, v in enumerate(final_comparison_df["MSE"]):
    axes[1].text(
        v - 0.1,
        i,
        f"{v:.2f}",
        va="center",
        ha="right",
        fontweight="bold",
        color="white",
    )

plt.suptitle(
    "Final Model Karsilastirmasi - Orijinal vs GridSearch Optimized",
    fontsize=14,
    fontweight="bold",
    y=1.00,
)
plt.tight_layout()
plt.savefig(
    os.path.join(current_dir, "09_final_model_karsilastirmasi.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.close()

print("Grafik kaydedildi: 09_final_model_karsilastirmasi.png\n")

print("=" * 80)
print("PROJE TAMAMI!")
print("=" * 80)
