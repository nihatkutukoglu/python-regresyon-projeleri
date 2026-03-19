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

# Veri dosyası bazı kurulumlarda proje kökünde, bazılarında "07 REGRESSION" klasöründe olabilir.
possible_paths = [
    os.path.join(current_dir, "Advertising.csv"),
    os.path.join(current_dir, "07 REGRESSION", "Advertising.csv"),
]
file_path = next((p for p in possible_paths if os.path.exists(p)), None)

if file_path is None:
    raise FileNotFoundError(
        "Advertising.csv bulunamadı. Beklenen yollar: " + ", ".join(possible_paths)
    )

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

# 4. Korelasyon Görselleştirme
# Hem tüm sayısal değişkenlerin korelasyon matrisini hem de satışla ilişkiyi ayrı grafiklerle gösteriyoruz.
correlation_matrix = df.corr(numeric_only=True)

plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", square=True)
plt.title("Korelasyon Matrisi")
plt.tight_layout()
plt.show()

sales_corr = correlation_matrix["sales"].drop("sales").sort_values(ascending=False)
plt.figure(figsize=(8, 4))
sns.barplot(
    x=sales_corr.index,
    y=sales_corr.values,
    hue=sales_corr.index,
    palette="viridis",
    legend=False,
)
plt.title("Satis ile Degiskenlerin Korelasyonu")
plt.xlabel("Degiskenler")
plt.ylabel("Korelasyon")
plt.axhline(0, color="black", linewidth=1)
plt.tight_layout()
plt.show()

X = df.drop("sales", axis=1)
y = df["sales"]

# train test split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


def plot_actual_vs_pred_and_residuals(y_true, y_pred, model_name):
    # Gercek ve tahmin degerlerini ayni eksende karsilastirip model hatasini gorunur hale getirir.
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    sns.scatterplot(x=y_true, y=y_pred, color="royalblue", s=60)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5)
    plt.title(f"{model_name} - Gercek vs Tahmin")
    plt.xlabel("Gercek Deger")
    plt.ylabel("Tahmin Degeri")

    residuals = y_true - y_pred
    plt.subplot(1, 2, 2)
    sns.scatterplot(x=y_pred, y=residuals, color="darkorange", s=60)
    plt.axhline(0, color="black", linestyle="--", linewidth=1)
    plt.title(f"{model_name} - Residual Plot")
    plt.xlabel("Tahmin Degeri")
    plt.ylabel("Residual (Hata)")

    plt.tight_layout()
    plt.show()


# r2 score gayet iyi çıkıyor, ama MAE ve MSE yüksek. Bu durum modelin bazı noktalarda büyük hatalar yaptığını gösteriyor olabilir.
model = LinearRegression()
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
r2_linear = r2_score(y_test, y_pred)
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R^2 Score:", r2_linear)

# polinom regresyonu denemek için:
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)
model_poly = LinearRegression()
model_poly.fit(X_train_poly, y_train)
y_pred_poly = model_poly.predict(X_test_poly)
r2_poly = r2_score(y_test, y_pred_poly)
print(
    "Polynomial Regression Mean Absolute Error:",
    mean_absolute_error(y_test, y_pred_poly),
)
print(
    "Polynomial Regression Mean Squared Error:", mean_squared_error(y_test, y_pred_poly)
)
print("Polynomial Regression R^2 Score:", r2_poly)

# regülarizasyon denemeleri:
lasso = Lasso(alpha=0.1)
lasso.fit(X_train_scaled, y_train)
y_pred_lasso = lasso.predict(X_test_scaled)
r2_lasso = r2_score(y_test, y_pred_lasso)
print(
    "Lasso Regression Mean Absolute Error:", mean_absolute_error(y_test, y_pred_lasso)
)
print("Lasso Regression Mean Squared Error:", mean_squared_error(y_test, y_pred_lasso))
print("Lasso Regression R^2 Score:", r2_lasso)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train)
y_pred_ridge = ridge.predict(X_test_scaled)
r2_ridge = r2_score(y_test, y_pred_ridge)
print(
    "Ridge Regression Mean Absolute Error:", mean_absolute_error(y_test, y_pred_ridge)
)
print("Ridge Regression Mean Squared Error:", mean_squared_error(y_test, y_pred_ridge))
print("Ridge Regression R^2 Score:", r2_ridge)

elastic_net = ElasticNet(alpha=0.1, l1_ratio=0.5)
elastic_net.fit(X_train_scaled, y_train)
y_pred_elastic = elastic_net.predict(X_test_scaled)
r2_elastic = r2_score(y_test, y_pred_elastic)
print(
    "Elastic Net Regression Mean Absolute Error:",
    mean_absolute_error(y_test, y_pred_elastic),
)
print(
    "Elastic Net Regression Mean Squared Error:",
    mean_squared_error(y_test, y_pred_elastic),
)
print("Elastic Net Regression R^2 Score:", r2_elastic)

model_results = {
    "Linear Regression": {"r2": r2_linear, "y_pred": y_pred},
    "Polynomial Regression": {"r2": r2_poly, "y_pred": y_pred_poly},
    "Lasso Regression": {"r2": r2_lasso, "y_pred": y_pred_lasso},
    "Ridge Regression": {"r2": r2_ridge, "y_pred": y_pred_ridge},
    "Elastic Net Regression": {"r2": r2_elastic, "y_pred": y_pred_elastic},
}

best_model_name = max(model_results, key=lambda name: model_results[name]["r2"])
best_model_pred = model_results[best_model_name]["y_pred"]
best_model_r2 = model_results[best_model_name]["r2"]

print(f"\nEn iyi model (R^2): {best_model_name} -> {best_model_r2:.4f}")
plot_actual_vs_pred_and_residuals(y_test, best_model_pred, best_model_name)
