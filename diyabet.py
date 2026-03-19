import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import preprocessing
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    KFold,
    cross_val_score,
)
from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline

# os.path.abspath(__file__) ile bu dosyanın tam yolunu buluyoruz.
# os.path.dirname ile dosyanın bulunduğu klasörün yolunu current_dir değişkenine atıyoruz.
current_dir = os.path.dirname(os.path.abspath(__file__))

# current_dir ile veri setinin adını birleştirerek verisetinin tam yolunu elde ediyoruz.
# Dosya 07 REGRESSION klasöründe olduğu için yolu düzeltiyoruz
file_path = os.path.join(current_dir, "07 REGRESSION", "diyabet.xlsx")

# pandas'ın read_excel fonksiyonunu kullanarak veri setini okuyor ve df (dataframe) değişkenine atıyoruz.
df = pd.read_excel(file_path)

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

X = df.drop("Y", axis=1)  # Bağımsız değişkenler (özellikler)
y = df["Y"]  # Bağımlı değişken (hedef)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse}")
print(f"R^2 Score: {r2}")

# r2 score çok düşük çıktı. Regülarizasyon yöntemlerini deneyelim.
lasso = Lasso(alpha=0.1)
lasso.fit(X_train_scaled, y_train)
y_pred_lasso = lasso.predict(X_test_scaled)
mse_lasso = mean_squared_error(y_test, y_pred_lasso)
r2_lasso = r2_score(y_test, y_pred_lasso)
print(f"Lasso Mean Squared Error: {mse_lasso}")
print(f"Lasso R^2 Score: {r2_lasso}")

ridge = Ridge(alpha=0.1)
ridge.fit(X_train_scaled, y_train)
y_pred_ridge = ridge.predict(X_test_scaled)
mse_ridge = mean_squared_error(y_test, y_pred_ridge)
r2_ridge = r2_score(y_test, y_pred_ridge)
print(f"Ridge Mean Squared Error: {mse_ridge}")
print(f"Ridge R^2 Score: {r2_ridge}")

# K-Fold Cross-Validation + GridSearchCV ile hiperparametre ayari
print("\n##################### GridSearchCV + Cross-Validation #####################")

cv = KFold(n_splits=5, shuffle=True, random_state=42)

models_to_tune = {
    "Lasso": (
        Lasso(max_iter=10000),
        {
            "model__alpha": np.logspace(-3, 1, 30),
        },
    ),
    "Ridge": (
        Ridge(),
        {
            "model__alpha": np.logspace(-3, 2, 30),
        },
    ),
    "ElasticNet": (
        ElasticNet(max_iter=20000),
        {
            "model__alpha": np.logspace(-3, 1, 20),
            "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
        },
    ),
}

tuning_results = []

for model_name, (estimator, param_grid) in models_to_tune.items():
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )

    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="r2",
        n_jobs=-1,
        verbose=0,
    )

    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    cv_scores = cross_val_score(
        best_model,
        X_train,
        y_train,
        cv=cv,
        scoring="r2",
        n_jobs=-1,
    )

    y_pred_best = best_model.predict(X_test)
    test_r2_best = r2_score(y_test, y_pred_best)
    test_mse_best = mean_squared_error(y_test, y_pred_best)

    tuning_results.append(
        {
            "Model": model_name,
            "Best Params": grid.best_params_,
            "Best CV R2": grid.best_score_,
            "CV Mean R2": cv_scores.mean(),
            "CV Std": cv_scores.std(),
            "Test R2": test_r2_best,
            "Test MSE": test_mse_best,
        }
    )

    print(f"\n{model_name}")
    print(f"Best Params: {grid.best_params_}")
    print(f"Best CV R2: {grid.best_score_:.4f}")
    print(f"Test R2: {test_r2_best:.4f}")
    print(f"Test MSE: {test_mse_best:.4f}")

results_df = pd.DataFrame(tuning_results).sort_values(by="Test R2", ascending=False)
print("\n##################### Tuned Model Sonuclari #####################")
print(results_df)

best_row = results_df.iloc[0]
print(
    f"\nEn iyi tuned model: {best_row['Model']} | "
    f"Test R2: {best_row['Test R2']:.4f} | "
    f"Best CV R2: {best_row['Best CV R2']:.4f}"
)
