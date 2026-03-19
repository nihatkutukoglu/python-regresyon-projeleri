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
file_path = os.path.join(current_dir, "07 REGRESSION", "pokemon.csv")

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

df.drop(["#", "Name", "Type 1", "Type 2"], axis=1, inplace=True)


df["Legendary"] = df["Legendary"].map({True: 1, False: 0})

print(df["Legendary"].value_counts(normalize=True) * 100)
# veri normal dağılmamış
plt.figure(figsize=(8, 5))
ax = sns.countplot(x="Legendary", data=df, palette=["#3498db", "#e74c3c"])
plt.title("Hedef Değişken Dağılımı (Legendary)", fontsize=14)
plt.xlabel("Sınıf (0 = Normal, 1 = Legendary)")
plt.ylabel("Adet")

# Barların üstüne sayıları yaz
for p in ax.patches:
    ax.annotate(
        f"{int(p.get_height())}",
        (p.get_x() + p.get_width() / 2.0, p.get_height()),
        ha="center",
        va="bottom",
        fontsize=12,
    )

plt.tight_layout()
plt.close()

from sklearn.model_selection import train_test_split

X = df.drop("Legendary", axis=1)
y = df["Legendary"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

model = LogisticRegression(class_weight="balanced", max_iter=2000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Accuracy Score:", accuracy_score(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.close()


# grid search ve cross validation ile modelin performansını artırmak mümkün olabilir. Ancak bu kodda sadece temel bir lojistik regresyon modeli kurulmuştur. Modelin doğruluğunu artırmak için hiperparametre optimizasyonu, farklı modeller deneme veya veri ön işleme teknikleri uygulama gibi adımlar atılabilir.

from sklearn.model_selection import GridSearchCV, StratifiedKFold
import warnings

warnings.filterwarnings("ignore")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# Denenecek ayar kombinasyonları (uyumlu solver-penalty eşleşmeleri)
params = [
    {
        "penalty": ["l2"],
        "C": [100, 10, 1, 0.1, 0.01],
        "solver": ["newton-cg", "lbfgs", "sag", "newton-cholesky"],
    },
    {
        "penalty": ["l1"],
        "C": [100, 10, 1, 0.1, 0.01],
        "solver": ["liblinear", "saga"],
    },
    {
        "penalty": ["elasticnet"],
        "C": [100, 10, 1, 0.1, 0.01],
        "solver": ["saga"],
        "l1_ratio": [0.2, 0.5, 0.8],
    },
]  # Grid Search'ü Kur ve Çalıştır
grid = GridSearchCV(
    estimator=model,  # Hangi model? LogisticRegression
    param_grid=params,  # Hangi ayarları dene?
    cv=cv,  # Cross-validation stratejisi
    scoring={
        "f1": "f1",
        "roc_auc": "roc_auc",
        "recall": "recall",
        "accuracy": "accuracy",
    },
    refit="f1",  # En iyi modeli F1 skoruna göre seç
    n_jobs=-1,  # Tüm CPU çekirdeklerini kullan (hızlı)
)

grid.fit(X_train, y_train)

print(f"En İyi Parametreler: {grid.best_params_}")
# Örnek çıktı: {'C': 10, 'penalty': 'l2', 'solver': 'lbfgs'}

print(f"En İyi CV F1 Skoru: {grid.best_score_:.4f}")

best_idx = grid.best_index_
print(f"En İyi CV ROC-AUC Skoru: {grid.cv_results_['mean_test_roc_auc'][best_idx]:.4f}")
print(f"En İyi CV Recall Skoru: {grid.cv_results_['mean_test_recall'][best_idx]:.4f}")
print(
    f"En İyi CV Accuracy Skoru: {grid.cv_results_['mean_test_accuracy'][best_idx]:.4f}"
)

# En iyi ayarlarla test et
y_pred_grid = grid.predict(X_test)
y_proba_grid = grid.predict_proba(X_test)[:, 1]
print("Grid Search Sonrasi Test Accuracy:", accuracy_score(y_test, y_pred_grid))
print("Grid Search Sonrasi Test Recall:", recall_score(y_test, y_pred_grid))
print("Grid Search Sonrasi Test F1:", f1_score(y_test, y_pred_grid))
print("Grid Search Sonrasi Test ROC-AUC:", roc_auc_score(y_test, y_proba_grid))
