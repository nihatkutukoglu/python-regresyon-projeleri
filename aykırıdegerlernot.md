# Aykırı Değerler (Outliers) - Keşif ve İşleme Kılavuzu

## 1. Aykırı Değerler Nedir?

**Aykırı Değer (Outlier)**, veri setinin diğer gözlemlerinden belirgin şekilde farklı olan, tipik örüntüyü takip etmeyen veri noktalarıdır. Genellikle veri kalitesi sorunlarından, hata ölçümlerinden veya nadir gerçek olaylardan kaynaklanabilir.

### Aykırı Değerlerin Özellikleri:

- Veri setinin genel dağılımından anlam çıkmazlığı
- Ortalama ve standart sapma gibi istatistikleri etkileme
- Model performansını ve güvenilirliğini düşürme
- Regresyon modelleri için ciddi sorunlar yaratma

---

## 2. Aykırı Değerleri Keşfetme Yöntemleri

### 2.1 **İstatistiksel Yöntemler**

#### A. Z-Score (Standart Sapma Yöntemi)

```python
from scipy import stats

# Z-score hesaplama
z_scores = np.abs(stats.zscore(df['age']))

# Z-score > 3 olan değerleri aykırı değer olarak işaretleme
outliers = df[z_scores > 3]

print(f"Z-score ile bulunan aykırı değer sayısı: {len(outliers)}")
```

**Yöntem:**

- Her değeri standardize eder: Z = (X - μ) / σ
- |Z| > 3 genellikle aykırı değer sınırı olarak alınır
- |Z| > 2.5 daha hassas bir sınır (veri setine göre değişir)

**Avantajları:**

- Hızlı ve basit
- Matematiksel temeli sağlam
- Normal dağılım gösteren veriler için iyidir

**Dezavantajları:**

- Normal dağılım varsayımı gerekir
- Çarpık dağılım gösteren veriler için uygun değildir

---

#### B. IQR (Çeyrekler Arası Aralık) Yöntemi

```python
# Çeyrekler hesaplama
Q1 = df['age'].quantile(0.25)
Q3 = df['age'].quantile(0.75)
IQR = Q3 - Q1

# Alt ve üst sınırlar
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Aykırı değerler
outliers = df[(df['age'] < lower_bound) | (df['age'] > upper_bound)]

print(f"IQR ile bulunan aykırı değer sayısı: {len(outliers)}")
```

**Yöntem:**

- Q1 (25. persentil) ve Q3 (75. persentil) arasındaki boşluğu kullanır
- IQR = Q3 - Q1
- Alt sınır = Q1 - 1.5 × IQR
- Üst sınır = Q3 + 1.5 × IQR
- 1.5 genellikle standart çarpan (-3σ'ye karşılık gelen)

**Avantajları:**

- Dağılım şekline bağlı değildir
- Çarpık dağılımlar için de uygundur
- Normal dağılım varsayımı gerektirmez
- **En yaygın kullanılan yöntemdir**

**Dezavantajları:**

- Çok uç değerlerde duyarsız kalabilir

---

#### C. Modified Z-Score (Medyan Tabanlı)

```python
from scipy.stats import median_abs_deviation

# Medyan Mutlak Sapma kullanarak Z-score hesaplama
mad = median_abs_deviation(df['age'])
modified_z_scores = 0.6745 * (df['age'] - df['age'].median()) / mad

# |Modified Z| > 3.5 aykırı değer
outliers = df[np.abs(modified_z_scores) > 3.5]
```

**Avantajları:**

- Z-Score yönteminden daha robust
- Aşırı değerlerden daha az etkilenir

---

### 2.2 **Grafik Yöntemleri**

#### A. Box Plot (Kutu Grafik)

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))
plt.boxplot(df['age'], vert=False)
plt.xlabel('Yaş')
plt.title('Box Plot - Aykırı Değer Tespiti')
plt.show()
```

**Nasıl Okuyacaksınız:**

- **Kutu:** Q1 ile Q3 arasındaki aralık (çoğu veri burada)
- **Çizgi (Median):** Kutunun içindeki çizgi (ortanca değer)
- **Bıyıklar:** Alt ve üst sınırlar (Q1 - 1.5×IQR ve Q3 + 1.5×IQR)
- **Noktalar:** Bıyıkların dışında kalan aykırı değerler

**Görüntü:**

```
Aykırı •    |----[===●===]----| •• Aykırı
      Alt    Q1  Q2  Q3        Üst
      Sınır                     Sınır
```

---

#### B. Scatter Plot (Dağılım Grafik)

```python
plt.figure(figsize=(10, 5))
plt.scatter(range(len(df)), df['age'], alpha=0.5)
plt.axhline(y=upper_bound, color='r', linestyle='--', label='Üst Sınır')
plt.axhline(y=lower_bound, color='r', linestyle='--', label='Alt Sınır')
plt.xlabel('Index')
plt.ylabel('Yaş')
plt.title('Scatter Plot - Aykırı Değer Tespiti')
plt.legend()
plt.show()
```

---

#### C. Histogram + KDE Grafiği

```python
plt.figure(figsize=(10, 5))
df['age'].hist(bins=30, edgecolor='black', alpha=0.7)
df['age'].plot(kind='kde', secondary_y=True, color='red', linewidth=2)
plt.xlabel('Yaş')
plt.title('Dağılım - Aykırı Değerleri Görmek')
plt.show()
```

**Aykırı değerler** histogramda çok uzakta kalan çubuklar olarak görünür.

---

#### D. Violin Plot

```python
import seaborn as sns

plt.figure(figsize=(8, 6))
sns.violinplot(y=df['age'])
plt.title('Violin Plot - Dağılım ve Aykırı Değerler')
plt.show()
```

---

### 2.3 **İsolation Forest (Machine Learning Yöntemi)**

```python
from sklearn.ensemble import IsolationForest

# IsolationForest modeli
iso_forest = IsolationForest(contamination=0.05)  # %5 aykırı değer varsay
outlier_labels = iso_forest.fit_predict(df[['age']])

# -1: aykırı değer, 1: normal
outliers = df[outlier_labels == -1]

print(f"IsolationForest ile bulunan aykırı değer sayısı: {len(outliers)}")
```

**Avantajları:**

- Çok boyutlu verilerde iyidir
- Karmaşık desenleri tespit edebilir
- Hipoparametrik (dağılım varsayımı yok)

---

## 3. Aykırı Değerleri Kontrol Etme Süreci

### Adım 1: Aykırı Değerleri Tanımla

```python
# IQR yöntemi ile aykırı değerler
Q1 = df['age'].quantile(0.25)
Q3 = df['age'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outlier_indices = df[(df['age'] < lower_bound) | (df['age'] > upper_bound)].index
```

### Adım 2: Aykırı Değerleri İncele

```python
# Aykırı değerlerin detaylarını görmek
print(df.loc[outlier_indices])
print(f"\nToplam aykırı değer: {len(outlier_indices)}")
print(f"Veri setinin %: {len(outlier_indices)/len(df)*100:.2f}%")
```

### Adım 3: Aykırı Değerlerin Kaynağını Araştır

- Veri giriş hatası mı?
- Ölçüm hatası mı?
- Nadir gerçek olay mı?
- İstatistiksel gürültü mü?

---

## 4. Aykırı Değerlerle Başa Çıkma Yöntemleri

### 4.1 **Silme (Deletion)**

```python
# Aykırı değerleri silme
df_cleaned = df.drop(outlier_indices)

print(f"Orijinal veri sayısı: {len(df)}")
print(f"Temizlenen veri sayısı: {len(df_cleaned)}")
print(f"Silinen satır sayısı: {len(df) - len(df_cleaned)}")
```

**Ne Zaman Kullanılır:**

- Aykırı değerlerin hata olduğu kesin olduğunda
- Veri setinin çok küçük bir kısmını oluşturduğunda (<%5)

**Avantajları:**

- Basit ve net
- Model performansını iyileştirebilir

**Dezavantajları:**

- Bilgi kaybı
- Veri azalması
- Bilimsel açıdan eleştirilebilir

---

### 4.2 **Dönüştürme (Transformation)**

#### A. Log Dönüştürme

```python
# Log dönüştürme (0'dan büyük değerler için)
df['age_log'] = np.log(df['age'] + 1)

# Inverse dönüştürme
df['age_original'] = np.exp(df['age_log']) - 1
```

**Kullanılması:**

- Sağa çarpık dağılımlar için
- Exponential veriler için

---

#### B. Box-Cox Dönüştürme

```python
from scipy.stats import boxcox

# Box-Cox dönüştürme
df['age_boxcox'], lambda_param = boxcox(df['age'] + 1)

print(f"Optimal lambda parametresi: {lambda_param}")
```

**Avantajları:**

- Her veri setine uyumlu dönüştürme bulur
- Verileri normal dağılıma yaklaştırır

---

#### C. Yeo-Johnson Dönüştürme

```python
from sklearn.preprocessing import PowerTransformer

pt = PowerTransformer(method='yeo-johnson')
df['age_transformed'] = pt.fit_transform(df[['age']])
```

**Avantajları:**

- Negatif değerleri de işleyebilir
- Box-Cox'un daha esnek versiyonu

---

### 4.3 **Winsorization (Kısaltma)**

```python
from scipy.stats.mstats import winsorize

# %5'lik winsorization (her taraftan %2.5)
df['age_winsorized'] = winsorize(df['age'], limits=[0.025, 0.025])

# Veya manuel olarak:
df['age_clipped'] = df['age'].clip(lower=lower_bound, upper=upper_bound)
```

**Nasıl Çalışır:**

- Aşırı değerleri sınır değerleriyle değiştirir
- Veri sayısını korur
- Aykırı değerlerin etkisini azaltır

**Örnek:**

```
Orijinal: [1, 2, 3, 4, 100]
Winsorized: [1, 2, 3, 4, 4]  (100 → 4'ye dönüştürüldü)
```

---

### 4.4 **Imp Tanımına Yapılan İşlemler**

#### A. Median ile Doldurma

```python
df['age_filled'] = df['age'].fillna(df['age'].median())
```

#### B. KNN İmputation

```python
from sklearn.impute import KNNImputer

imputer = KNNImputer(n_neighbors=5)
df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
```

---

### 4.5 **Ağırlıklandırma (Weighting)**

```python
# Aykırı değerlere düşük ağırlık ver
weights = np.ones(len(df))
weights[outlier_indices] = 0.5  # Aykırı değerlere %50 ağırlık

# Ağırlıklı linear regression
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X, y, sample_weight=weights)
```

---

### 4.6 **Robust Modeller Kullanma**

```python
# Huber Regressor (aykırı değerlere dayanıklı)
from sklearn.linear_model import HuberRegressor

model = HuberRegressor(epsilon=1.35, max_iter=100)
model.fit(X, y)

# RANSAC (Random Sample Consensus)
from sklearn.linear_model import RANSACRegressor

model = RANSACRegressor(random_state=42)
model.fit(X, y)
```

**Avantajları:**

- Modeli korur
- Veri kaybı olmaz
- Aykırı değerleri otomatik olarak azaltır

---

## 5. Aykırı Değer İşleme Kararı Ağacı

```
┌─────────────────────────────────────────┐
│ Aykırı Değer mi?                        │
└────────┬────────────────────────────────┘
         │
    ┌────┴────┐
    │          │
   HAYIR      EVET
    │          │
    │      ┌───┴────────────────────┐
    │      │ Hata mı?               │
    │      └───┬────────────────────┘
    │          │
    │      ┌───┴────────┐
    │      │            │
    │     EVET        HAYIR
    │      │            │
    │      │        ┌───┴────────────────┐
    │      │        │ Nadir olay mı?     │
    │      │        └───┬────────────────┘
    │      │            │
    │      │        ┌───┴────────┐
    │      │        │            │
    │      │       EVET        HAYIR
    │      │        │            │
    │   SİL    KORU/AĞIRLIK  DÖNÜŞTÜRMESİ
    │ (DROP)   + ROBUST        (Transform)
    │          MODEL          || CLIPPING
    │                           || WINDOW
    │
    └──────────────────────────────────────
         TEMÎZ VERİ → MODELLEME
```

---

## 6. Kod Örneği: Tam İşleme Akışı

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Veriyi yükle
df = pd.read_csv('data.csv')

# ===== ADIM 1: Aykırı Değerleri Tespit Et =====
print("=== AYKIRI DEĞER TESPİTİ ===\n")

for column in df.select_dtypes(include=[np.number]).columns:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[column] < lower) | (df[column] > upper)]

    print(f"Sütun: {column}")
    print(f"  Aykırı değer sayısı: {len(outliers)}")
    print(f"  Yüzdesi: {len(outliers)/len(df)*100:.2f}%\n")

# ===== ADIM 2: Görselleştir =====
print("=== GÖRSELLEŞTİRME ===\n")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Box Plot
df['age'].plot(kind='box', ax=axes[0])
axes[0].set_title('Box Plot')

# Histogram
df['age'].hist(bins=30, ax=axes[1], edgecolor='black')
axes[1].set_title('Histogram')

# Scatter
axes[2].scatter(range(len(df)), df['age'], alpha=0.5)
axes[2].axhline(y=upper, color='r', linestyle='--')
axes[2].axhline(y=lower, color='r', linestyle='--')
axes[2].set_title('Scatter Plot')

plt.tight_layout()
plt.show()

# ===== ADIM 3: İşleme =====
print("=== İŞLEME ===\n")

# Seçenek 1: Silme
df_dropped = df.drop(outliers.index)
print(f"Silme sonrası: {len(df_dropped)} satır")

# Seçenek 2: Clipping
df_clipped = df.copy()
df_clipped['age'] = df_clipped['age'].clip(lower=lower, upper=upper)
print(f"Clipping sonrası: {len(df_clipped)} satır")

# Seçenek 3: Winsorization
from scipy.stats.mstats import winsorize
df_wins = df.copy()
df_wins['age'] = winsorize(df_wins['age'], limits=[0.025, 0.025])
print(f"Winsorization sonrası: {len(df_wins)} satır")

# ===== ADIM 4: Karşılaştırma =====
print("\n=== KARŞILAŞTIRMA ===\n")
print(f"Orijinal Ortalama: {df['age'].mean():.2f}")
print(f"Silme Sonrası Ortalama: {df_dropped['age'].mean():.2f}")
print(f"Clipping Sonrası Ortalama: {df_clipped['age'].mean():.2f}")
print(f"Winsorization Sonrası Ortalama: {df_wins['age'].mean():.2f}")
```

---

## 7. En İyi Uygulamalar

### ✅ Yapılması Gerekenler:

- Aykırı değerleri sildikten **sonra** rapor et
- Başlangıç haline dönerek test et (model performansını karşılaştır)
- Dönemsel değişkenlerde haftanın gün vs. gibi faktörleri düşün
- Domain uzmanıyla danış
- Test setinde aykırı değerleri korumaya çalış (gerçek dünya simülasyonu)

### ❌ Yapılmaması Gerekenler:

- Sadece aykırı değerleri sil, hiçbir analiz yapmadan
- Tüm aykırı değerleri sil (legal/önemli olanlar olabilir)
- Eğitim ve test setinde farklı işlemler yap (data leakage riski)
- Aykırı değer işleminin modelsel sonucunu unutma

---

## 8. Özet Tablo: Yöntemlerin Karşılaştırması

| Yöntem             | Hız       | Duyarlılık | Veri Kaybı | Kullanım Alanı          |
| ------------------ | --------- | ---------- | ---------- | ----------------------- |
| Z-Score            | Çok Hızlı | Düşük      | Yok        | Normal veriler          |
| IQR                | Hızlı     | Orta       | Yok        | Tüm veriler (en yaygın) |
| Modified Z         | Hızlı     | Yüksek     | Yok        | Robust analiz           |
| Isolation Forest   | Orta      | Yüksek     | Yok        | Çok boyutlu veriler     |
| Silme              | Hızlı     | Yüksek     | Var        | Hata veriler            |
| Clipping/Winsorize | Hızlı     | Orta       | Yok        | Hafif aykırı değerler   |
| Log Transform      | Orta      | Orta       | Yok        | Çarpık dağılımlar       |
| Robust Models      | Yavaş     | Yüksek     | Yok        | Hassas analiz           |

---

## 9. Çıktı Örneği

```
=== AYKIRI DEĞER TESPİTİ ===

Sütun: age
  Aykırı değer sayısı: 12
  Yüzdesi: 1.20%

=== GÖRSELLEŞTİRME ===
[Box Plot oluşturuluyor...]
[Histogram oluşturuluyor...]
[Scatter Plot oluşturuluyor...]

=== İŞLEME ===
Silme sonrası: 988 satır
Clipping sonrası: 1000 satır
Winsorization sonrası: 1000 satır

=== KARŞILAŞTIRMA ===
Orijinal Ortalama: 45.12
Silme Sonrası Ortalama: 45.45
Clipping Sonrası Ortalama: 45.23
Winsorization Sonrası Ortalama: 45.31
```

---

## 10. Kaynaklar ve İleri Okuma

- Tukey, J.W. (1977). _Exploratory Data Analysis_
- Hawkins, D.M. (1980). _Identification of Outliers_
- James, G., Witten, D., Hastie, T., Tibshirani, R. (2013). _An Introduction to Statistical Learning_
- scikit-learn Outlier Detection: https://scikit-learn.org/stable/modules/outlier_detection.html

---

**Not:** Aykırı değer işleme, sanat ve bilim karışımıdır. Context özürlüdür!
