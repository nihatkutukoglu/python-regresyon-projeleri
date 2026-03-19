# Regresyon Modelleme ve Sonrası - Uygulama Notu

Bu not, projede adım adım yaptığımız regresyon sürecini sade bir akışla anlatır.

Amaç:

- Hedef değişkeni (Y) tahmin etmek
- İlk model düşük veya orta R2 verirse ne yapılacağını sırayla görmek
- Basit kodla model kurmak, karşılaştırmak, hiperparametre ayarı yapmak

---

## 1) Problem Tanımı ve Veri

Bu projede diyabet verisiyle çalıştık.

Hedef değişken:

- `Y`: Hastalık ilerleme skoru (tahmin etmeye çalıştığımız değer)

Özellikler:

- `AGE`: Yaş
- `SEX`: Cinsiyet (kodlanmış)
- `BMI`: Vücut kitle indeksi
- `BP`: Kan basıncı
- `S1`: Total serum kolesterol
- `S2`: LDL
- `S3`: HDL
- `S4`: Total kolesterol / HDL oranı
- `S5`: Trigliserit ile ilişkili log ölçüm
- `S6`: Glukoz

Not: Özellikler arttıkça modelin bilgisi artar, ama her özellik aynı derecede fayda sağlamaz.

---

## 2) İlk Kontroller (EDA)

Model kurmadan önce şunları kontrol ettik:

- `head()`
- `columns`
- `shape`
- `info()`
- `isnull().sum()`
- `describe()`
- `duplicated().sum()`
- `nunique()`

Temel amaç:

- Eksik veri var mı?
- Veri tipleri uygun mu?
- Aykırı uç veya tutarsızlık var mı?

Basit örnek:

```python
import pandas as pd

df = pd.read_excel("07 REGRESSION/diyabet.xlsx")
print(df.head())
print(df.info())
print(df.isnull().sum())
print(df.describe())
```

---

## 3) Modelleme İçin Hazırlık

Önce veri eğitim/test olarak ayrıldı, sonra ölçekleme yapıldı.

Neden ölçekleme?

- Lasso, Ridge, ElasticNet gibi regülarizasyon modelleri ölçekten etkilenir.
- Farklı birimlerdeki özellikler aynı seviyeye gelir.

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X = df.drop("Y", axis=1)
y = df["Y"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

---

## 4) Baseline Model: Linear Regression

İlk referans model olarak Linear Regression kurduk.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

lin = LinearRegression()
lin.fit(X_train_scaled, y_train)
y_pred = lin.predict(X_test_scaled)

print("MSE:", mean_squared_error(y_test, y_pred))
print("R2:", r2_score(y_test, y_pred))
```

Bu projede yaklaşık sonuç:

- R2: 0.45 civarı

Yorum:

- Çok kötü değil, ama güçlü de değil.
- Hedef değişkenin yaklaşık %45-46 varyansını açıklıyor.

---

## 5) R2 Düşük/Orta Çıkınca İzlenen Sıra

Bizim izlediğimiz pratik sıra:

1. Baseline Linear Regression sonucu al
2. Lasso dene
3. Ridge dene
4. ElasticNet dene
5. Model karşılaştırması (LazyPredict)
6. K-Fold Cross-Validation uygula
7. GridSearchCV ile en iyi hiperparametreleri bul
8. Test seti üzerinde tekrar değerlendir

Bu sıra, "önce kolay kazanımlar" yaklaşımıdır.

---

## 6) Regülarizasyon Modelleri

### Lasso

- L1 cezası kullanır
- Gereksiz bazı katsayıları sıfıra itebilir (özellik seçimi etkisi)

```python
from sklearn.linear_model import Lasso

lasso = Lasso(alpha=0.1) # alpha 0.1 hızlı başlangıç benchmarkı. ileride grid search cv ile en iyi alphayı buluruz. Alpha regülarizasyonun ceza katsayısıdır.
lasso.fit(X_train_scaled, y_train)
y_pred_lasso = lasso.predict(X_test_scaled)
```

### Ridge

- L2 cezası kullanır
- Katsayıları küçültür, ama genelde sıfır yapmaz

```python
from sklearn.linear_model import Ridge

ridge = Ridge(alpha=0.1)
ridge.fit(X_train_scaled, y_train)
y_pred_ridge = ridge.predict(X_test_scaled)
```

### ElasticNet

- L1 + L2 karışımı
- `l1_ratio` ile denge ayarlanır

```python
from sklearn.linear_model import ElasticNet

enet = ElasticNet(alpha=0.1, l1_ratio=0.5)
enet.fit(X_train_scaled, y_train)
y_pred_enet = enet.predict(X_test_scaled)
```

---

## 7) Metriklerin Anlamı

- MAE (Mean Absolute Error):
  - Ortalama mutlak hata
  - Küçük olması iyidir

- MSE (Mean Squared Error):
  - Hatanın karesinin ortalaması
  - Büyük hataları daha fazla cezalandırır
  - Küçük olması iyidir

- RMSE:
  - MSE'nin karekökü
  - Hedefle aynı birimdedir
  - Küçük olması iyidir

- R2 Score:
  - Modelin açıklama gücü
  - 1'e yaklaştıkça daha iyi
  - 0: ortalama tahmin kadar
  - Negatif: ortalamadan daha kötü

Pratik okuma:

- R2 0.45 -> orta seviye
- R2 0.70+ -> birçok problemde iyi
- R2 0.90+ -> veri/problem yapısına göre çok iyi

---

## 8) LazyPredict ile Hızlı Karşılaştırma

Amaç:

- Tek tek model kurmadan çok sayıda modeli hızlı görmek

```python
from lazypredict.Supervised import LazyRegressor

lazy = LazyRegressor(verbose=0, ignore_warnings=True, predictions=False)
models, _ = lazy.fit(X_train, X_test, y_train, y_test)
print(models.head(10))
```

Bu projede üst sıralarda Lasso/Lars türevleri geldi.

---

## 9) GridSearchCV + K-Fold Cross-Validation

En kritik adım: "en iyi alpha" gibi parametreleri sistematik bulmak.

Neden Pipeline?

- Her fold içinde scaler tekrar fit edilir
- Veri sızıntısı (data leakage) riski azalır

```python
import numpy as np
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso

cv = KFold(n_splits=5, shuffle=True, random_state=42) # veriyi 5 parçaya böler 4 parça ile eğitir 1 parça ile doğrular

pipe = Pipeline([ # pipeline adımları sıraya koyar
    ("scaler", StandardScaler()), # önce standartlaştırır
    ("model", Lasso(max_iter=10000)) # lasso model
]) # veri sızıntısı önlenir

param_grid = { # deneyeceğimiz alpha değer listesi üretilir
    "model__alpha": np.logspace(-3, 1, 30) # 30 farklı değer üretir 0.0001 ile 10 arasında
}

grid = GridSearchCV(
    estimator=pipe, # gridsearch her denemede pipelineımızı çalıştırır
    param_grid=param_grid,
    cv=cv,
    scoring="r2",
    n_jobs=-1
)

grid.fit(X_train, y_train)

print("Best Params:", grid.best_params_)
print("Best CV R2:", grid.best_score_)

best_model = grid.best_estimator_
y_pred_best = best_model.predict(X_test)
print("Test R2:", r2_score(y_test, y_pred_best))
```

Bu projede örnek iyi sonuç:

- En iyi model: Lasso
- En iyi alpha: yaklaşık 0.57
- Test R2: yaklaşık 0.4617

Yani küçük ama gerçek bir iyileşme alındı.

---

## 10) Sonuçları Nasıl Yorumlarız?

- Train çok iyi, test zayıf -> overfitting şüphesi
- CV ve test birbirine yakın -> model daha güvenilir
- Çok küçük farklar için aşırı karmaşık modele gitmek her zaman doğru değil

Bu projede:

- R2 orta seviyede
- Regülarizasyon + tuning ile küçük artış var
- Veri yapısı nedeniyle büyük sıçrama beklenmeyebilir

---

## 11) R2'yi Artırmak İçin Sonraki Adımlar

1. Feature engineering

- Etkileşim terimleri
- Log/dönüşüm
- Domain bilgisi ile yeni özellikler

2. Outlier analizi

- IQR, z-score ile kontrol
- Etkisinin karşılaştırmalı ölçümü

3. Farklı model aileleri

- RandomForestRegressor
- GradientBoostingRegressor
- XGBoost / LightGBM (kurulum uygunsa)

4. Daha iyi doğrulama

- Repeated K-Fold
- Nested CV (ileri seviye)

---

## 12) Baştan Sona Minimal Akış (Tek Parça Kod)

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, Ridge, ElasticNet
from sklearn.metrics import r2_score, mean_squared_error

# 1) Veri
df = pd.read_excel("07 REGRESSION/diyabet.xlsx")
X = df.drop("Y", axis=1)
y = df["Y"]

# 2) Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3) CV ayarı
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# 4) Tuning listesi
search_space = {
    "Lasso": (
        Lasso(max_iter=10000),
        {"model__alpha": np.logspace(-3, 1, 30)}
    ),
    "Ridge": (
        Ridge(),
        {"model__alpha": np.logspace(-3, 2, 30)}
    ),
    "ElasticNet": (
        ElasticNet(max_iter=20000),
        {
            "model__alpha": np.logspace(-3, 1, 20),
            "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]
        }
    )
}

best_name = None
best_r2 = -999
best_params = None

for name, (estimator, params) in search_space.items():
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", estimator)
    ])

    grid = GridSearchCV(pipe, params, cv=cv, scoring="r2", n_jobs=-1)
    grid.fit(X_train, y_train)

    y_pred = grid.best_estimator_.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)

    print("\n", name)
    print("Best Params:", grid.best_params_)
    print("CV R2:", round(grid.best_score_, 4))
    print("Test R2:", round(r2, 4))
    print("Test MSE:", round(mse, 4))

    if r2 > best_r2:
        best_r2 = r2
        best_name = name
        best_params = grid.best_params_

print("\nEn iyi model:", best_name)
print("En iyi Test R2:", round(best_r2, 4))
print("En iyi parametreler:", best_params)
```

---

## 13) Kısa Özet

Yaptığımız yol haritası:

1. EDA ve veri temizliği kontrolleri
2. Baseline Linear Regression
3. Lasso/Ridge/ElasticNet
4. LazyPredict ile geniş karşılaştırma
5. GridSearchCV + KFold ile hiperparametre optimizasyonu
6. En iyi modeli testte doğrulama

Bu akış, gerçek projelerde en güvenli ve anlaşılır regresyon çalışma düzenlerinden biridir.
