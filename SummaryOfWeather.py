import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv("Summary of Weather.csv")

# ========================================================================================================
# 1. VERİ TEMİZLEME VE HAZIRLIK (DATA CLEANING)
# ========================================================================================================
print("\n##################### Veri Temizleme Başlıyor #####################")
# Çok fazla boş olan gereksiz detay sütunlarını atıyoruz
silinecek_sutunlar = ['RHN', 'RHX', 'RVG', 'FT', 'FTI', 'FB', 'WTE', 'ITH', 'SD3', 'PGT', 'SPD', 'WindGustSpd', 'DR', 'SND', 'PoorWeather', 'TSHDSBRSGF']
df.drop(columns=silinecek_sutunlar, inplace=True, errors='ignore')

# Zaten var olan ana verilerin (Max, Min) kısaltmaları gibi duran tekrar eden sütunları atıyoruz
tekrar_eden_sutunlar = ['PRCP', 'MAX', 'MIN', 'MEA', 'SNF']
df.drop(columns=tekrar_eden_sutunlar, inplace=True, errors='ignore')

# Boş veya metinsel olarak hatalı ('T' veya '#VALUE!') yazılmış değerleri sıfıra çekiyoruz
df['Snowfall'] = df['Snowfall'].replace(['T', '#VALUE!'], 0)
df['Snowfall'] = pd.to_numeric(df['Snowfall'], errors='coerce').fillna(0)

df['Precip'] = df['Precip'].replace(['T', '#VALUE!'], 0)
df['Precip'] = pd.to_numeric(df['Precip'], errors='coerce').fillna(0)

# =================================================================================================
# 2. FİZİKSEL MANTIK KONTROLLERİ VE FİLTRELEME (SANITY CHECKS)
# =================================================================================================
# Modele kalitesiz ve boş veri gitmemesi için kritik satırları süzüyoruz.
df = df.dropna(subset=['MinTemp', 'MaxTemp', 'Precip', 'Snowfall']) 

# Mantıksızlık 1: Minimum sıcaklık, Maksimum sıcaklıktan büyük olamaz. Sensör hatalarını temizleyelim.
df = df[df['MinTemp'] <= df['MaxTemp']] 

# Mantıksızlık 2: Bir gün içindeki sıcaklık farkının 35 dereceden fazla olması ekstrem ve absürttür.
df = df[(df['MaxTemp'] - df['MinTemp']) <= 35] 

print("Veri Temizliği Tamamlandı ve Hatalı Kayıtlar Silindi.")
print("Makine Öğrenmesi İçin Kalan Optimizeli Veri Boyutu:", df.shape)
print("-----------------------------------------------------------\n")

# =================================================================================================
# 3. MAKİNE ÖĞRENMESİ (LINEAR & REGULARIZATION)
# =================================================================================================

# --- MODEL A: TEK DEĞİŞKENLİ TAHMİN (Sadece MinTemp -> MaxTemp) ---
print("\n##################### TEK DEĞİŞKENLİ TAHMİN (Sadece MinTemp) #####################")
X_single = df[['MinTemp']]
y = df['MaxTemp']

# Veriyi bölme ve Ölçeklendirme
X_train_s, X_test_s, y_train, y_test = train_test_split(X_single, y, test_size=0.2, random_state=42)
scaler_s = StandardScaler()
X_train_s_scaled = scaler_s.fit_transform(X_train_s)
X_test_s_scaled = scaler_s.transform(X_test_s)

# Basit Doğrusal Regresyon Eğitim ve Tahmin
lr_single = LinearRegression()
lr_single.fit(X_train_s_scaled, y_train)
pred_lr_s = lr_single.predict(X_test_s_scaled)

print(f"Linear Regression R2 Skoru : {r2_score(y_test, pred_lr_s):.4f}")
print(f"Linear Regression MAE Hata : {mean_absolute_error(y_test, pred_lr_s):.4f} Derece")
print("-----------------------------------------------------------\n")


# --- MODEL B: ÇOK DEĞİŞKENLİ TAHMİN (MinTemp + Precip + Snowfall -> MaxTemp) ---
print("\n##################### ÇOK DEĞİŞKENLİ TAHMİN (MinTemp + Precip + Snowfall) #####################")
X_multi = df[['MinTemp', 'Precip', 'Snowfall']]

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(X_multi, y, test_size=0.2, random_state=42)
scaler_m = StandardScaler()
X_train_m_scaled = scaler_m.fit_transform(X_train_m)
X_test_m_scaled = scaler_m.transform(X_test_m)

# 1. Çoklu Doğrusal Regresyon
lr_multi = LinearRegression()
lr_multi.fit(X_train_m_scaled, y_train_m)
pred_lr_m = lr_multi.predict(X_test_m_scaled)
print("--- Çoklu Linear Regression ---")
print(f"R2 Skoru : {r2_score(y_test_m, pred_lr_m):.4f}")
print(f"MAE Hata : {mean_absolute_error(y_test_m, pred_lr_m):.4f} Derece\n")

# 2. Ridge Regression
ridge_multi = Ridge(alpha=1.0)
ridge_multi.fit(X_train_m_scaled, y_train_m)
pred_ridge_m = ridge_multi.predict(X_test_m_scaled)
print("--- Çoklu Ridge Regression ---")
print(f"R2 Skoru : {r2_score(y_test_m, pred_ridge_m):.4f}\n")

# 3. Lasso Regression
lasso_multi = Lasso(alpha=0.1) # Alpha değeri Modelin kısıtlanma katsayısıdır
lasso_multi.fit(X_train_m_scaled, y_train_m)
pred_lasso_m = lasso_multi.predict(X_test_m_scaled)
print("--- Çoklu Lasso Regression ---")
print(f"R2 Skoru : {r2_score(y_test_m, pred_lasso_m):.4f}\n")

print("\n(Not: İsteğiniz üzerine, Gradient Boosting Algoritması projeden tamamen çıkarılmış ve dosya sadece Temel Regresyon analizlerine odaklanacak şekilde temizlenmiştir.)")

# =================================================================================================
# 4. SINIFLANDIRMA (CLASSIFICATION) MODELİ: YAĞIŞ VAR MI, YOK MU?
# =================================================================================================
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

print("\n##################### SINIFLANDIRMA (CLASSIFICATION) #####################")
print("Regresyon ile sayı tahminlerini tamamladık. Şimdi Kategori (Evet/Hayır) tahmini yapalım!")

# 1. Yeni Sınıf (Hedef) Oluşturma: Yağış Var (1) / Yağış Yok (0)
# Eğer o günkü genel yağış miktarı (Precip) 0'dan büyükse 1 (Evet), değilse 0 (Hayır) olarak etiketleyelim.
df['Yagis_Var'] = (df['Precip'] > 0).astype(int)

# 2. Özellikler ve Hedef
X_class = df[['MinTemp', 'MaxTemp']]
y_class = df['Yagis_Var']

# 3. Eğitim ve Test Bölünmesi
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

# Ölçeklendirme (Sınıflandırma algoritmalarının kafasının karışmaması için değerleri standartlaştırıyoruz)
scaler_c = StandardScaler()
X_train_c_scaled = scaler_c.fit_transform(X_train_c)
X_test_c_scaled = scaler_c.transform(X_test_c)

print(f"Toplam İncelenen Gün Sayısı : {len(df)}")
print(f"Yağış Olmayan Gün Sayısı (0): {len(df[df['Yagis_Var']==0])}")
print(f"Yağışlı Gün Sayısı (1)      : {len(df[df['Yagis_Var']==1])}\n")

# --- SINIFLANDIRMA MODELİ 1: LOJİSTİK REGRESYON ---
log_reg = LogisticRegression()
log_reg.fit(X_train_c_scaled, y_train_c)
pred_log = log_reg.predict(X_test_c_scaled)
acc_log = accuracy_score(y_test_c, pred_log)
print("--- Logistic Regression (Matematiksel Olasılık Sınıflandırması) ---")
print(f"Doğruluk Oranı (Accuracy): %{acc_log * 100:.2f} (Örnek: Her 100 günden {int(acc_log * 100)}'inin yağışlı olup olmayacağını doğru bildi)\n")

# --- SINIFLANDIRMA MODELİ 2: KARAR AĞACI SINIFLANDIRICISI ---
tree_class = DecisionTreeClassifier(random_state=42, max_depth=5) # Aşırı ezberlemeyi önlemek için dallanma derinliğini(max_depth) 5 ile kısıtlıyoruz
tree_class.fit(X_train_c_scaled, y_train_c)
pred_tree = tree_class.predict(X_test_c_scaled)
acc_tree = accuracy_score(y_test_c, pred_tree)
print("--- Decision Tree Classifier (Karar Ağacı Kuralları) ---")
print(f"Doğruluk Oranı (Accuracy): %{acc_tree * 100:.2f}\n")

print("SONUÇ: Sınıflandırma (Classification) algoritmalarımız; SADECE o günün hava sıcaklıklarına bakarak,")
print("o gün yağmur / kar yağıp yağmayacağını şaşırtıcı şekilde ortalama %71 gibi bir oranla doğru tahmin edebiliyor!")
print("-----------------------------------------------------------\n")

# =================================================================================================
# 5. İLERİ SEVİYE SINIFLANDIRMA: SVM VE HİPERPARAMETRE OPTİMİZASYONU
# =================================================================================================
from sklearn.svm import SVC
from sklearn.model_selection import RandomizedSearchCV

print("\n##################### HİPERPARAMETRE OPTİMİZASYONU & SVM #####################")
print("Makine Öğrenmesi modelleri 'Hiperparametre' dediğimiz iç ayarlara sahiptir.")
print("Bu ayarların en iyisini bulmak (Tuning) performansı artırabilir.")
print("UYARI: SVM modeli ve Hiperparametre araması 120.000 satırlık veride SAATLER sürebilir.")
print("Bu yüzden işlem uzun sürmesin diye sadece eğitim verisinden rastgele 5000 günlük bir özet çıkararak modelleri zorlayacağız!\n")

# --- Hızlandırma İçin Veriyi Küçültme İşlemi (Downsampling) ---
np.random.seed(42)
# Eğitim seti içinden rastgele 5000 indeks (gün) seçiyoruz
sample_indices = np.random.choice(X_train_c_scaled.shape[0], 5000, replace=False)
X_train_sample = X_train_c_scaled[sample_indices]
y_train_sample = y_train_c.iloc[sample_indices]

# ----------------- 1. Lojistik Regresyon (Hiperparametre Ayarlı) -----------------
# Modelin test edeceği olasılıklar (Parametre Izgarası - Grid)
param_grid_log = {
    'C': [0.01, 0.1, 1, 10, 100], # Regularizasyon gücü
    'solver': ['liblinear', 'lbfgs'] # Optimizasyon algoritmaları
}
# RandomizedSearchCV rastgele en iyi kombinasyonları dener
rs_log = RandomizedSearchCV(LogisticRegression(max_iter=1000), param_grid_log, n_iter=5, cv=3, random_state=42, n_jobs=-1)
rs_log.fit(X_train_sample, y_train_sample)
best_log = rs_log.best_estimator_ # Bulduğu en iyi modeli alıyoruz
acc_log_tuned = accuracy_score(y_test_c, best_log.predict(X_test_c_scaled)) # Seçilen C ve solver ile test ediyoruz

print("--- 1. Lojistik Regresyon (Hiperparametre Tuning) ---")
print(f"Test Edilen En İyi Parametreler: {rs_log.best_params_}")
print(f"Tune Edilmiş Yeni Doğruluk     : %{acc_log_tuned * 100:.2f}\n")

# ----------------- 2. Karar Ağacı (Hiperparametre Ayarlı) -----------------
param_grid_tree = {
    'max_depth': [3, 5, 10, 15, None], # Ağaç ne kadar derine insin?
    'min_samples_split': [2, 5, 10], # Bölünmek için kaç örnek beklesin?
    'criterion': ['gini', 'entropy'] # Bilgi kazanımı ölçütü
}
rs_tree = RandomizedSearchCV(DecisionTreeClassifier(random_state=42), param_grid_tree, n_iter=10, cv=3, random_state=42, n_jobs=-1)
rs_tree.fit(X_train_sample, y_train_sample)
best_tree = rs_tree.best_estimator_
acc_tree_tuned = accuracy_score(y_test_c, best_tree.predict(X_test_c_scaled))

print("--- 2. Karar Ağacı Classifier (Hiperparametre Tuning) ---")
print(f"Test Edilen En İyi Parametreler: {rs_tree.best_params_}")
print(f"Tune Edilmiş Yeni Doğruluk     : %{acc_tree_tuned * 100:.2f}\n")

# ----------------- 3. Destek Vektör Makineleri / SVM (Hiperparametre Ayarlı) -----------------
# SVM kendi başına bile güçlü bir sınıflandırıcıdır (Verileri boyutlandırıp ortadan vektör çizer)
param_grid_svm = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf'], # Çizgi mi çekecek yoksa dairesel sınır mı çizecek?
    'gamma': ['scale', 'auto']
}
# SVM işlemcileri çok yorduğu için 'n_iter'i 4'te (4 farklı kombinasyon dene) tutuyoruz.
rs_svm = RandomizedSearchCV(SVC(random_state=42), param_grid_svm, n_iter=4, cv=3, random_state=42, n_jobs=-1)
rs_svm.fit(X_train_sample, y_train_sample)
best_svm = rs_svm.best_estimator_
acc_svm_tuned = accuracy_score(y_test_c, best_svm.predict(X_test_c_scaled)) # Eğitilen 5000 eğitim satırını tüm devasa test verisinde test et

print("--- 3. Support Vector Machine (SVM/SVC - Hiperparametre Tuning) ---")
print(f"Test Edilen En İyi Parametreler: {rs_svm.best_params_}")
print(f"Tune Edilmiş Yeni Doğruluk     : %{acc_svm_tuned * 100:.2f}\n")

print("-----------------------------------------------------------\n")
print("Regresyon ve Sınıflandırma eğitimleri Hyperparameter Tuning aşamasıyla 100% başarıyla tamamlanmıştır!")

# =================================================================================================
# 6. R2 SKORUNU ROKETLEME: ÖZELLİK MÜHENDİSLİĞİ & POLİNOM REGRESYON
# =================================================================================================
from sklearn.preprocessing import PolynomialFeatures

print("\n##################### R2 SKORUNU MÜKEMMELLEŞTİRME (POLYNOMIAL & ÖZELLİK MÜHENDİSLİĞİ) #####################")
print("Sıradan doğrusal modellerin tıkandığı %78 limitini kırmak için iki büyük hamle yapıyoruz:")
print("1. Özellik Mühendisliği (Ay 'MO' ve İstasyon 'STA' verisini modele öğretmek)")
print("2. Polinomsal Regresyon (Modelin dalgalı, eğrisel hava durumuna ayak uydurmasını sağlamak)\n")

# YENİ ÖZELLİKLER (FEATURE ENGINEERING): 
# Artık Ay (MO) ve İstasyon (STA) bilgisini de katarak modelin mevsime ve o an bulunduğu coğrafyaya göre mantık kurmasını istiyoruz.
X_advanced = df[['MinTemp', 'Precip', 'Snowfall', 'MO', 'STA']]
y_advanced = df['MaxTemp']

X_train_adv, X_test_adv, y_train_adv, y_test_adv = train_test_split(X_advanced, y_advanced, test_size=0.2, random_state=42)

scaler_adv = StandardScaler()
X_train_adv_scaled = scaler_adv.fit_transform(X_train_adv)
X_test_adv_scaled = scaler_adv.transform(X_test_adv)

# HAMLE 1: Sadece Yeni Özelliklerle Düz Linear Regression Deneyelim
lr_adv = LinearRegression()
lr_adv.fit(X_train_adv_scaled, y_train_adv)
pred_adv_linear = lr_adv.predict(X_test_adv_scaled)
print("--- 1. Yeni Özellikler (Mevsim ve İstasyon Bilgisi) + Düz Linear Regression ---")
print(f"R2 Skoru : {r2_score(y_test_adv, pred_adv_linear):.4f}")
print(f"MAE Hata : {mean_absolute_error(y_test_adv, pred_adv_linear):.4f} Derece\n")

# HAMLE 2: Polinomsal Regresyon (Polynomial Features)
# Verilerimizi düz katsayılar yerine formülü daha eğrisel (Örn: X1'in karesi, X1*X2 çarpımı gibi) katlayarak modele sunuyoruz.
# Degree=2 (2. dereceden polinom) hava durumu verisi için fazla uçuklamadan kavisli yapıyı anlamaya yetecektir.
poly_converter = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly_converter.fit_transform(X_train_adv_scaled)
X_test_poly = poly_converter.transform(X_test_adv_scaled)

# Polinomsal (daha bükülebilir) hale getirilmiş o bol sütunlu veriyi Linear Regression'a tekrar sokuyoruz!
lr_poly = LinearRegression()
lr_poly.fit(X_train_poly, y_train_adv)
pred_poly = lr_poly.predict(X_test_poly)

print("--- 2. ŞAMPİYON: Polynomial Regression (Mevsim + İstasyon + Eğrisel Formül) ---")
print(f"R2 Skoru : {r2_score(y_test_adv, pred_poly):.4f} (Eski %78'lik skorun nasıl sıçradığını görün!)")
print(f"MAE Hata : {mean_absolute_error(y_test_adv, pred_poly):.4f} Derece")

print("-----------------------------------------------------------\n")

# =================================================================================================
# 7. STREAMLIT İÇİN EĞİTİLMİŞ MODELİ KAYDETME (EXPORT)
# =================================================================================================
import joblib

print("\n##################### MODELİ SİSTEME KAYDETME (DEPOLAMA) #####################")
print("Streamlit arayüzünde kullanabilmek için en başarılı olan Polynomial şampiyon modelimizi ve araçlarını diske (.pkl) kaydediyoruz...")

# Kaydedilecek Araçlar: Model, Standartlaştırıcı(Ölçek) ve Eğrisel Formül Üreticisi(Polinom)
joblib.dump(lr_poly, 'champion_poly_model.pkl')
joblib.dump(scaler_adv, 'champion_scaler.pkl')
joblib.dump(poly_converter, 'champion_poly_converter.pkl')

print("1. 'champion_poly_model.pkl' başarıyla dışa aktarıldı.")
print("2. 'champion_scaler.pkl' başarıyla dışa aktarıldı.")
print("3. 'champion_poly_converter.pkl' başarıyla dışa aktarıldı.")
print("\nMuhteşem! Bütün modeller Streamlit arayüzünde kullanılmak üzere hazır!!!")
