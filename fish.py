import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.preprocessing import StandardScaler


# ================================================
# YARDIMCI FONKSIYONLAR
# ================================================
def print_header(title):
    """Terminalde bolum basliklarini daha okunabilir yazdirir."""
    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)


def save_current_plot(plot_directory, filename, dpi=150):
    """Olusan aktif grafigi tek satirla kaydetmek icin kullanilir."""
    plt.tight_layout()
    plt.savefig(os.path.join(plot_directory, filename), dpi=dpi)
    plt.close()


# ================================================
# 1) VERIYI OKUMA
# ================================================
print_header("1) VERIYI OKUMA VE ILK KONTROL")

# Bu dosyanin bulundugu klasoru aliyoruz.
current_dir = os.path.dirname(os.path.abspath(__file__))

# Fish veri setinin tam dosya yolunu olusturuyoruz.
file_path = os.path.join(current_dir, "07 REGRESSION", "Fish.csv")
print(f"Veri dosyasi yolu: {file_path}")

# CSV dosyasini DataFrame olarak yukluyoruz.
df = pd.read_csv(file_path)

print("\nIlk 5 satir:")
print(df.head())


# ================================================
# 2) METINSEL EDA (TABLO UZERINDEN ANALIZ)
# ================================================
print_header("2) METINSEL EDA")

print("Sutun isimleri:")
print(df.columns)

print("\nVeri boyutu (satir, sutun):")
print(df.shape)

print("\nGenel bilgi (tipler ve null sayilari):")
print(df.info())

print("\nEksik deger sayilari:")
print(df.isnull().sum())

print("\nSayisal istatistiksel ozet:")
print(df.describe())

print("\nTekrar eden satir sayisi:")
print(df.duplicated().sum())

print("\nHer sutundaki essiz deger sayisi:")
print(df.nunique())

# Eksik degerlerin yuzdesini hesapliyoruz.
missing_pct = (df.isnull().sum() / len(df)) * 100
missing_pct = missing_pct[missing_pct > 0].sort_values(ascending=False)

print("\nEksik deger yuzdeleri:")
if missing_pct.empty:
    print("Veri setinde eksik deger bulunmamaktadir.")
else:
    print(missing_pct)


# ================================================
# 3) VERI TEMIZLEME KONTROLLERI
# ================================================
print_header("3) VERI TEMIZLEME KONTROLLERI")

print("Tamami bos satirlar:")
print(df[df.isnull().all(axis=1)])

print("\nEn az bir eksik deger iceren satirlar:")
print(df[df.isnull().any(axis=1)])

print("\nSpecies sutunundaki benzersiz turler:")
print(df["Species"].unique())


# ================================================
# 4) GORSEL EDA (GRAFIKLER)
# ================================================
print_header("4) GORSEL EDA VE GRAFIKLERI KAYDETME")

# Tum grafiklerin kaydedilecegi klasor
plot_dir = os.path.join(current_dir, "eda_grafikler")
os.makedirs(plot_dir, exist_ok=True)
print(f"Grafik klasoru: {plot_dir}")

# 4.1 Tur dagilimi
plt.figure(figsize=(8, 5))
sns.countplot(x="Species", data=df)
plt.title("Balik Turlerinin Dagilimi")
plt.xlabel("Tur")
plt.ylabel("Frekans")
plt.xticks(rotation=30)
save_current_plot(plot_dir, "01_tur_dagilimi.png")

# 4.2 Sayisal kolon histogramlari
numeric_cols = df.select_dtypes(include=["number"]).columns
df[numeric_cols].hist(figsize=(14, 10), bins=20, edgecolor="black")
plt.suptitle("Sayisal Degiskenlerin Histogramlari")
save_current_plot(plot_dir, "02_histogramlar.png")

# 4.3 Korelasyon heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df[numeric_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Sayisal Degiskenler Korelasyon Matrisi")
save_current_plot(plot_dir, "03_korelasyon_heatmap.png")

# 4.4 Her sayisal kolon icin tur bazli boxplot
for col in numeric_cols:
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=df, x="Species", y=col)
    plt.title(f"Ture Gore {col} Dagilimi")
    plt.xlabel("Balik Turu")
    plt.ylabel(col)
    plt.xticks(rotation=30)
    save_current_plot(plot_dir, f"04_boxplot_{col.lower()}.png")

# 4.5 Pairplot (siniflarin ayrilabilirligini gormek icin)
pair_grid = sns.pairplot(df, hue="Species", corner=True, diag_kind="hist")
pair_grid.savefig(os.path.join(plot_dir, "05_pairplot.png"), dpi=150)
plt.close("all")

print("Tum EDA grafikleri kaydedildi.")


# ================================================
# 5) MODEL ICIN VERI HAZIRLAMA
# ================================================
print_header("5) MODEL ICIN VERI HAZIRLAMA")

# Hedef degisken (y): Species
# Ozellikler (X): Species disindaki sayisal kolonlar
X = df.drop("Species", axis=1)
y = df["Species"]

# stratify=y -> sinif oranlari train ve testte benzer kalsin
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Egitim veri boyutu:", X_train.shape)
print("Test veri boyutu:", X_test.shape)

# Lojistik regresyon gibi modellerde olcek farki oldugu icin standardizasyon yararlidir.
scaler = StandardScaler()
scaled_X_train = scaler.fit_transform(X_train)
scaled_X_test = scaler.transform(X_test)


# ================================================
# 6) OVR VE OVO TEMEL MODELLER
# ================================================
print_header("6) OVR VE OVO TEMEL MODELLER")

labels = sorted(y.unique())


def evaluate_and_plot(model_name, y_true, y_pred, labels_list, cm_filename, cmap):
    """Model metriklerini yazdirir ve confusion matrix kaydeder."""
    print(f"\n{model_name} Sonuclari")
    print("-" * 40)

    acc = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_true, y_pred, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=labels_list)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        xticklabels=labels_list,
        yticklabels=labels_list,
    )
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    save_current_plot(plot_dir, cm_filename)

    report_dict = classification_report(
        y_true, y_pred, zero_division=0, output_dict=True
    )
    return {
        "Model": model_name,
        "Test Accuracy": round(acc, 4),
        "Test F1-Macro": round(report_dict["macro avg"]["f1-score"], 4),
        "Test F1-Weighted": round(report_dict["weighted avg"]["f1-score"], 4),
    }


# OvR temel model
ovr_base = OneVsRestClassifier(
    LogisticRegression(max_iter=5000, class_weight="balanced", solver="lbfgs")
)
ovr_base.fit(scaled_X_train, y_train)
y_pred_ovr_base = ovr_base.predict(scaled_X_test)
row_ovr_base = evaluate_and_plot(
    "OvR (Temel)",
    y_test,
    y_pred_ovr_base,
    labels,
    "06_ovr_confusion_matrix.png",
    "Blues",
)

# OvO temel model
ovo_base = OneVsOneClassifier(
    LogisticRegression(max_iter=5000, class_weight="balanced", solver="lbfgs")
)
ovo_base.fit(scaled_X_train, y_train)
y_pred_ovo_base = ovo_base.predict(scaled_X_test)
row_ovo_base = evaluate_and_plot(
    "OvO (Temel)",
    y_test,
    y_pred_ovo_base,
    labels,
    "07_ovo_confusion_matrix.png",
    "Greens",
)


# ================================================
# 7) GRIDSEARCHCV ILE OVR MODELINI IYILESTIRME
# ================================================
print_header("7) GRIDSEARCHCV ILE OVR MODELINI IYILESTIRME")

# GridSearch ile C ve solver degerlerini tarayarak daha iyi kombinasyonu buluyoruz.
param_grid = {
    "estimator__C": [0.01, 0.1, 1, 10, 100],
    "estimator__solver": ["liblinear", "lbfgs"],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    estimator=OneVsRestClassifier(
        LogisticRegression(max_iter=5000, class_weight="balanced")
    ),
    param_grid=param_grid,
    cv=cv,
    scoring=["roc_auc_ovr", "recall_macro", "accuracy", "f1_macro"],
    refit="roc_auc_ovr",
    n_jobs=-1,
    return_train_score=True,
)

grid.fit(scaled_X_train, y_train)
best_ovr = grid.best_estimator_
y_pred_ovr_tuned = best_ovr.predict(scaled_X_test)

print("En iyi hiperparametreler:", grid.best_params_)
print(f"En iyi CV ROC_AUC_OVR: {grid.best_score_:.4f}")

best_idx = grid.best_index_
print(
    f"Best CV Recall Macro: {grid.cv_results_['mean_test_recall_macro'][best_idx]:.4f}"
)
print(f"Best CV Accuracy: {grid.cv_results_['mean_test_accuracy'][best_idx]:.4f}")
print(f"Best CV F1 Macro: {grid.cv_results_['mean_test_f1_macro'][best_idx]:.4f}")

row_ovr_tuned = evaluate_and_plot(
    "OvR (GridSearch)",
    y_test,
    y_pred_ovr_tuned,
    labels,
    "08_ovr_gridsearch_confusion_matrix.png",
    "Purples",
)


# ================================================
# 8) MODELLERI TEK TABLODA KARSILASTIRMA
# ================================================
print_header("8) MODEL KARSILASTIRMA TABLOSU")

comparison_df = pd.DataFrame([row_ovr_base, row_ovo_base, row_ovr_tuned])
print(comparison_df.to_string(index=False))

print_header("BITTI")
print("Script tamamlandi. Grafikler ve confusion matrix dosyalari kaydedildi.")
