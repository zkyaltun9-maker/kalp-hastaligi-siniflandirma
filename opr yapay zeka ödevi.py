import glob
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# 1. 'heart_disease*.csv' dosyasını mevcut klasör, üst klasör ve İndirilenler'de bul
aday_yollar = [
    os.path.join(".", "heart_disease*.csv"),
    os.path.join("..", "heart_disease*.csv"),
    os.path.join(os.path.expanduser("~"), "Downloads", "heart_disease*.csv"),
]

bulunan_dosyalar = []
for desen in aday_yollar:
    bulunan_dosyalar.extend(glob.glob(desen))

if not bulunan_dosyalar:
    raise FileNotFoundError(
        "heart_disease ile başlayan CSV dosyası bulunamadı. Dosyayı klasörüne koy."
    )

dosya_yolu = bulunan_dosyalar[0]
df = pd.read_csv(dosya_yolu)

# 2. Hedef sütunu (Heart Disease Status) kontrol et ve sayısal hale getir (No -> 0, Yes -> 1)
hedef_sutun = "Heart Disease Status"
sinif_dagilimi = df[hedef_sutun].value_counts().to_dict()

y = df[hedef_sutun].map({"No": 0, "Yes": 1})
X = df.drop(columns=[hedef_sutun])

# 3. Kategorik sütunları sayısal (one-hot) formata çevir ve eksik sayısal verileri medyan ile doldur
X = pd.get_dummies(X, drop_first=True)
X = X.fillna(X.median(numeric_only=True))

# 4. Veri setini %80 eğitim (training) ve %20 test (testing) olarak ayır
test_orani = 0.2
rastgele_tohum = 250591
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_orani, random_state=rastgele_tohum
)

# 5. Model parametrelerini bir sözlük değişkeninde sakla
model_parametreleri = {
    "n_estimators": 120,
    "learning_rate": 0.05,
    "max_depth": 4,
    "subsample": 0.8,
    "random_state": rastgele_tohum,
}

# 6. GradientBoostingClassifier algoritmasını eğit ve test setinde tahmin yap
model = GradientBoostingClassifier(**model_parametreleri)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 7. Başarı metriklerini ayrı değişkenlerde hesapla
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

# 8. Karmaşıklık matrisi ve özellik önem sıralamasını hazırla
cm = confusion_matrix(y_test, y_pred)
onemli_ozellikler = (
    pd.Series(model.feature_importances_, index=X.columns)
    .sort_values(ascending=False)
    .head(5)
)

# 9. Tüm bilgileri ve metrikleri ekrana çıktı olarak yazdır
print("=" * 52)
print("   KALP HASTALIĞI SINIFLANDIRMA ANALİZİ (GRADIENT BOOSTING)")
print("=" * 52)
print(f"Kullanılan Dosya      : {dosya_yolu}")
print(f"Toplam Satır / Sütun  : {df.shape[0]} satır / {df.shape[1]} sütun")
print(f"İşlenmiş Özellik Sayısı: {X.shape[1]}")
print(f"Sınıf Dağılımı        : {sinif_dagilimi}")
print(f"Eğitim / Test Boyutu  : {len(X_train)} eğitim / {len(X_test)} test")

print("\n--- MODEL PARAMETRELERİ (model_parametreleri) ---")
for anahtar, deger in model_parametreleri.items():
    print(f"  {anahtar}: {deger}")

print("\n--- DEĞERLENDİRME METRİKLERİ ---")
print(f"  Accuracy  : {accuracy:.4f} (%{accuracy * 100:.2f})")
print(f"  Precision : {precision:.4f} (%{precision * 100:.2f})")
print(f"  Recall    : {recall:.4f} (%{recall * 100:.2f})")
print(f"  F1 Score  : {f1:.4f} (%{f1 * 100:.2f})")

print("\n--- KARMAŞIKLIK MATRİSİ (CONFUSION MATRIX) ---")
print(cm)

print("\n--- EN ETKİLİ 5 ÖZELLİK (FEATURE IMPORTANCE) ---")
for ozellik, skor in onemli_ozellikler.items():
    print(f"  {ozellik}: {skor:.4f}")
print("=" * 52)