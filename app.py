import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Sayfa Yapılandırması
st.set_page_config(page_title="Tahmin Botu | Hava Durumu", page_icon="🌤️", layout="centered")

# ====================================================================
# Modelleri (.pkl dosyaları) Yükleme (Ön Bellekte Tutarak Hızlandırma)
# ====================================================================
@st.cache_resource
def load_models():
    # Eğitimli şampiyon modelleri içeri alıyoruz
    model = joblib.load('champion_poly_model.pkl')
    scaler = joblib.load('champion_scaler.pkl')
    poly = joblib.load('champion_poly_converter.pkl')
    return model, scaler, poly

try:
    model, scaler, poly = load_models()
except Exception as e:
    st.error("Model dosyaları (pkl) bulunamadı! Lütfen önce 'SummaryOfWeather.py' dosyasını bir kez çalıştırıp modellerin kaydedilmesini sağlayın.")
    st.stop()


# ====================================================================
# ARAYÜZ TASARIMI VE KULLANICI GİRDİLERİ
# ====================================================================

st.title("🌤️ Maksimum Sıcaklık Tahmincisi")
st.markdown("Geçmiş 120,000 istasyon verisiyle eğitilmiş **Polinomsal Yapay Zeka (AI)** hava sıcaklığı tahmin asistanına hoş geldiniz!")
st.divider()

# Yan Yana Sütunlar Tasarımı
col1, col2 = st.columns(2)

with col1:
    min_temp = st.number_input("Bekleyen Minimum Sıcaklık (°C)", value=10.0, step=1.0)
    month = st.selectbox("Hangi Ay?", options=list(range(1, 13)), index=5) # Default 6 (Haziran)
    
with col2:
    precip = st.number_input("Beklenen Yağmur / Çiy Miktarı", value=0.0, step=0.1)
    snowfall = st.number_input("Beklenen Kar Yağışı Miktarı", value=0.0, step=0.1)

station = st.number_input("İstasyon ID Numarası (Örn: 10001, 11801, vb.)", value=10001, step=1)

st.divider()

# ====================================================================
# TAHMİN (PREDICTION) İŞLEMİ VE BUTON
# ====================================================================

if st.button("🌡️ Maksimum Sıcaklığı Tahmin Et!", type="primary"):
    
    # Kullanıcının girdiği verileri bir araya topla (Sırası SummaryOfWeather'daki ile BİREBİR AYNI olmalı)
    # Eğitim sırası: ['MinTemp', 'Precip', 'Snowfall', 'MO', 'STA']
    input_data = pd.DataFrame([[min_temp, precip, snowfall, month, station]], 
                              columns=['MinTemp', 'Precip', 'Snowfall', 'MO', 'STA'])
    
    with st.spinner("Yapay Zeka Geçmiş Hava Olaylarını İnceliyor..."):
        # 1. Ölçeklendirici (Scaler) ile veriyi eğitim setinin tarzına küçült
        scaled_input = scaler.transform(input_data)
        
        # 2. Daha akıllı Polynomial özelliklere dönüştür
        poly_input = poly.transform(scaled_input)
        
        # 3. Şampiyon Linear Regression'a Polynom halini ver ve cevabı al
        prediction = model.predict(poly_input)
        
        son_sicaklik = prediction[0]
        
    st.success(f"🤖 Yapay Zekanın Maksimim Sıcaklık Tahmini: **{son_sicaklik:.2f} °C**")
    
    # Sıcaklığa göre kullanıcı dostu bir mesaj ve emoji sunumu
    if son_sicaklik > 30:
        st.warning("🔥 Tahminler kavurucu sıcaklıkları işaret ediyor!")
    elif son_sicaklik < 5:
        st.info("❄️ Hava çok soğuk geçecek, sıkı ve kalın giyindiğinizden emin olun.")
    else:
        st.balloons()
        st.success("Tadını çıkarın, ne çok soğuk ne çok sıcak bir gün!")

st.markdown("<br><p style='text-align: center; color: gray;'>Bu uygulama, Scikit-Learn Modellerinden faydalanılarak üretilmiştir.</p>", unsafe_allow_html=True)
