import streamlit as st
import joblib
import pandas as pd
import numpy as np

# ==========================================
# 1. LOAD FILE PENTING
# ==========================================
# Pastikan 4 file ini ada di folder yang sama dengan app.py
model = joblib.load("xgb_fiber_model.pkl")
scaler = joblib.load("scaler.pkl")
le = joblib.load("label_encoder.pkl")
feature_columns = joblib.load("feature_columns (1).pkl")

# ==========================================
# 2. JUDUL & DESKRIPSI
# ==========================================
st.set_page_config(page_title="Fiber Optic Fault Detection", page_icon="📡")

st.title("📡 Fiber Optic Fault Detection")
st.write("Sistem deteksi gangguan kabel fiber optik berbasis Machine Learning (XGBoost).")
st.markdown("---")

# ==========================================
# 3. INPUT USER (SIDEBAR & MAIN)
# ==========================================
st.sidebar.header("Parameter Pengukuran")

# Dictionary untuk menampung input
inputs = {}

# Kelompok 1: Parameter Lingkungan & Alat
with st.sidebar:
    inputs["Temperature (C)"] = st.number_input("Temperature (°C)", value=25.0)
    inputs["Wavelength"] = st.selectbox("Wavelength (nm)", [1310, 1550, 1625])
    inputs["Frekuensi"] = st.number_input("Frekuensi (Hz)", value=1000)
    inputs["Pulse Width (ns)"] = st.number_input("Pulse Width (ns)", value=20)
    inputs["Average Time (s)"] = st.number_input("Average Time (s)", value=30)

# Kelompok 2: Hasil Pengukuran OTDR (Main Panel)
col1, col2 = st.columns(2)

with col1:
    st.subheader("Data Fisik Kabel")
    inputs["Jumlah Lilitan"] = st.number_input("Jumlah Lilitan", min_value=0, value=0)
    inputs["Diameter Lilitan"] = st.number_input("Diameter Lilitan", value=0.0)
    inputs["Distance (km)"] = st.number_input("Distance", value=4.0)
    inputs["Section (km)"] = st.number_input("Section (km)", value=1.0)

with col2:
    st.subheader("Parameter Optis (Loss/dB)")
    inputs["Prx (dBm)"] = st.number_input("Prx (dBm) / Power Receive", value=-15.0)
    inputs["Loss (dB)"] = st.number_input("Loss Event (dB)", value=0.5)
    inputs["Total-L (dB)"] = st.number_input("Total Loss (dB)", value=2.0)
    inputs["Avg-L (dB/km)"] = st.number_input("Average Loss (dB/km)", value=0.3)
    inputs["Return (dB)"] = st.number_input("Return Loss (dB)", value=-40.0)

# ==========================================
# 4. PROSES PREDIKSI
# ==========================================
if st.button("🔍 Deteksi Gangguan"):
    try:
        # A. Buat DataFrame dari input
        df_input = pd.DataFrame([inputs])
        
        # B. Pastikan urutan kolom sesuai dengan saat training
        df_input = df_input[feature_columns]
        
        # C. PENTING: Lakukan Scaling (Standarisasi)
        # Model dilatih dengan data scaled, jadi input juga harus di-scale
        input_scaled = scaler.transform(df_input)
        
        # D. Prediksi
        prediction_index = model.predict(input_scaled)[0]
        prediction_proba = model.predict_proba(input_scaled)[0]
        
        # E. Decode (Ubah angka 0/1/2 jadi Teks "Normal"/"Cut")
        hasil_teks = le.inverse_transform([prediction_index])[0]
        confidence = prediction_proba[prediction_index] * 100
        
        # ==========================================
        # 5. TAMPILKAN HASIL
        # ==========================================
        st.markdown("---")
        st.subheader("Hasil Analisis AI:")
        
        # Logika warna (Opsional, sesuaikan dengan nama kelas Anda)
        if "Normal" in hasil_teks:
            st.success(f"✅ Status: **{hasil_teks}**")
        elif "Cut" in hasil_teks:
            st.error(f"❌ Status: **{hasil_teks}** (Kabel Putus)")
        else: # Bending atau lainnya
            st.warning(f"⚠️ Status: **{hasil_teks}**")
            
        st.info(f"Tingkat Kepercayaan Model: **{confidence:.2f}%**")
        
        # Tampilkan detail probabilitas
        with st.expander("Lihat Detail Probabilitas"):
            probs_df = pd.DataFrame(prediction_proba, index=le.classes_, columns=["Probability"])
            st.bar_chart(probs_df)
            
    except Exception as e:
        st.error(f"Terjadi kesalahan: {e}")
        st.write("Pastikan semua file .pkl sudah ada di folder yang sama.")