# app.py
import streamlit as st
from fuzzy_model import predict_fuzzy_streamlit, interpret_output

st.title("Sistem Penunjang Keputusan Kelayakan Pinjaman Menggunakan Fuzzy Logic")

# --- Input Pengguna ---
pendapatan = st.number_input("Pendapatan Pemohon", min_value=0, max_value=25000, value=9000, step=500)
pinjaman = st.number_input("Jumlah Pinjaman", min_value=0, max_value=700, value=300, step=50)
riwayat = st.selectbox("Riwayat Kredit", options=["Buruk", "Baik"])

# --- Tombol Cek ---
if st.button("🔍 Cek Kelayakan"):
    try:
        score = predict_fuzzy_streamlit(pendapatan, pinjaman, riwayat)
    except Exception as e:
        st.error(f"❌ Terjadi kesalahan dalam perhitungan: {e}")
        st.stop()

    # --- Analisis Alasan (sama format dengan yang kamu pakai) ---
    alasan = []

    if pendapatan < 5000:
        alasan.append("Pendapatan tergolong rendah sehingga kemampuan membayar cicilan dinilai berisiko.")
    elif 5000 <= pendapatan < 12000:
        alasan.append("Pendapatan berada pada kategori menengah, cukup stabil namun perlu keseimbangan dengan jumlah pinjaman.")
    else:
        alasan.append("Pendapatan tergolong tinggi dan menunjukkan kemampuan finansial yang baik untuk menanggung pinjaman.")

    if pinjaman > 500:
        alasan.append("Jumlah pinjaman yang diajukan cukup besar sehingga perlu evaluasi terhadap kemampuan pembayaran.")
    elif 250 <= pinjaman <= 500:
        alasan.append("Jumlah pinjaman berada di tingkat sedang, masih dalam batas wajar namun perlu penilaian lebih lanjut.")
    else:
        alasan.append("Jumlah pinjaman relatif kecil dibanding kemampuan pendapatan, sehingga risiko gagal bayar rendah.")

    if riwayat == "Baik":
        alasan.append("Riwayat kredit tergolong baik dan menjadi nilai positif dalam penilaian kelayakan.")
    else:
        alasan.append("Riwayat kredit kurang baik, hal ini menurunkan tingkat kepercayaan dalam penilaian pinjaman.")

    # Interpretasi final menggunakan fungsi interpret_output (sama seperti Colab)
    keputusan = interpret_output(score)

    st.subheader("📋 Hasil Penilaian")
    st.write(f"**Persentase Kelayakan Pinjaman:** {round(score, 2)}%")
    st.write(f"**Keputusan:** {keputusan}")
    st.write(f"**Alasan:** {' '.join(alasan)}")
