import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Klasifikasi Dry Bean", page_icon="🫘", layout="wide")


@st.cache_resource
def muat_model():
    return joblib.load("model_dry_bean.joblib")


b = muat_model()
model, FEATURES, CLASSES = b["model"], b["features"], b["classes"]
ID2NAMA = {c: CLASSES[int(c)] for c in model.classes_}   # kode angka -> nama kelas
LABELS = list(ID2NAMA.values())
stats, m = b["stats"], b["metrics"]

# Nilai awal tiap input = median data
for f in FEATURES:
    st.session_state.setdefault(f"in_{f}", float(stats["median"][f]))


def isi_contoh():
    pilihan = st.session_state["contoh"]
    sumber = stats["median"] if pilihan.startswith("(") else b["class_mean"][pilihan]
    for f in FEATURES:
        st.session_state[f"in_{f}"] = float(sumber[f])


st.title("🫘 Klasifikasi Jenis Kacang Kering (Dry Bean)")
st.caption(f"UAS Big Data dan Machine Learning | Model: {b['nama_model']} {b['params']}")

tab1, tab2, tab3 = st.tabs(["Prediksi 1 Biji", "Prediksi Banyak Data (CSV)", "Info Model"])

# ---------- Tab 1: input manual ----------
with tab1:
    st.selectbox(
        "Isi otomatis dengan contoh (opsional)",
        ["(median seluruh data)"] + CLASSES,
        key="contoh",
        on_change=isi_contoh,
        help="Mengisi semua kolom dengan rata-rata fitur dari kelas yang dipilih.",
    )
    kolom = st.columns(4)
    for i, f in enumerate(FEATURES):
        kolom[i % 4].number_input(f, key=f"in_{f}", format="%.5f")

    if st.button("Prediksi", type="primary"):
        x = pd.DataFrame([[st.session_state[f"in_{f}"] for f in FEATURES]], columns=FEATURES)
        pred = ID2NAMA[model.predict(x)[0]]
        proba = pd.Series(model.predict_proba(x)[0], index=LABELS)
        st.success(f"Prediksi jenis kacang: **{pred}**  (keyakinan {proba.max() * 100:.1f}%)")
        st.bar_chart(proba.sort_values(ascending=False))

# ---------- Tab 2: CSV ----------
with tab2:
    st.write("Unggah file CSV berisi 16 kolom fitur (kolom `Class` boleh ada atau tidak).")
    file = st.file_uploader("Pilih file CSV", type="csv")
    if file is not None:
        data = pd.read_csv(file)
        alias = {c.lower(): c for c in FEATURES}
        alias["aspectratio"] = "AspectRation"
        data = data.rename(columns={c: alias[c.lower()] for c in data.columns if c.lower() in alias})
        hilang = [f for f in FEATURES if f not in data.columns]
        if hilang:
            st.error(f"Kolom berikut tidak ditemukan: {', '.join(hilang)}")
        else:
            hasil = data.copy()
            hasil["Prediksi"] = pd.Series(model.predict(data[FEATURES])).map(ID2NAMA).values
            hasil["Keyakinan (%)"] = (model.predict_proba(data[FEATURES]).max(axis=1) * 100).round(1)
            st.write(f"Jumlah data: {len(hasil)}")
            if "Class" in hasil.columns:
                akurasi = (hasil["Class"] == hasil["Prediksi"]).mean() * 100
                st.info(f"Karena kolom Class tersedia, akurasi pada file ini: {akurasi:.2f}%")
            st.dataframe(hasil, use_container_width=True)
            st.bar_chart(hasil["Prediksi"].value_counts())
            st.download_button("Unduh hasil (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                               "hasil_prediksi.csv", "text/csv")

# ---------- Tab 3: info ----------
with tab3:
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy (data uji)", f"{m['accuracy'] * 100:.2f}%")
    c2.metric("F1 macro (data uji)", f"{m['f1_macro'] * 100:.2f}%")
    c3.metric("Data latih / uji", f"{m['n_train']} / {m['n_test']}")
    st.write("**Kelas yang dikenali:** " + ", ".join(CLASSES))
    st.write("**Fitur yang dipakai:** " + ", ".join(FEATURES))
