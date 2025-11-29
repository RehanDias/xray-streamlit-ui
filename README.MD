# Chest X-Ray Classification – Streamlit Frontend (UI Demo)

Project ini adalah **frontend prototype** berbasis Streamlit untuk sistem  
**“Second Opinion AI – Chest X-Ray Abnormality Classification”**.  
Repo ini berfungsi sebagai **demo UI/UX**, dan **siap terhubung ke backend atau model AI**.

Frontend ini dirancang agar tim backend dapat dengan mudah melakukan integrasi ke API inference.

---

## ✨ Fitur Utama Frontend

### **1. Upload Citra X-Ray (Multi-Format Support)**

Frontend mendukung beberapa jenis input:

-   JPG / JPEG
-   PNG
-   DICOM (.dcm) — otomatis menggunakan _pydicom_ (jika tersedia)

Setelah upload:

-   Gambar otomatis ditampilkan dalam mode _preview_
-   Ada opsi modifikasi ringan (brightness, contrast, grayscale)

---

### **2. Automatic Preprocessing**

UI mensimulasikan preprocessing seperti:

-   Convert to grayscale (opsi)
-   Normalisasi kontras (opsi)
-   Resize ke ukuran model (1024×1024 px)
-   Auto-enhancement (brightness/contrast)

---

### **3. Analisis / Prediksi**

Saat tombol “Jalankan Analisis AI” ditekan:

-   Frontend menampilkan loading animation (“Menganalisis gambar...”).
-   Menghasilkan output berupa:
    -   Kategori abnormalitas (contoh: Pneumonia, TB Paru, dll.)
    -   Confidence score
    -   Heatmap analisis (jika tersedia)
-   Terhubung ke API backend:

```python
response = requests.post(API_URL, json=payload)
```

---

### **4. Hasil Analisis dalam Bentuk Card Summary**

Hasil prediksi ditampilkan dalam:

-   Card berisi kategori (misal: “Pneumonia”, “Normal”)
-   Persentase confidence
-   Warna indikator (hijau/kuning/merah)
-   Timestamp analisis

---

### **5. Visual Analytics**

Frontend menyediakan:

-   Grafik distribusi probabilitas (Altair Chart)
-   Heatmap analisis (Grad-CAM overlay)

---

### **6. Download Hasil Laporan (PDF)**

Frontend sudah memiliki fitur:

-   **Download Report PDF** → Laporan lengkap dengan hasil analisis, heatmap, dan metadata.

---

### **7. Navigasi Multi-Halaman**

Frontend memiliki beberapa halaman:

-   **Beranda**: Informasi umum dan fitur utama.
-   **Klasifikasi X-Ray**: Upload dan analisis gambar.
-   **Tentang Model AI**: Informasi teknis model.
-   **Panduan & Bantuan**: Cara penggunaan dan FAQ.

---

## 📁 Struktur Project

```
📦 CAPSTONE/
 ┣ 📜 app.py
 ┣ 📜 requirements.txt
 ┗ 📜 README.md
```

---

## ▶️ Cara Menjalankan (Local)

### Install dependencies:

```bash
pip install -r requirements.txt
```

Atau manual:

```bash
pip install streamlit pillow pydicom pandas altair fpdf
```

### Jalankan:

```bash
streamlit run app.py
```

---

## 🔌 Integrasi Backend

UI sudah menyediakan placeholder:

```python
response = requests.post(
    API_URL,
    json=payload,
)
```

Backend cukup mengembalikan JSON seperti:

```json
{
    "predicted_label": "Pneumonia",
    "confidence": 92.5,
    "class_probabilities": {
        "Normal": 5.0,
        "Pneumonia": 92.5,
        "TB Paru": 2.5
    },
    "processing_time_ms": 250,
    "gradcam_image": "base64-encoded-image"
}
```

---

## 📝 Catatan

-   Sistem ini merupakan second opinion tool dan tidak menggantikan diagnosis medis profesional.
-   Semua hasil analisis harus dikonfirmasi oleh dokter spesialis.
-   Pastikan backend API sudah aktif untuk analisis real-time.
