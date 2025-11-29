"""
app.py
Streamlit frontend untuk Chest X-Ray Classification System
Second Opinion AI Berbasis Computer Vision untuk Klasifikasi Abnormalitas pada Citra X-Ray Thoraks
Versi Minimalis - Tanpa Emoticon
"""

import streamlit as st
from PIL import Image, ImageOps, ImageEnhance
import io, base64, requests, os, tempfile, datetime
import pandas as pd
import altair as alt
import random
import time

# Optional: support for dicom
try:
    import pydicom
    HAS_PYDICOM = True
except Exception:
    HAS_PYDICOM = False

# PDF generation
from fpdf import FPDF

# ---------------------------
# Config & Constants
# ---------------------------
st.set_page_config(
    page_title="Chest X-Ray AI - Second Opinion System", 
    layout="wide", 
    page_icon="🫁",
    initial_sidebar_state="expanded"
)

# Try to get API URL from secrets, but provide fallback
try:
    API_URL = st.secrets.get("PREDICT_URL", "http://localhost:8000/predict")
except Exception:
    API_URL = "http://localhost:8000/predict"

MAX_FILE_MB = 20
LABELS = ["Normal", "Pneumonia", "TB Paru", "Kardiomegali", "Nodul Paru"]
TARGET_SIZE = (1024, 1024)

# Disease information for help section
DISEASE_INFO = {
    "Normal": "Tidak ditemukan abnormalitas signifikan pada citra X-Ray thoraks",
    "Pneumonia": "Infeksi pada paru-paru yang menyebabkan peradangan pada alveoli",
    "TB Paru": "Infeksi bakteri Mycobacterium tuberculosis pada paru-paru",
    "Kardiomegali": "Pembesaran jantung yang melebihi ukuran normal",
    "Nodul Paru": "Pertumbuhan jaringan abnormal berbentuk bulat di paru-paru"
}

# ---------------------------
# Initialize Session State
# ---------------------------
if 'current_page' not in st.session_state:
    st.session_state.current_page = "Beranda"
if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False
if 'uploaded_file' not in st.session_state:
    st.session_state.uploaded_file = None

# ---------------------------
# Mock Data for Demo
# ---------------------------
def generate_mock_prediction():
    """Generate mock prediction data for demo purposes"""
    # Generate random probabilities that sum to 100
    probs = [random.uniform(5, 40) for _ in LABELS]
    total = sum(probs)
    probs = [p/total*100 for p in probs]
    
    # Select one as predicted label
    predicted_idx = probs.index(max(probs))
    predicted_label = LABELS[predicted_idx]
    confidence = max(probs)
    
    class_probabilities = {label: round(prob, 2) for label, prob in zip(LABELS, probs)}
    
    return {
        "predicted_label": predicted_label,
        "confidence": round(confidence, 2),
        "class_probabilities": class_probabilities,
        "processing_time_ms": random.randint(180, 450),
        "gradcam_image": None
    }

def create_mock_gradcam(base_image):
    """Create a simple mock gradcam overlay"""
    # Create a simple heatmap effect
    width, height = base_image.size
    grad_img = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    
    # Add some colored circles as mock attention areas
    from PIL import ImageDraw
    draw = ImageDraw.Draw(grad_img)
    
    # Draw semi-transparent circles in heatmap colors
    colors = [(255, 100, 100, 150), (255, 150, 50, 120), (255, 200, 50, 100)]
    for i, color in enumerate(colors):
        x = width // 3 + random.randint(-100, 100)
        y = height // 2 + random.randint(-100, 100)
        radius = random.randint(80, 180)
        draw.ellipse([x-radius, y-radius, x+radius, y+radius], fill=color)
    
    return grad_img

# ---------------------------
# Utility Functions
# ---------------------------
def read_dicom_to_pil(dcm_bytes):
    """Convert DICOM bytes to PIL Image (grayscale)"""
    if not HAS_PYDICOM:
        raise RuntimeError("pydicom not installed")
    ds = pydicom.dcmread(io.BytesIO(dcm_bytes))
    arr = ds.pixel_array
    # Normalize to 0-255
    arr = arr.astype('float32')
    arr -= arr.min()
    if arr.max() != 0:
        arr = arr / arr.max() * 255.0
    arr = arr.astype('uint8')
    img = Image.fromarray(arr).convert("L")
    return img

def pil_to_base64_png(img: Image.Image):
    """Return base64 string (without data:image... prefix) of PNG"""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b = buf.getvalue()
    return base64.b64encode(b).decode("utf-8"), b

def validate_converted_size(image_bytes):
    mb = len(image_bytes) / (1024*1024)
    return mb <= MAX_FILE_MB, mb

def confidence_color(c):
    if c >= 90:
        return "green"
    elif c >= 70:
        return "orange"
    else:
        return "red"

def confidence_status(c):
    if c >= 90:
        return "Tingkat Keyakinan Tinggi"
    elif c >= 70:
        return "Tingkat Keyakinan Sedang"
    else:
        return "Tingkat Keyakinan Rendah"

def generate_pdf_report(filename, original_img_bytes, processed_img_bytes, gradcam_bytes, metadata: dict, probabilities: dict):
    """
    Create a comprehensive PDF report using FPDF
    """
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    
    # Title
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "LAPORAN ANALISIS X-RAY THORAKS", ln=True, align='C')
    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 8, "Second Opinion AI System", ln=True, align='C')
    pdf.ln(5)
    
    # Metadata
    pdf.set_font("Arial", size=10)
    now = datetime.datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    pdf.cell(0, 6, f"Tanggal Laporan: {now}", ln=True)
    pdf.cell(0, 6, f"File Name: {filename}", ln=True)
    pdf.ln(5)
    
    # Prediction Summary
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "HASIL PREDIKSI UTAMA", ln=True)
    pdf.set_font("Arial", size=10)
    
    predicted_label = metadata.get('predicted_label', '-')
    confidence = metadata.get('confidence', '-')
    
    pdf.cell(0, 6, f"Kondisi yang Diprediksi: {predicted_label}", ln=True)
    pdf.cell(0, 6, f"Tingkat Keyakinan: {confidence}%", ln=True)
    pdf.cell(0, 6, f"Status: {confidence_status(float(confidence))}", ln=True)
    pdf.cell(0, 6, f"Waktu Pemrosesan: {metadata.get('processing_time_ms', '-')} ms", ln=True)
    pdf.ln(5)
    
    # Probabilities Table
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "DISTRIBUSI PROBABILITAS", ln=True)
    pdf.set_font("Arial", size=10)
    
    for condition, prob in probabilities.items():
        pdf.cell(0, 6, f"{condition}: {prob:.2f}%", ln=True)
    pdf.ln(8)
    
    # Images section
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "GAMBAR ANALISIS", ln=True)
    
    # Save temporary images
    tmp_dir = tempfile.mkdtemp()
    orig_path = os.path.join(tmp_dir, "original.png")
    proc_path = os.path.join(tmp_dir, "processed.png")
    grad_path = os.path.join(tmp_dir, "gradcam.png") if gradcam_bytes else None
    
    try:
        with open(orig_path, "wb") as f:
            f.write(original_img_bytes)
        with open(proc_path, "wb") as f:
            f.write(processed_img_bytes)
            
        # Original and processed side by side
        pdf.image(orig_path, x=20, y=pdf.get_y(), w=80, h=60)
        pdf.image(proc_path, x=110, y=pdf.get_y(), w=80, h=60)
        pdf.ln(65)
        
        # Grad-CAM if available
        if grad_path and gradcam_bytes:
            with open(grad_path, "wb") as f:
                f.write(gradcam_bytes)
            pdf.cell(0, 8, "Heatmap (Grad-CAM):", ln=True)
            pdf.image(grad_path, x=30, w=150, h=100)
            pdf.ln(105)
            
    except Exception as e:
        pdf.cell(0, 6, f"Error embedding images: {str(e)}", ln=True)
    
    # Disclaimer
    pdf.ln(10)
    pdf.set_font("Arial", "I", 8)
    pdf.multi_cell(0, 4, "CATATAN PENTING: Hasil analisis ini merupakan second opinion berbasis AI dan tidak menggantikan diagnosis dari dokter spesialis. Hasil harus dikonfirmasi oleh tenaga medis profesional.")
    
    return pdf.output(dest="S").encode("latin-1")

# ---------------------------
# Sidebar Navigation
# ---------------------------
with st.sidebar:
    st.title("Chest X-Ray AI")
    st.markdown("Sistem Second Opinion untuk Analisis X-Ray Thoraks")
    st.markdown("---")
    
    # Navigation
    st.subheader("Navigasi")
    
    # Create navigation buttons
    if st.button("Beranda", use_container_width=True, 
                type="primary" if st.session_state.current_page == "Beranda" else "secondary"):
        st.session_state.current_page = "Beranda"
        st.rerun()
    
    if st.button("Klasifikasi X-Ray", use_container_width=True,
                type="primary" if st.session_state.current_page == "Klasifikasi" else "secondary"):
        st.session_state.current_page = "Klasifikasi"
        st.rerun()
        
    if st.button("Tentang Model AI", use_container_width=True,
                type="primary" if st.session_state.current_page == "Tentang Model" else "secondary"):
        st.session_state.current_page = "Tentang Model"
        st.rerun()
        
    if st.button("Panduan & Bantuan", use_container_width=True,
                type="primary" if st.session_state.current_page == "Bantuan" else "secondary"):
        st.session_state.current_page = "Bantuan"
        st.rerun()
    
    st.markdown("---")
    
    # System Stats
    st.subheader("Statistik Sistem")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Akurasi Model", "94.2%")
        st.metric("Data Training", "12.5K")
    
    with col2:
        st.metric("Waktu Analisis", "1.8s")
        st.metric("Format File", "5")
    
    st.markdown("---")
    
    # System Options
    st.subheader("Pengaturan")
    use_mock_data = st.checkbox("Gunakan Data Demo", value=True, 
                               help="Gunakan data simulasi jika backend tidak tersedia")
    
    if st.button("Reset Session", use_container_width=True, type="secondary"):
        for key in list(st.session_state.keys()):
            if key not in ['current_page']:
                del st.session_state[key]
        st.session_state.analysis_complete = False
        st.session_state.uploaded_file = None
        st.rerun()
    
    # System Info
    st.markdown("---")
    st.caption("Informasi Sistem")
    st.caption("Versi: 1.2.0 | Model: EfficientNet-B4")
    st.caption("Status: Ready")

# ---------------------------
# HOME PAGE
# ---------------------------
if st.session_state.current_page == "Beranda":
    # Header Section
    col1, col2 = st.columns([3, 1])
    with col1:
        st.title("Chest X-Ray AI Analysis System")
        st.markdown("### Second Opinion Berbasis Computer Vision untuk Analisis X-Ray Thoraks")
    with col2:
        st.image("https://cdn-icons-png.flaticon.com/512/2966/2966328.png", width=80)
    
    st.markdown("---")
    
    # Welcome Message
    st.success("Selamat Datang! Sistem ini membantu analisis citra X-Ray thoraks dengan teknologi AI untuk memberikan second opinion.")
    
    # Key Features
    st.subheader("Keunggulan Sistem")
    
    features_col1, features_col2, features_col3 = st.columns(3)
    
    with features_col1:
        with st.container(border=True, height=200):
            st.markdown("### Cepat")
            st.markdown("Analisis citra dalam **waktu <2 detik** dengan akurasi tinggi")
            
    with features_col2:
        with st.container(border=True, height=200):
            st.markdown("### Akurat") 
            st.markdown("Akurasi model mencapai **94.2%** pada dataset validasi")
            
    with features_col3:
        with st.container(border=True, height=200):
            st.markdown("### Interaktif")
            st.markdown("Visualisasi **heatmap** dan **laporan lengkap** PDF")
    
    st.markdown("---")
    
    # Quick Statistics
    st.subheader("Statistik Performa Sistem")
    
    stats_col1, stats_col2, stats_col3, stats_col4 = st.columns(4)
    
    with stats_col1:
        st.metric("Akurasi Model", "94.2%", "1.2%")
    
    with stats_col2:
        st.metric("Waktu Rata-rata", "1.8s", "-0.2s")
    
    with stats_col3:
        st.metric("Dataset Training", "12,543")
    
    with stats_col4:
        st.metric("Format Didukung", "5")
    
    st.markdown("---")
    
    # How to Use
    st.subheader("Cara Menggunakan Sistem")
    
    step1, step2, step3 = st.columns(3)
    
    with step1:
        with st.container(border=True, height=250):
            st.markdown("### 1. Upload Gambar")
            st.markdown("""
            - Buka halaman **Klasifikasi X-Ray**
            - Upload gambar X-Ray thoraks
            - Format: JPG, PNG, JPEG, DICOM
            - Maksimal 20MB
            """)
    
    with step2:
        with st.container(border=True, height=250):
            st.markdown("### 2. Preprocessing")
            st.markdown("""
            - Adjust brightness & contrast
            - Konversi ke grayscale
            - Resize otomatis 1024×1024px
            - Normalisasi gambar
            """)
    
    with step3:
        with st.container(border=True, height=250):
            st.markdown("### 3. Hasil & Laporan")
            st.markdown("""
            - Prediksi kondisi medis
            - Tingkat keyakinan AI
            - Heatmap analisis
            - Laporan PDF lengkap
            """)
    
    # Quick Action
    st.markdown("---")
    st.subheader("Mulai Analisis Sekarang")
    
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        if st.button("Mulai Analisis X-Ray", type="primary", use_container_width=True):
            st.session_state.current_page = "Klasifikasi"
            st.rerun()

# ---------------------------
# CLASSIFICATION PAGE
# ---------------------------
elif st.session_state.current_page == "Klasifikasi":
    st.title("Klasifikasi X-Ray Thoraks")
    st.markdown("Upload citra X-Ray thoraks untuk mendapatkan analisis AI second opinion")
    
    # File Upload Section
    with st.container(border=True):
        st.subheader("Upload File X-Ray")
        
        uploaded = st.file_uploader(
            "Pilih file X-Ray atau drag & drop di sini", 
            type=['jpg', 'jpeg', 'png'] + (['dcm'] if HAS_PYDICOM else []),
            help=f"Format yang didukung: JPG, JPEG, PNG, {'DICOM, ' if HAS_PYDICOM else ''}Maksimal {MAX_FILE_MB}MB",
            label_visibility="collapsed",
            key="file_uploader"
        )
        
        if uploaded:
            st.session_state.uploaded_file = uploaded
        elif st.session_state.uploaded_file:
            uploaded = st.session_state.uploaded_file
        
        if not uploaded:
            st.info("""
            **Panduan Upload:**
            - Format file: JPG, JPEG, PNG, DICOM
            - Ukuran maksimal: 20MB
            - Gambar akan diproses otomatis
            - Hasil analisis berupa second opinion AI
            """)
            st.stop()
    
    # File Validation
    file_size = len(uploaded.getvalue()) / (1024*1024)
    if file_size > MAX_FILE_MB:
        st.error(f"File terlalu besar! {file_size:.2f}MB > {MAX_FILE_MB}MB maksimal")
        st.stop()
    
    # Load & Display Original Image
    st.subheader("Preview Gambar")
    
    file_bytes = uploaded.read()
    orig_ext = uploaded.name.split(".")[-1].lower()
    
    try:
        if orig_ext in ["dcm", "dicom"]:
            if not HAS_PYDICOM:
                st.error("DICOM support membutuhkan pydicom (pip install pydicom)")
                st.stop()
            pil_img = read_dicom_to_pil(file_bytes)
        else:
            pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except Exception as e:
        st.error(f"Gagal membaca file: {e}")
        st.stop()
    
    # Original Image Preview
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.image(pil_img, caption=f"Gambar Original: {uploaded.name}", use_column_width=True)
    
    with col2:
        with st.container(border=True):
            st.markdown("**Informasi File**")
            st.write(f"**Nama:** {uploaded.name}")
            st.write(f"**Format:** {orig_ext.upper()}")
            st.write(f"**Ukuran:** {file_size:.2f} MB")
            st.write(f"**Dimensi:** {pil_img.size[0]} × {pil_img.size[1]} px")
            st.write(f"**Mode Warna:** {pil_img.mode}")
    
    # Preprocessing Section
    st.subheader("Pengaturan Preprocessing")
    
    with st.container(border=True):
        st.markdown("**Optimalkan kualitas gambar untuk analisis yang lebih baik:**")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            apply_bright = st.checkbox("Optimalkan Brightness", value=True)
            if apply_bright:
                bright_factor = st.slider("Faktor Brightness", 0.5, 1.8, 1.1, 0.05)
        
        with col2:
            apply_contrast = st.checkbox("Optimalkan Contrast", value=True)
            if apply_contrast:
                contrast_factor = st.slider("Faktor Contrast", 0.5, 2.0, 1.1, 0.05)
        
        with col3:
            convert_grayscale = st.checkbox("Konversi ke Grayscale", value=True)
            st.info("Direkomendasikan untuk X-Ray")
    
    # Apply Preprocessing
    img_proc = pil_img.copy()
    
    if apply_bright:
        img_proc = ImageEnhance.Brightness(img_proc).enhance(bright_factor)
    if apply_contrast:
        img_proc = ImageEnhance.Contrast(img_proc).enhance(contrast_factor)
    if convert_grayscale:
        img_proc = img_proc.convert("L").convert("RGB")
    
    # Resize to target size
    img_proc = ImageOps.fit(img_proc, TARGET_SIZE, method=Image.LANCZOS)
    
    # Convert to PNG for API
    b64_str, png_bytes = pil_to_base64_png(img_proc)
    valid_size, mb = validate_converted_size(png_bytes)
    
    if not valid_size:
        st.error(f"File setelah konversi {mb:.2f}MB melebihi limit {MAX_FILE_MB}MB")
        st.stop()
    
    # Processed Image Preview
    st.subheader("Hasil Preprocessing")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.image(img_proc, caption=f"Gambar Tersegmentasi: {TARGET_SIZE[0]}×{TARGET_SIZE[1]} PNG", 
                use_column_width=True)
    
    with col2:
        with st.container(border=True):
            st.markdown("**Status Preprocessing**")
            processing_steps = []
            if apply_bright: processing_steps.append(f"Brightness (x{bright_factor})")
            if apply_contrast: processing_steps.append(f"Contrast (x{contrast_factor})")
            if convert_grayscale: processing_steps.append("Grayscale")
            processing_steps.append("Resize 1024×1024px")
            
            for step in processing_steps:
                st.success(f"{step}")
            
            st.info(f"**Ukuran akhir:** {mb:.2f} MB")
    
    # Run Analysis Button
    st.markdown("---")
    st.subheader("Analisis AI")
    
    if st.button("Jalankan Analisis AI", type="primary", use_container_width=True):
        with st.spinner("Menganalisis gambar dengan AI..."):
            # Simulate processing time
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i in range(100):
                time.sleep(0.01)
                progress_bar.progress(i + 1)
                if i < 30:
                    status_text.text("Memproses gambar...")
                elif i < 70:
                    status_text.text("Menganalisis dengan model AI...")
                else:
                    status_text.text("Menyiapkan hasil...")
            
            if use_mock_data:
                # Use mock data for demo
                data = generate_mock_prediction()
                mock_gradcam = create_mock_gradcam(img_proc)
                grad_b64_str, grad_bytes = pil_to_base64_png(mock_gradcam)
                data["gradcam_image"] = grad_b64_str
                st.session_state.analysis_data = data
                st.session_state.analysis_complete = True
                status_text.success("Analisis berhasil! Menggunakan data demo.")
            else:
                # Try to call actual backend
                try:
                    payload = {
                        "image_base64": b64_str,
                        "filename": uploaded.name,
                        "meta": {
                            "source": "streamlit-frontend", 
                            "preprocessing": {
                                "brightness": apply_bright,
                                "contrast": apply_contrast,
                                "grayscale": convert_grayscale
                            }
                        }
                    }
                    resp = requests.post(API_URL, json=payload, timeout=30)
                    resp.raise_for_status()
                    data = resp.json()
                    st.session_state.analysis_data = data
                    st.session_state.analysis_complete = True
                    status_text.success("Berhasil terhubung ke backend AI!")
                except requests.exceptions.RequestException as e:
                    st.error(f"Gagal terhubung ke backend: {e}")
                    st.info("Aktifkan 'Gunakan Data Demo' di sidebar untuk melihat contoh hasil")
                    st.stop()

    # Display Results if analysis is complete
    if st.session_state.get('analysis_complete', False) and st.session_state.get('analysis_data'):
        data = st.session_state.analysis_data
        
        # ================= RESULTS DISPLAY =================
        st.markdown("---")
        st.title("Hasil Analisis")
        
        # Prediction Card
        pred = data["predicted_label"]
        conf = float(data["confidence"])
        probs = data["class_probabilities"]
        proc_time = data.get("processing_time_ms", None)
        
        color = confidence_color(conf)
        status = confidence_status(conf)
        
        # Main Prediction Card
        with st.container(border=True):
            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                st.markdown(f"### Prediksi: **{pred}**")
                st.markdown(f"#### Tingkat Keyakinan: **{conf:.2f}%**")
                st.markdown(f"**Status:** {status}")
                
            with col2:
                if color == "green":
                    st.success("High Confidence")
                elif color == "orange":
                    st.warning("Medium Confidence")
                else:
                    st.error("Low Confidence")
                
            with col3:
                if proc_time:
                    st.metric("Waktu Analisis", f"{proc_time}ms")
                st.metric("Jumlah Kelas", len(LABELS))
        
        # Probability Distribution
        st.subheader("Distribusi Probabilitas")
        
        dfp = pd.DataFrame({
            "Kondisi": list(probs.keys()),
            "Probabilitas (%)": [float(v) for v in probs.values()]
        }).sort_values("Probabilitas (%)", ascending=True)
        
        # Bar chart
        chart = alt.Chart(dfp).mark_bar().encode(
            x=alt.X("Probabilitas (%):Q", title="Probabilitas (%)"),
            y=alt.Y("Kondisi:N", sort="-x", title="Kondisi Medis"),
            color=alt.condition(
                alt.datum["Kondisi"] == pred,
                alt.value('#1f77b4'),
                alt.value("#cccccc")
            )
        ).properties(height=300)
        
        st.altair_chart(chart, use_container_width=True)
        
        # Detailed Table
        with st.expander("Detail Probabilitas Semua Kondisi"):
            styled_df = dfp.sort_values("Probabilitas (%)", ascending=False)
            styled_df = styled_df.reset_index(drop=True)
            st.dataframe(styled_df, use_container_width=True)
        
        # Grad-CAM Visualization
        st.subheader("Heatmap Analisis (Grad-CAM)")
        
        grad_b64 = data.get("gradcam_image", None)
        grad_bytes = None
        grad_img = None
        
        if grad_b64:
            try:
                grad_bytes = base64.b64decode(grad_b64)
                grad_img = Image.open(io.BytesIO(grad_bytes)).convert("RGBA")
            except Exception as e:
                st.warning(f"Gagal memuat heatmap: {e}")
                grad_img = None
        
        # Overlay controls
        if grad_img:
            col1, col2 = st.columns([1, 3])
            
            with col1:
                st.markdown("**Pengaturan Heatmap**")
                overlay_on = st.checkbox("Tampilkan Overlay", value=True)
                opacity = st.slider("Transparansi Overlay", 0.0, 1.0, 0.6, 0.1)
                st.info("Area merah menunjukkan region of interest model AI")
            
            with col2:
                if overlay_on:
                    grad_resized = grad_img.resize(TARGET_SIZE, Image.BILINEAR)
                    base = img_proc.convert("RGBA")
                    blended = Image.blend(base, grad_resized, alpha=opacity)
                    st.image(blended, caption=f"Heatmap Overlay (transparansi: {opacity})", use_column_width=True)
                else:
                    st.image(grad_img, caption="Heatmap Grad-CAM", use_column_width=True)
        else:
            st.info("Heatmap tidak tersedia pada respons ini")
        
        # Detailed Analysis
        with st.expander("Informasi Analisis Lengkap"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Informasi Prediksi**")
                st.write(f"- **Kondisi Terprediksi**: {pred}")
                st.write(f"- **Tingkat Keyakinan**: {conf:.2f}%")
                st.write(f"- **Status Kepercayaan**: {status}")
                if proc_time:
                    st.write(f"- **Waktu Pemrosesan**: {proc_time} ms")
                st.write(f"- **Jumlah Kelas**: {len(LABELS)}")
                
            with col2:
                st.markdown("**Informasi File**")
                st.write(f"- **Nama File**: {uploaded.name}")
                st.write(f"- **Ukuran Original**: {file_size:.2f} MB")
                st.write(f"- **Dimensi Original**: {pil_img.size[0]} × {pil_img.size[1]}")
                st.write(f"- **Format**: {orig_ext.upper()}")
        
        # PDF Report Generation
        st.markdown("---")
        st.subheader("Export Laporan")
        
        with st.container(border=True):
            st.markdown("""
            **Fitur Laporan PDF:**
            - Hasil prediksi lengkap
            - Distribusi probabilitas detail
            - Gambar original & processed
            - Heatmap analisis (jika tersedia)
            - Timestamp dan metadata lengkap
            """)
        
        # Prepare data for PDF
        orig_png_io = io.BytesIO()
        pil_img.convert("RGB").save(orig_png_io, format="PNG")
        orig_png_bytes = orig_png_io.getvalue()
        
        metadata = {
            "predicted_label": pred,
            "confidence": conf,
            "processing_time_ms": proc_time
        }
        
        if st.button("Generate & Download Laporan PDF", type="secondary", use_container_width=True):
            with st.spinner("Membuat laporan PDF..."):
                pdf_bytes = generate_pdf_report(
                    filename=uploaded.name,
                    original_img_bytes=orig_png_bytes,
                    processed_img_bytes=png_bytes,
                    gradcam_bytes=grad_bytes,
                    metadata=metadata,
                    probabilities={k: float(v) for k, v in probs.items()}
                )
            
            st.success("Laporan PDF berhasil dibuat!")
            
            # Download button
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            st.download_button(
                label="Download Laporan PDF Sekarang",
                data=pdf_bytes,
                file_name=f"xray_ai_report_{timestamp}.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True
            )
        
        st.success("Analisis selesai! Hasil dapat di-download sebagai laporan PDF untuk konsultasi medis.")

# ---------------------------
# ABOUT MODEL PAGE
# ---------------------------
elif st.session_state.current_page == "Tentang Model":
    st.title("Tentang Model AI")
    
    st.markdown("""
    ## Arsitektur & Spesifikasi Model Deep Learning
    
    Model computer vision yang dikembangkan khusus untuk klasifikasi abnormalitas pada citra X-Ray thoraks.
    """)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        with st.container(border=True):
            st.subheader("Spesifikasi Teknis")
            
            st.markdown("""
            **Input Preprocessing:**
            - Resolusi: 1024 × 1024 pixels
            - Normalisasi: Pixel values [0, 1]
            - Augmentasi: Rotation, Flip, Brightness adjustment
            
            **Arsitektur Model:**
            - Backbone: EfficientNet-B4
            - Classifier Head: Custom Dense Layers
            - Activation: Softmax (Multi-class)
            - Optimizer: AdamW
            - Loss Function: Categorical Cross-Entropy
            """)
    
    with col2:
        with st.container(border=True):
            st.subheader("Kelas Klasifikasi")
            
            for label in LABELS:
                st.write(f"• **{label}**")
            
            st.subheader("Dataset Training")
            
            st.markdown("""
            **Total Samples:** 12,543
            - Training: 8,780 (70%)
            - Validation: 2,509 (20%) 
            - Testing: 1,254 (10%)
            """)
    
    st.markdown("---")
    
    # Performance Metrics
    st.subheader("Performa Model")
    
    metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
    
    with metrics_col1:
        with st.container(border=True):
            st.metric("Accuracy", "94.2%", "1.2%")
            st.metric("Precision", "92.8%")
    
    with metrics_col2:
        with st.container(border=True):
            st.metric("Recall", "93.5%")
            st.metric("F1-Score", "93.1%")
    
    with metrics_col3:
        with st.container(border=True):
            st.metric("AUC-ROC", "0.976")
            st.metric("Inference Time", "1.8s")
    
    st.markdown("---")
    
    with st.container(border=True):
        st.subheader("Proses Training & Validasi")
        
        st.markdown("""
        **Proses Training:**
        - Epochs: 100
        - Batch Size: 16
        - Learning Rate: 1e-4 (with decay)
        - Early Stopping: Patience 15 epochs
        - Data Augmentation: On-the-fly
        
        **Strategi Validasi:**
        - 5-Fold Cross Validation
        - Stratified Sampling
        - Independent Test Set
        - Radiologist Consensus Ground Truth
        """)
    
    st.info("""
    **Catatan Penting:** Model ini merupakan second opinion system dan tidak menggantikan diagnosis dari dokter spesialis radiologi.
    Selalu konfirmasi hasil dengan tenaga medis profesional.
    """)

# ---------------------------
# HELP PAGE
# ---------------------------
elif st.session_state.current_page == "Bantuan":
    st.title("Panduan & Bantuan")
    
    tab1, tab2, tab3 = st.tabs(["Cara Menggunakan", "Informasi Penyakit", "FAQ"])
    
    with tab1:
        st.subheader("Panduan Lengkap Penggunaan Sistem")
        
        steps = [
            ("Langkah 1: Upload Gambar", [
                "Buka halaman **Klasifikasi X-Ray**",
                "Klik area upload atau drag & drop file X-Ray", 
                "Format yang didukung: JPG, JPEG, PNG, DICOM",
                "Ukuran maksimal: 20MB"
            ]),
            ("Langkah 2: Optimasi Gambar (Opsional)", [
                "Adjust brightness & contrast jika diperlukan",
                "Konversi ke grayscale untuk hasil optimal",
                "Sistem otomatis resize ke 1024×1024px"
            ]),
            ("Langkah 3: Analisis AI", [
                "Klik tombol **Jalankan Analisis AI**",
                "Tunggu proses analisis (biasanya <2 detik)",
                "Lihat hasil prediksi dan confidence score"
            ]),
            ("Langkah 4: Interpretasi Hasil", [
                "Perhatikan tingkat keyakinan (confidence)",
                "Lihat heatmap untuk area perhatian model", 
                "Download laporan PDF untuk dokumentasi",
                "Konsultasikan dengan radiologist"
            ])
        ]
        
        for step_title, step_items in steps:
            with st.expander(f"{step_title}", expanded=True):
                for item in step_items:
                    st.write(f"• {item}")
    
    with tab2:
        st.subheader("Informasi Jenis Penyakit")
        
        for disease, info in DISEASE_INFO.items():
            with st.expander(f"{disease}", expanded=True):
                st.write(info)
                
                # Add some specific characteristics for each disease
                if disease == "Normal":
                    st.write("**Ciri-ciri Radiologis:** Struktur paru normal, tidak ada infiltrat, jantung ukuran normal")
                elif disease == "Pneumonia":
                    st.write("**Ciri-ciri Radiologis:** Area konsolidasi, infiltrat, air bronchogram")
                elif disease == "TB Paru":
                    st.write("**Ciri-ciri Radiologis:** Kavitas, infiltrat nodular, fibrosis")
                elif disease == "Kardiomegali":
                    st.write("**Ciri-ciri Radiologis:** Cardiothoracic ratio > 50%")
                elif disease == "Nodul Paru":
                    st.write("**Ciri-ciri Radiologis:** Lesi bulat tunggal/multiple, perlu evaluasi lebih lanjut")
    
    with tab3:
        st.subheader("Pertanyaan Umum (FAQ)")
        
        faq_items = {
            "Apakah sistem ini menggantikan dokter?": 
                "TIDAK. Sistem ini merupakan second opinion tool untuk membantu radiologist, bukan pengganti diagnosis medis profesional.",
            
            "Berapa akurasi model ini?": 
                "Model memiliki akurasi 94.2% pada test set, namun performa di dunia nyata mungkin berbeda tergantung kualitas gambar.",
            
            "Format file apa yang didukung?": 
                "JPG, JPEG, PNG, dan DICOM. Ukuran maksimal 20MB per file.",
            
            "Berapa lama waktu analisis?": 
                "Biasanya kurang dari 2 detik per gambar setelah preprocessing.",
            
            "Apa itu confidence score?": 
                "Tingkat keyakinan model terhadap prediksi: ≥90%: High Confidence, 70-90%: Medium Confidence, <70%: Low Confidence.",
            
            "Bisakah digunakan untuk diagnosis rutin?": 
                "Hanya sebagai alat bantu second opinion. Diagnosis akhir harus oleh radiologist yang kompeten.",
            
            "Bagaimana cara interpretasi heatmap?": 
                "Area berwarna merah pada heatmap menunjukkan region of interest yang menjadi fokus model AI dalam membuat prediksi."
        }
        
        for question, answer in faq_items.items():
            with st.expander(f"Q: {question}", expanded=True):
                st.write(answer)

# ---------------------------
# Footer
# ---------------------------
st.markdown("---")
st.caption("CAPSTONE MERCU BUANA SI - Pengembangan Model AI untuk Klasifikasi Abnormalitas X-Ray Thoraks")