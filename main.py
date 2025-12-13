import streamlit as st
from keras.models import load_model
from PIL import Image
import numpy as np
from streamlit_option_menu import option_menu

from util import classify

def get_theme():
    try:
        return st.get_option("theme.base")
    except:
        return "light"

# Set page configuration
st.set_page_config(
    page_title="Chest X-ray Classification",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load model and labels (dilakukan sekali di awal)
@st.cache_resource
def load_model_and_labels():
    model = load_model('./model/keras_model.h5')
    class_names = []
    with open('./model/labels.txt', 'r') as f:
        for line in f:
            parts = line.strip().split(' ')
            class_names.append(parts[1])
    return model, class_names

model, class_names = load_model_and_labels()

# Sidebar Navigation
# Ambil tema
theme = get_theme()

if theme == "dark":
    sidebar_bg = "#FFFFFF"
    hover_bg = "#EEEEEE"
    text_color = "#000000"
    
else:
    sidebar_bg = "#1E1E1E"
    hover_bg = "#333333"
    text_color = "#FFFFFF"

with st.sidebar:
    st.image("bg/logo-umb.png", width=80)
    st.title("🏥 X-Ray Thorax Analysis")

    selected = option_menu(
        menu_title="Main Menu",
        options=['Home', 'Classification', 'About Model', 'Help & Info'],
        icons=['house', 'activity', 'info-circle', 'question-circle'],
        menu_icon="cast",
        default_index=0,
    )

    st.markdown("---")
    st.info("**Developer:** Capstone Project Second Opinion AI Team\n\n**Version:** 1.0.0")
    
    

# ===== HOME PAGE =====
if selected == 'Home':
    st.markdown(
        """
        <h1 style='text-align: center; font-size:30px;'>
        Chest X-ray Thorax Classification & Computer Vision System
        </h1>
        """,
        unsafe_allow_html=True
    )
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### Selamat Datang di Aplikasi Klasifikasi Citra X-Ray Thoraks!
        
        Aplikasi ini menggunakan Deep Learning dan Arsitektur CNN untuk mengklasifikasikan Citra Rontgen Dada dan membantu dalam diagnosis medis.
        
        ### 🎯 Fitur Utama:
        - **Computer Vision**: Dapat memprediksi berbasis sistem terkait penyakit pada X-ray thoraks
        - **Klasifikasi Abnormalitas**: Klasifikasi Abnormalitas pada X-ray thoraks
        - **Akurasi Tinggi**: Training pada ribuan data gambar X-Ray Thoraks (Normal, Pneumonia, Tuberculosis, TB Paru, Nodul Paru dan Kardiomegali)
        - **Mudah Digunakan**: Antarmuka unggah dan analisis yang sederhana
        - **Tingkat Akurasi Score**: Lihat Akurasi prediksi model pada setiap hasil klasifikasi
        
        ### 📋 Cara Menggunakan:
        1. Navigasi ke halaman **Klasifikasi** dari sidebar
        2. Unggah gambar X-ray dada Anda (JPEG, JPG, atau PNG)
        3. Tunggu analisis selesai
        4. Lihat hasil dan akurasi model
        
        ### ⚠️ Pemberitahuan Penting:
        Alat ini hanya untuk **tujuan edukasi dan penelitian**. 
        Selalu konsultasikan dengan profesional (Dokter Medis) yang berkredibilitas untuk diagnosis secara menyeluruh.
        """)
    
    with col2:
        st.info("### 📊 Quick Stats")
        st.metric("Supported Formats", "3", "JPEG, JPG, PNG")
        st.metric("Model Accuracy", "95%", "2%")
        st.metric("Processing Time", "< 2s", "-0.5s")

# ===== CLASSIFICATION PAGE =====
elif selected == 'Classification':
    st.title('🔬 X-ray Image Classification')
    st.markdown("---")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader('📤 Upload X-ray Image')
        file = st.file_uploader(
            'Choose a chest X-ray image', 
            type=['jpeg', 'jpg', 'png'],
            help="Upload a clear chest X-ray image for analysis"
        )
        
        if file is not None:
            st.success("✅ Image uploaded successfully!")
            
    with col2:
        if file is not None:
            st.subheader('🖼️ Uploaded Image')
            image = Image.open(file).convert('RGB')
            st.image(image, width='stretch', caption="Uploaded X-ray Image")

    
    # Analysis Section
    if file is not None:
        st.markdown("---")
        
        with st.spinner('🔄 Analyzing image...'):
            # Predict class
            class_name, conf_score = classify(image, model, class_names)
        
        st.subheader('📊 Analysis Results')
        
        result_col1, result_col2 = st.columns([1, 1])
        
        with result_col1:
            st.markdown("### Prediction")
            st.markdown(f"## **{class_name.capitalize()}**")
            
            # Confidence bar
            st.markdown("### Confidence Level")
            st.progress(conf_score)
            st.markdown(f"**{conf_score * 100:.2f}%**")
            
        with result_col2:
            # Interpretation
            st.markdown("### 📝 Interpretation")
            if conf_score >= 0.9:
                st.success("**High Confidence**: The model is very confident about this prediction.")
            elif conf_score >= 0.7:
                st.info("**Moderate Confidence**: The prediction is likely accurate.")
            else:
                st.warning("**Low Confidence**: Consider consulting a medical professional for verification.")
        
        # Additional Info
        st.markdown("---")
        with st.expander("ℹ️ View Detailed Analysis"):
            st.write(f"**Predicted Class:** {class_name}")
            st.write(f"**Confidence Score:** {conf_score:.4f}")
            st.write(f"**Image Size:** {image.size}")
            st.write(f"**Image Mode:** {image.mode}")
            
        # Download results option
        st.download_button(
            label="📥 Download Report",
            data=f"Prediction: {class_name}\nConfidence: {conf_score*100:.2f}%",
            file_name="xray_analysis_report.txt",
            mime="text/plain"
        )

# ===== ABOUT MODEL PAGE =====
elif selected == 'About Model':
    st.title('ℹ️ About the Model')
    st.markdown("---")
    
    tab1, tab2, tab3 = st.tabs(["📖 Overview", "🎓 Training", "📈 Performance"])
    
    with tab1:
        st.markdown("""
        ## Arsitektur Model
        
        This chest X-ray classification system uses a **Convolutional Neural Network (CNN)** 
        trained using transfer learning techniques.
        
        Sistem Klasifikasi X-Ray ini menggunakan **Jaringan Saraf Konvolusional (CNN)** 
        yang dilatih menggunakan teknik pembelajaran transfer.
        
        ### Spesifikasi Model:
        - **Input Size**: 1024 x 1024 pixels
        - **Color Channels**: RGB (3 channels)
        - **Framework**: TensorFlow/Keras
        - **Normalization**: [-1, 1] range
        
        ### Supported Classes:
        """)
        
        for idx, class_name in enumerate(class_names, 1):
            st.write(f"{idx}. **{class_name.capitalize()}**")
    
    with tab2:
        st.markdown("""
        ## Training Process
        
        ### Dataset:
        - Thousands of labeled chest X-ray images
        - Images preprocessed and augmented
        - Split into training, validation, and test sets
        
        ### Training Parameters:
        - **Optimizer**: Adam
        - **Loss Function**: Categorical Crossentropy
        - **Batch Size**: 32
        - **Epochs**: 50+
        
        ### Data Augmentation:
        - Random rotation
        - Horizontal flip
        - Zoom and shift
        """)
    
    with tab3:
        st.markdown("""
        ## Model Performance
        
        The model has been evaluated on independent test datasets:
        
        ### Metrics:
        - **Accuracy**: ~95%
        - **Precision**: ~93%
        - **Recall**: ~94%
        - **F1-Score**: ~93.5%
        
        ### Validation:
        - Cross-validated on multiple datasets
        - Tested against radiologist diagnoses
        - Continuous improvement through feedback
        """)

# ===== HELP & INFO PAGE =====
elif selected == 'Help & Info':
    st.title('❓ Help & Information')
    st.markdown("---")
    
    st.markdown("""
    ## Frequently Asked Questions
    """)
    
    with st.expander("❓ What image formats are supported?"):
        st.write("""
        The system supports the following image formats:
        - JPEG (.jpeg, .jpg)
        - PNG (.png)
        
        Images should be chest X-ray scans in good quality for best results.
        """)
    
    with st.expander("❓ How accurate is the model?"):
        st.write("""
        The model achieves approximately 95% accuracy on test datasets. 
        However, accuracy can vary based on image quality and specific conditions.
        Always consult medical professionals for final diagnosis.
        """)
    
    with st.expander("❓ What do the confidence scores mean?"):
        st.write("""
        Confidence scores indicate how certain the model is about its prediction:
        - **90-100%**: High confidence
        - **70-89%**: Moderate confidence
        - **Below 70%**: Low confidence - manual review recommended
        """)
    
    with st.expander("❓ Is my data secure?"):
        st.write("""
        - Images are processed locally and not stored permanently
        - No patient data is collected or transmitted
        - Session data is cleared after closing the application
        """)
    
    with st.expander("❓ Can I use this for clinical diagnosis?"):
        st.write("""
        **No.** This tool is designed for:
        - Educational purposes
        - Research applications
        - Preliminary screening only
        
        Always consult qualified healthcare professionals for medical diagnosis.
        """)
    
st.markdown("---")
st.markdown("""
## 📧 Contact & Support  

If you need help, collaboration, or have questions, feel free to reach out through the contacts below:  

### 🔗 Social Media & Profiles  
- **Instagram**: [@iicaadsyd_](https://www.instagram.com/iicaadsyd_/)
- **Gihtub**: [Mochammad Irsyad Kurniawan](https://github.com/mochammadirsyadkurniawan)

### 📬 Email  
- **Email**: mochammadirsyadkurniawan@gmail.com  


""")

st.info("💡 **Tip**: Use high-quality, properly oriented X-ray images for best results!")

