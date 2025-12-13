import base64
import streamlit as st
from PIL import ImageOps, Image
import numpy as np

def set_background(image_file):
    """Set adaptive dark/light mode background and UI theme."""
    try:
        with open(image_file, "rb") as f:
            img_data = f.read()
        b64_encoded = base64.b64encode(img_data).decode()

        style = f"""
        <style>

        /* ======================================================
            CSS VARIABLES — THEME COLORS
        ====================================================== */
        :root {{
            --bg-overlay-light: rgba(255,255,255,0.88);
            --bg-overlay-dark: rgba(18,18,18,0.80);

            --card-bg-light: rgba(255,255,255,0.92);
            --card-bg-dark: rgba(28,28,28,0.92);

            --text-light: #1e1e1e;
            --text-dark: #f0f0f0;

            --accent-light: #4caf50;
            --accent-dark: #7dff8a;

            --metric-light: #004aad;
            --metric-dark: #62a3ff;
        }}

        /* ======================================================
           GLOBAL BACKGROUND FIXED
        ====================================================== */
        .stApp {{
            background-image: url(data:image/png;base64,{b64_encoded});
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}

        /* ======================================================
           LIGHT MODE
        ====================================================== */
        @media (prefers-color-scheme: light) {{
            .stApp::before {{
                content: "";
                position: fixed;
                top: 0; left: 0;
                width: 100%; height: 100%;
                background-color: var(--bg-overlay-light);
                z-index: -1;
            }}

            html, body, [class], [data-testid] {{
                color: var(--text-light) !important;
            }}

            /* File uploader */
            [data-testid="stFileUploader"] {{
                background-color: var(--card-bg-light);
                border-radius: 10px;
                padding: 20px;
                border: 2px dashed var(--accent-light);
            }}

            /* Metric text */
            [data-testid="stMetricValue"] {{
                color: var(--metric-light) !important;
            }}

            /* Progress bar */
            .stProgress > div > div > div > div {{
                background-color: var(--accent-light) !important;
            }}

            /* Card (universal container override) */
            [data-testid="stVerticalBlock"] > div {{
                background-color: var(--card-bg-light) !important;
                padding: 14px !important;
                border-radius: 12px !important;
            }}

            /* Buttons */
            .stButton > button {{
                background-color: var(--accent-light);
                color: white !important;
            }}
        }}

        /* ======================================================
           DARK MODE
        ====================================================== */
        @media (prefers-color-scheme: dark) {{
            .stApp::before {{
                content: "";
                position: fixed;
                top: 0; left: 0;
                width: 100%; height: 100%;
                background-color: var(--bg-overlay-dark);
                z-index: -1;
            }}

            html, body, [class], [data-testid] {{
                color: var(--text-dark) !important;
            }}

            /* File uploader */
            [data-testid="stFileUploader"] {{
                background-color: var(--card-bg-dark);
                border-radius: 10px;
                padding: 20px;
                border: 2px dashed var(--accent-dark);
            }}

            /* Metric text */
            [data-testid="stMetricValue"] {{
                color: var(--metric-dark) !important;
            }}

            /* Progress bar */
            .stProgress > div > div > div > div {{
                background-color: var(--accent-dark) !important;
            }}

            /* Cards */
            [data-testid="stVerticalBlock"] > div {{
                background-color: var(--card-bg-dark) !important;
                padding: 14px !important;
                border-radius: 12px !important;
            }}

            /* Buttons */
            .stButton > button {{
                background-color: var(--accent-dark);
                color: black !important;
            }}
        }}

        </style>
        """

        st.markdown(style, unsafe_allow_html=True)

    except FileNotFoundError:
        st.warning("Background image not found.")


def classify(image, model, class_names):
    image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
    image_array = np.asarray(image)
    normalized = (image_array.astype(np.float32) / 127.5) - 1

    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    data[0] = normalized

    prediction = model.predict(data, verbose=0)
    index = np.argmax(prediction[0])
    return class_names[index], float(prediction[0][index])


def get_all_predictions(image, model, class_names):
    image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
    image_array = np.asarray(image)
    normalized = (image_array.astype(np.float32) / 127.5) - 1

    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    data[0] = normalized

    prediction = model.predict(data, verbose=0)
    result = {class_names[i]: float(prediction[0][i]) for i in range(len(class_names))}
    return dict(sorted(result.items(), key=lambda x: x[1], reverse=True))
