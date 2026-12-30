from __future__ import annotations

import base64
import os
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
from huggingface_hub.errors import HfHubHTTPError
from PIL import Image, UnidentifiedImageError


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = ROOT_DIR / "cancer.keras"
MODEL_PATH_OVERRIDE = os.environ.get("BRAIN_TUMOR_MODEL_PATH")
MODEL_REPOSITORY = "itsdev8279/cancer"
MODEL_FILENAME = "cancer.keras"
IMAGE_SIZE = (256, 256)
CLASS_NAMES = ("glioma", "meningioma", "notumor", "pituitary")
CLASS_LABELS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary Tumor",
}

st.set_page_config(
    page_title="NeuroScan | MRI Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@600;700;800&display=swap');

    :root {
        color-scheme: light;
        --ink: #101828;
        --muted: #475467;
        --teal: #0f766e;
        --line: #dce5ee;
    }

    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        color: var(--ink) !important;
        font-family: 'DM Sans', sans-serif;
        font-weight: 700 !important;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 90% 5%, rgba(153, 246, 228, .30), transparent 31rem),
            #f5f8fc;
    }

    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] { max-width: 1120px; padding-top: 2.2rem; }
    h1, h2, h3, p, label, span, li, small, [data-testid="stCaptionContainer"] {
        color: var(--ink) !important;
        font-weight: 700 !important;
    }
    h1, h2, h3 { font-family: 'Manrope', sans-serif !important; }
    [data-testid="stMarkdownContainer"] p { line-height: 1.7; }

    .hero {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 2rem;
        padding: 2.7rem 3rem;
        margin: .3rem 0 1.4rem;
        border: 1px solid #dbe8ed;
        border-radius: 28px;
        background: linear-gradient(115deg, #ffffff 0%, #f0fbf9 100%);
        box-shadow: 0 16px 42px rgba(16, 24, 40, .07);
    }
    .hero-copy { max-width: 650px; }
    .eyebrow {
        color: #0f766e !important;
        font-size: .78rem;
        font-weight: 800;
        letter-spacing: .13em;
        text-transform: uppercase;
    }
    .hero h1 {
        margin: .65rem 0 .75rem;
        color: #101828 !important;
        font-size: clamp(2.3rem, 5vw, 3.65rem);
        font-weight: 800 !important;
        letter-spacing: -.055em;
        line-height: 1.08;
    }
    .hero-copy p {
        max-width: 580px;
        margin: 0;
        color: #344054 !important;
        font-size: 1.04rem;
        line-height: 1.75;
    }
    .hero img { width: min(29%, 235px); min-width: 150px; height: auto; }
    .section-heading { margin: 1.4rem 0 .15rem; }
    .subtle { color: #475467 !important; }
    .panel {
        padding: 1.4rem 1.5rem;
        border: 1px solid var(--line);
        border-radius: 20px;
        background: rgba(255, 255, 255, .94);
        box-shadow: 0 8px 25px rgba(16, 24, 40, .045);
    }
    .result-card {
        padding: 1.15rem 1.2rem;
        margin: .65rem 0;
        border: 1px solid #dce5ee;
        border-radius: 15px;
        background: #fff;
    }
    .result-label { font-size: 1.06rem; font-weight: 800; }
    .badge {
        display: inline-block;
        padding: .3rem .65rem;
        border-radius: 999px;
        background: #e8f7f4;
        color: #0f766e !important;
        font-size: .75rem;
        font-weight: 800;
    }
    [data-testid="stFileUploader"] {
        padding: 1rem;
        border: 1.5px dashed #9abbb7;
        border-radius: 16px;
        background: #f8fdfc !important;
        color: #101828 !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        border-radius: 12px;
        background: #f8fdfc !important;
        color: #101828 !important;
    }
    [data-testid="stFileUploader"] *,
    [data-testid="stFileUploaderDropzone"] *,
    [data-testid="stFileUploader"] button,
    [data-testid="stFileUploaderDropzone"] button {
        color: #101828 !important;
        font-weight: 700 !important;
    }
    [data-testid="stFileUploader"] button,
    [data-testid="stFileUploaderDropzone"] button {
        border: 1px solid #a9c9c5 !important;
        background: #e8f7f4 !important;
    }
    [data-testid="stButton"] button {
        min-height: 3rem;
        border: 0;
        border-radius: 12px;
        background: #99f6e4;
        color: #101828 !important;
        font-weight: 800 !important;
        transition: transform .15s ease, background .15s ease;
    }
    [data-testid="stButton"] button:hover { background: #5eead4; transform: translateY(-1px); }
    [data-testid="stProgressBar"] > div > div { background: #0f766e; }
    [data-testid="stAlert"] * { color: #101828 !important; font-weight: 700 !important; }
    .disclaimer {
        padding: 1rem 1.15rem;
        border-left: 4px solid #f2b84b;
        border-radius: 9px;
        background: #fff9e9;
        color: #344054 !important;
        font-weight: 700;
        line-height: 1.65;
    }
    .footer {
        margin-top: 2.3rem;
        padding: 1.3rem 0 1rem;
        border-top: 1px solid #dce5ee;
        color: #475467 !important;
        font-size: .86rem;
        text-align: center;
    }

    @media (max-width: 700px) {
        .hero { padding: 1.7rem; }
        .hero img { width: 28%; min-width: 105px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def resolve_model_path() -> str:
    if MODEL_PATH_OVERRIDE:
        model_path = Path(MODEL_PATH_OVERRIDE).expanduser()
        if not model_path.is_file():
            raise FileNotFoundError(f"Configured model file does not exist: {model_path}")
        return str(model_path)

    if DEFAULT_MODEL_PATH.is_file():
        return str(DEFAULT_MODEL_PATH)

    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=MODEL_REPOSITORY, filename=MODEL_FILENAME)


@st.cache_resource(show_spinner="Loading the MRI classifier…")
def load_classifier(model_path: str):
    from tensorflow.keras.models import load_model

    return load_model(model_path)


def prepare_image(image: Image.Image) -> np.ndarray:
    resized = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    return np.expand_dims(pixels, axis=0)


brain_art_path = ROOT_DIR / "assets" / "brain.svg"
brain_art = base64.b64encode(brain_art_path.read_bytes()).decode("ascii")
st.markdown(
    f"""
    <section class="hero">
      <div class="hero-copy">
        <div class="eyebrow">MRI · AI-assisted screening demo</div>
        <h1>See the scan.<br>Understand the signal.</h1>
        <p>Upload a brain MRI image to explore a four-class image classifier, built for a clear and approachable research demo.</p>
      </div>
      <img src="data:image/svg+xml;base64,{brain_art}" alt="Original illustration of a brain with a scan target">
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-heading"><h2>Analyze an MRI scan</h2></div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="subtle">Choose a JPG, JPEG, or PNG image. Your image is processed in this app session.</p>',
    unsafe_allow_html=True,
)

upload_column, result_column = st.columns([1, 1], gap="large")

with upload_column:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload brain MRI image",
        type=("jpg", "jpeg", "png"),
        help="JPG, JPEG, or PNG. Maximum file size: 200 MB.",
    )
    if uploaded_file is not None:
        try:
            with Image.open(BytesIO(uploaded_file.getvalue())) as opened_image:
                preview_image = opened_image.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as error:
            st.error(f"That file could not be read as an image: {error}")
            preview_image = None

        if preview_image is not None:
            st.image(preview_image, caption="Uploaded MRI image", use_container_width=True)
            analyze = st.button("Analyze image", type="primary", use_container_width=True)
        else:
            analyze = False
    else:
        analyze = False
        st.markdown(
            '<p class="subtle">Your scan preview and prediction will appear here after you choose an image.</p>',
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

with result_column:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### Prediction")
    if uploaded_file is None:
        st.markdown(
            '<p class="subtle">Four possible classes: glioma, meningioma, pituitary tumor, or no tumor.</p>',
            unsafe_allow_html=True,
        )
    elif analyze and preview_image is not None:
        try:
            model_path = resolve_model_path()
            model = load_classifier(model_path)
        except ImportError as error:
            st.error(
                f"A required package is unavailable. Install the packages in requirements.txt. "
                f"Details: {error}"
            )
        except HfHubHTTPError as error:
            st.error(
                f"Could not download `{MODEL_FILENAME}` from Hugging Face "
                f"(`{MODEL_REPOSITORY}`). Check your internet connection or set "
                f"`BRAIN_TUMOR_MODEL_PATH` to a local model file. Details: {error}"
            )
        except (OSError, ValueError) as error:
            st.error(f"The model could not be loaded: {error}")
        else:
            scores = np.asarray(model.predict(prepare_image(preview_image), verbose=0))
            if scores.shape != (1, len(CLASS_NAMES)):
                st.error(
                    f"Expected model output shape (1, {len(CLASS_NAMES)}), "
                    f"but received {scores.shape}."
                )
            elif not np.isfinite(scores).all():
                st.error("The model returned invalid prediction scores.")
            else:
                class_scores = scores[0]
                best_index = int(np.argmax(class_scores))
                best_class = CLASS_NAMES[best_index]
                st.markdown(
                    f'<div class="result-card"><span class="badge">TOP MATCH</span>'
                    f'<p class="result-label">{CLASS_LABELS[best_class]}</p>'
                    f'<p class="subtle">Model score: {class_scores[best_index]:.1%}</p></div>',
                    unsafe_allow_html=True,
                )
                st.markdown("#### Class scores")
                for class_name, score in sorted(
                    zip(CLASS_NAMES, class_scores), key=lambda item: item[1], reverse=True
                ):
                    st.markdown(f"**{CLASS_LABELS[class_name]} · {score:.1%}**")
                    st.progress(float(np.clip(score, 0.0, 1.0)))
    else:
        st.info("Select an image and choose **Analyze image** to see the model output.")
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    """
    <div class="disclaimer">
      Research and education only. This demo is not a medical device and does not provide a diagnosis.
      Model scores are not clinical probabilities. Always consult a qualified healthcare professional
      about medical imaging.
    </div>
    <div class="footer">NeuroScan · Brain MRI image-classification demo</div>
    """,
    unsafe_allow_html=True,
)
