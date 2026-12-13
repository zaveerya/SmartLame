import os
import tempfile
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from features import NAMES, extract
from i18n import TEXT, LANGUAGES, HEALTH_REPORTS
from photo import decode, photo_features

st.set_page_config(page_title="Livestock Lameness & Condition Screener", layout="wide")

# =====================================
# SMARTLAME - ANIMAL CARE THEME
# =====================================


st.markdown("""
<style>

/* ===== MAIN WEBSITE ===== */

.stApp {
    background: linear-gradient(135deg, #F3F8EF, #FFFFFF, #EAF4E8);
    color: #263D2C !important;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* ===== FIX ALL TEXT VISIBILITY ===== */

.stApp p,
.stApp label,
.stApp .stMarkdown,
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stWidgetLabel"] {
    color: #294632 !important;
}

h1, h2, h3, h4 {
    color: #174D30 !important;
    font-weight: 750 !important;
}

/* ===== SIDEBAR ===== */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #DDEEDB, #F1F7EC);
    border-right: 1px solid #C9DFC8;
}

/* ===== HERO SECTION ===== */

.hero-box {
    background: linear-gradient(120deg, #12452E, #28734A, #57945B);
    padding: 42px;
    border-radius: 24px;
    color: white !important;
    margin-bottom: 28px;
    box-shadow: 0 10px 30px rgba(25, 75, 43, 0.15);
}

.hero-box h1 {
    color: #FFFFFF !important;
    font-size: 38px !important;
}

.hero-box p {
    color: #F0F8EE !important;
    font-size: 18px;
    line-height: 1.7;
}

/* ===== TABS ===== */

.stTabs [data-baseweb="tab"] {
    color: #245B39 !important;
    font-weight: 700;
    font-size: 15px;
}

.stTabs [aria-selected="true"] {
    color: #14733E !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    background-color: #31834D !important;
}

/* ===== BUTTONS ===== */

.stButton > button {
    background: linear-gradient(120deg, #246B40, #3C9657);
    color: white !important;
    border: none;
    border-radius: 12px;
    padding: 12px 22px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #174D30;
    color: white !important;
    border: none;
}

/* ===== INPUT BOXES ===== */

.stTextInput input {
    background: white !important;
    color: #263D2C !important;
    border: 1px solid #B8D2BA !important;
    border-radius: 10px;
}

/* ===== FILE UPLOAD ===== */

[data-testid="stFileUploader"] {
    background: #FFFFFF !important;
    border: 2px dashed #83B78A;
    border-radius: 16px;
    padding: 16px;
}

[data-testid="stFileUploader"] section {
    background: #F3F8F0;
}

/* ===== SELECT BOX ===== */

[data-baseweb="select"] > div {
    background-color: #FFFFFF;
    color: #24452F;
    border-radius: 10px;
}

/* ===== DATA TABLE ===== */

[data-testid="stDataFrame"] {
    background: white;
    border: 1px solid #D5E7D5;
    border-radius: 12px;
}

/* ===== NOTIFICATION BOXES ===== */

.stAlert {
    border-radius: 12px;
}

/* ===== EXPANDERS ===== */

[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #D5E7D5;
    border-radius: 12px;
}

/* ===== DOWNLOAD BUTTON ===== */

.stDownloadButton button {
    background: #245F3B;
    color: white !important;
    border-radius: 10px;
}

/* ===== REMOVE EXTRA TOP SPACE ===== */

header[data-testid="stHeader"] {
    background: transparent;
}

</style>
""", unsafe_allow_html=True)


selected_language = st.sidebar.selectbox(
    "Select Your Language",
    list(LANGUAGES.keys())
)

lang = LANGUAGES[selected_language]
t = TEXT.get(lang, TEXT["en"])


st.markdown("""
<div class="hero-box">
    <h1>🐄 SmartLame – Animal Care</h1>
    <p>
        Every animal deserves a healthy life.
        Empowering farmers with smart AI-powered
        livestock health screening.
    </p>
</div>
""", unsafe_allow_html=True)

st.caption(t["caption"])


if "herd_log" not in st.session_state:
    st.session_state.herd_log = []

tab_vid, tab_img, tab_log = st.tabs([t["tab_vid"], t["tab_img"], t["tab_log"]])

with tab_vid:
    if not os.path.exists("model.joblib"):
        st.warning("`model.joblib` not found. Run `python train.py CattleLameness/Data` first.")
    else:
        bundle = joblib.load("model.joblib")
        model = bundle["model"]
        classes = bundle.get("classes", ["Normal", "Lame"])
        animal_id = st.text_input("Animal ID / Tag (Video)", value="COW-001")
        vid = st.file_uploader("Upload side-view walking video", type=["mp4", "avi", "mov", "mkv"])
        if vid is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(vid.name)[1]) as tmp:
                tmp.write(vid.read())
                tmp_path = tmp.name
            try:
                feats = extract(tmp_path)
                X_in = np.array([feats], dtype=np.float32)
                pred_idx = int(model.predict(X_in)[0])
                pred_label = classes[pred_idx] if pred_idx < len(classes) else str(pred_idx)
                probs = model.predict_proba(X_in)[0] if hasattr(model, "predict_proba") else None

                
                # Get recommendations in the selected language
                report = HEALTH_REPORTS.get(lang, HEALTH_REPORTS["en"])

                # Display the screening report
                st.divider()
                st.subheader("🐄 Animal Health Report")

                if str(pred_label).strip().lower() in ["healthy", "normal"]:
                    st.success("💚 " + report["healthy_title"])
                    st.write(report["healthy_desc"])

                    st.markdown("### 🌿 Care Recommendations")

                    for tip in report["healthy_tips"]:
                        st.markdown(f"- {tip}")

                else:
                    st.warning("⚠️ " + report["lame_title"])
                    st.write(report["lame_desc"])

                    st.markdown("### 🩺 Recommended Next Steps")

                    for tip in report["lame_tips"]:
                        st.markdown(f"- {tip}")

                st.info("ℹ️ " + report["disclaimer"])

                if probs is not None:
                    prob_df = pd.DataFrame({"Class": classes, "Confidence": np.round(probs, 3)})
                    st.dataframe(prob_df, use_container_width=True, hide_index=True)
                with st.expander("Extracted Biomechanical Motion Features"):
                    st.dataframe(pd.DataFrame({"Feature": NAMES, "Value": np.round(feats, 4)}), hide_index=True)

                if st.button("Log Video Result to Herd Record"):
                    conf = float(np.max(probs)) if probs is not None else 1.0
                    st.session_state.herd_log.append({
                        "Animal ID": animal_id, "Modality": "Video",
                        "File": vid.name, "Prediction": pred_label, "Confidence": round(conf, 3)
                    })
                    st.success("Added to herd record.")
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

with tab_img:
    if not os.path.exists("image_model.joblib"):
        st.warning("`image_model.joblib` not found. Run `python train_images.py DATA` first.")
    else:
        img_bundle = joblib.load("image_model.joblib")
        img_model = img_bundle["model"]
        img_classes = img_bundle.get("classes", ["healthy", "lame"])
        animal_id_img = st.text_input("Animal ID / Tag (Photo)", value="COW-002")
        pic = st.file_uploader("Upload side-view cow photo", type=["jpg", "jpeg", "png", "bmp"])
        if pic is not None:
            raw = pic.read()
            st.image(raw, width=360)
            arr = decode(raw)
            feats = photo_features(arr)
            X_in = np.array([feats], dtype=np.float32)
            pred_idx = int(img_model.predict(X_in)[0])
            pred_label = img_classes[pred_idx] if pred_idx < len(img_classes) else str(pred_idx)
            probs = img_model.predict_proba(X_in)[0] if hasattr(img_model, "predict_proba") else None

            st.subheader(f"Prediction: {pred_label}")
            if probs is not None:
                st.dataframe(pd.DataFrame({"Class": img_classes, "Confidence": np.round(probs, 3)}), hide_index=True)

            if st.button("Log Photo Result to Herd Record"):
                conf = float(np.max(probs)) if probs is not None else 1.0
                st.session_state.herd_log.append({
                    "Animal ID": animal_id_img, "Modality": "Photo",
                    "File": pic.name, "Prediction": pred_label, "Confidence": round(conf, 3)
                })
                st.success("Added to herd record.")

with tab_log:
    if not st.session_state.herd_log:
        st.info("No records logged in this session yet.")
    else:
        df = pd.DataFrame(st.session_state.herd_log)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Download Herd Record CSV", df.to_csv(index=False), "herd_record.csv", "text/csv")
