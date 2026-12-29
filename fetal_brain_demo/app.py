import cv2, numpy as np, pandas as pd, streamlit as st
import pipeline as P

st.set_page_config(page_title="Fetal brain ultrasound demo", page_icon="🧠", layout="wide")
st.title("Fetal brain ultrasound classifier (research demo)")
st.error("**Research demo only. Not a medical device and not a diagnosis.** It was trained on one public dataset "
         "and has not been validated on clinical data. Do not use it to make any decision about a pregnancy. "
         "Talk to a qualified doctor about any scan.")
st.caption("Upload an axial fetal head scan. Remove names, IDs and dates from the image first. "
           "This app does not save uploads. It only knows 12 classes, so other conditions are forced into one of them.")

load = st.cache_resource(show_spinner="Loading models...")(P.load_models)

file = st.file_uploader("Ultrasound image", type=["png", "jpg", "jpeg", "bmp"])
if file:
    img = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        st.warning("That file could not be read as an image."); st.stop()
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if min(img.shape[:2]) < 100:
        st.warning("The image is too small. Use one at least 100 pixels on each side."); st.stop()

    unet, clfs = load()
    with st.spinner("Analysing..."):
        g = P.preprocess(img)
        mask, ok = P.segment(unet, g)
    if not ok:
        st.image(g, caption="Preprocessed upload", width=300)
        st.warning("No clear fetal head was found, so no prediction is given. Try a clearer axial head scan."); st.stop()

    crop = P.crop_head(g, mask)
    probs, votes = P.classify(clfs, crop)
    order = probs.argsort()[::-1]
    top = int(order[0])

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Prediction")
        st.metric(P.NAMES[top], f"{probs[top]:.0%}", help="Average model score, not the chance of having the condition.")
        st.write(f"{votes.count(top)} of 5 models agree.")
        if probs[top] < 0.5 or votes.count(top) < 4:
            st.warning("The models are unsure about this image.")
        table = pd.DataFrame({"Class": [P.NAMES[i] for i in order[:3]], "Score": [f"{probs[i]:.1%}" for i in order[:3]]})
        st.dataframe(table, hide_index=True)
    with right:
        st.subheader("What the model saw")
        a, b = st.columns(2)
        a.image(crop, caption="Segmented head")
        b.image(P.overlay(crop, P.gradcam(clfs, crop, top)), caption="Grad-CAM for the top class")
        st.caption("Red areas influenced the score most. This is not an outline of a defect.")

with st.expander("About the model"):
    st.markdown(
        "- U-Net (EfficientNet-B0) trained on HC18 finds the head.\n"
        "- Five EfficientNet-B0 classifiers, one per cross-validation fold, are averaged.\n"
        "- Single-model 5-fold results: macro-F1 0.946 ± 0.028, balanced accuracy 0.950 ± 0.024. "
        "The five-model average has not been evaluated separately.\n"
        "- Classification data: [Fetal Brain Abnormalities Ultrasound](https://universe.roboflow.com/"
        "hritwik-trivedi-gkgrv/fetal-brain-abnormalities-ultrasound) (Roboflow Universe, CC BY 4.0).\n"
        "- Head segmentation data: [HC18](https://zenodo.org/records/1327317), van den Heuvel et al. (CC BY 4.0).")
