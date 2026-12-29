# Fetal brain ultrasound demo (research only, not a medical device)

## Run on your computer (Python 3.12 or newer)
    cd fetal_brain_demo
    python -m venv .venv
    .venv\Scripts\activate        # Windows   (Mac/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    streamlit run app.py

Then open http://localhost:8501.

## Files
- app.py: the web page
- pipeline.py: preprocessing, head segmentation, classification, Grad-CAM
- models/: U-Net plus five EfficientNet-B0 fold models

## Check before making it public
- Try raw, unprocessed scans (not taken from the training set).
- Try images that are not fetal heads and confirm they are rejected.
- Dataset licences: both CC BY 4.0, credited in the app.
- Read the warning text on the page and have your guide or supervisor approve it.
