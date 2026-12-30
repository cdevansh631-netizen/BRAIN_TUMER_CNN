# NeuroScan — Brain MRI Classifier

A polished Streamlit demo for exploring a convolutional neural network trained to classify brain MRI images into four dataset classes: **glioma**, **meningioma**, **pituitary tumor**, and **no tumor**.

> **Research and education only.** This application is not a medical device and cannot diagnose a condition. Model scores are not clinical probabilities. Consult a qualified healthcare professional about medical imaging.

## Preview

The app includes a custom brain illustration, MRI upload and preview, a predicted class, and per-class model scores. It is designed around the model and preprocessing described in `Tumer_Classifier.ipynb`.

## Requirements

- Python 3.10–3.12 recommended
- Internet access to download the trained model from Hugging Face on first prediction, or a local `cancer.keras` file
- Dependencies listed in [`requirements.txt`](requirements.txt)

The trained `cancer.keras` model is hosted in the public Hugging Face repository [`itsdev8279/cancer`](https://huggingface.co/itsdev8279/cancer). The app downloads it automatically the first time you request a prediction and caches it locally. Model weights are not included in this Git repository.

## Run locally

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
```

On Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install packages and launch Streamlit:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The app automatically downloads `cancer.keras` from Hugging Face when you make your first prediction. To use a local model instead, put `cancer.keras` in the project root next to `app.py`. You can also point to a model stored elsewhere by setting `BRAIN_TUMOR_MODEL_PATH` before launching:

```powershell
$env:BRAIN_TUMOR_MODEL_PATH = "C:\path\to\cancer.keras"
streamlit run app.py
```

```bash
BRAIN_TUMOR_MODEL_PATH=/path/to/cancer.keras streamlit run app.py
```

When using the hosted model, an internet connection is required for the initial download. The app caches the model for later runs. For an offline setup, download `cancer.keras` from the model repository and place it in the project root, or configure `BRAIN_TUMOR_MODEL_PATH`.

## Model and image handling

The app follows the notebook's four-class output order: `glioma`, `meningioma`, `notumor`, `pituitary`. Uploaded images are converted to RGB, resized to **256 × 256**, and scaled to **[0, 1]**, matching the notebook's image size and normalization. The app accepts JPG, JPEG, and PNG images up to **200 MB per file**.

The upload limit is set in [`.streamlit/config.toml`](.streamlit/config.toml).

The displayed scores come directly from the model's output. They should not be interpreted as calibrated confidence or as a medical assessment. Use MRI images similar to the notebook's training data; performance on other image sources is not established here.

## Dataset

The notebook uses the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar, made available under **CC BY 4.0**. Follow the dataset license and attribution terms when redistributing data or derived materials.

## Project files

```text
.
├── app.py
├── assets/
│   └── brain.svg
├── requirements.txt
├── Tumer_Classifier.ipynb
└── cancer.keras        # optional local copy; hosted on Hugging Face
```

## Limitations

- This is an educational image-classification demo, not a clinical tool.
- Predictions depend on the trained model and may be wrong or overconfident.
- The repository does not include model weights, clinical validation, or a medical workflow.
- Do not use app output to make health or treatment decisions.
