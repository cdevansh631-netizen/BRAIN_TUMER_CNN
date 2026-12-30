<div align="center">
  <img src="assets/brain.svg" alt="NeuroScan brain illustration" width="150">
  <h1>NeuroScan</h1>
  <p><strong>Brain MRI image classification · Streamlit demo</strong></p>
  <p>Explore a four-class MRI image classifier with a simple upload-and-predict workflow.</p>
  <p>
    <a href="https://tumerclassifier.streamlit.app/">
      <img src="https://img.shields.io/badge/OPEN_LIVE_DEMO-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Open the live Streamlit demo">
    </a>
    &nbsp;
    <a href="https://huggingface.co/itsdev8279/cancer">
      <img src="https://img.shields.io/badge/MODEL-Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="View the model on Hugging Face">
    </a>
  </p>
</div>

> [!WARNING]
> **Research and education only.** This application is not a medical device and does not diagnose disease. Model scores are not clinical probabilities. Never use its output to make health or treatment decisions; consult a qualified healthcare professional.

## Explore

| [🚀 Try the live app](https://tumerclassifier.streamlit.app/) | [🤗 View the model](https://huggingface.co/itsdev8279/cancer) | [📓 Open the training notebook](Tumer_Classifier.ipynb) |
|:---:|:---:|:---:|

## What you can do

- Upload and preview a **JPG, JPEG, or PNG** brain MRI image (up to **200 MB**).
- Get a predicted class and a score breakdown across four categories.
- Use the hosted Keras model, downloaded from Hugging Face on the first prediction.
- Run the app locally with an optional local model file.

| Class | Display name |
|---|---|
| `glioma` | Glioma |
| `meningioma` | Meningioma |
| `notumor` | No Tumor |
| `pituitary` | Pituitary Tumor |

## Run it locally

**You'll need:** Python 3.10–3.12 recommended, an internet connection for the initial hosted-model download, and the packages in [`requirements.txt`](requirements.txt).

```bash
git clone https://github.com/cdevansh631-netizen/BRAIN_TUMER_CNN.git
cd BRAIN_TUMER_CNN
python -m venv .venv
```

<details>
<summary><strong>Activate the environment</strong></summary>

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```
</details>

Install the dependencies and start the app:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The app opens locally in your browser. On the first prediction, it downloads `cancer.keras` from [`itsdev8279/cancer`](https://huggingface.co/itsdev8279/cancer) and caches it for future runs.

<details>
<summary><strong>Use a local model instead</strong></summary>

Place `cancer.keras` in the project root, or set `BRAIN_TUMOR_MODEL_PATH` to an existing model file before starting Streamlit.

**Windows PowerShell**

```powershell
$env:BRAIN_TUMOR_MODEL_PATH = "C:\path\to\cancer.keras"
streamlit run app.py
```

**macOS / Linux**

```bash
BRAIN_TUMOR_MODEL_PATH=/path/to/cancer.keras streamlit run app.py
```
</details>

## Behind the prediction

The app matches the preprocessing in [`Tumer_Classifier.ipynb`](Tumer_Classifier.ipynb): images are converted to RGB, resized to **256 × 256**, and normalized to **[0, 1]** before inference. The output scores are the model's raw class scores and are **not calibrated confidence values**.

| Component | Details |
|---|---|
| Model | Keras model, `cancer.keras` |
| Model hosting | [Hugging Face · itsdev8279/cancer](https://huggingface.co/itsdev8279/cancer) |
| Accepted images | `.jpg`, `.jpeg`, `.png` |
| Maximum upload size | **200 MB per file**, set in [`.streamlit/config.toml`](.streamlit/config.toml) |
| Image input | RGB · 256 × 256 · values scaled to [0, 1] |

<details>
<summary><strong>Dataset and attribution</strong></summary>

The training notebook uses the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar, made available under **CC BY 4.0**. Follow the dataset's license and attribution terms when redistributing the data or derivative materials.
</details>

## Project structure

```text
.
├── .streamlit/
│   └── config.toml       # 200 MB upload limit
├── assets/
│   └── brain.svg         # App and README illustration
├── app.py                # Streamlit interface and predictions
├── requirements.txt
├── Tumer_Classifier.ipynb
└── cancer.keras          # Optional local copy; hosted on Hugging Face
```

## Important limitations

- The model can make incorrect predictions, including on images unlike its training data.
- This project does not provide clinical validation or a medical workflow.
- Do not use the app output to diagnose, treat, or make health decisions.
