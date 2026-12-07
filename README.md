# CropCare AI

**AI-Based Crop Disease Detection and Crop Identification**

Python Programming and Applications — Course Project  
III Semester B.Tech. Robotics & AI, School of ECE  
REVA University

## Project team

| Name | SRN | GitHub username |
|---|---|---|
| Leela Prasad K.R. | R25EV019 | [leelaprasadkr](https://github.com/leelaprasadkr) |
| Nisha Amashi | R25EV030 | [Nisha-Amashi](https://github.com/Nisha-Amashi) |
| Shayan Shareef | R25EV048 | [Shayanshareef-dev](https://github.com/Shayanshareef-dev) |
| Shreyas R Kamath | R25EV050 | [Shreyaskamath1921](https://github.com/Shreyaskamath1921) |

### Team charter

- **Goal:** Deliver a runnable Python course project that screens leaf images, explains model results, and lets users review their session history.
- **Contributions:** Leela established the repository and original app. Nisha contributed input validation. Shayan contributed the observation classes and file persistence. Shreyas contributed analytics, documentation, persistence follow-ups, and release preparation.
- **Workflow:** Link work to GitHub issues, use feature branches and pull requests, record actual test results and peer feedback, and preserve individual commit authorship.
- **AI use:** Codex assisted with analytics, optimizer experiments, persistence follow-ups, testing, and documentation. See the linked pull requests and their commit messages for attribution. Individual reviews and viva explanations are the responsibility of each team member.

## What this project does

CropCare AI is a Python course project that analyses leaf photographs from nine crops and predicts one of 33 crop-health classes. The Streamlit app accepts an image, runs crop screening and MobileNetV2 classification, and displays the predicted condition, confidence, top alternatives and session history. The M1 console exercise remains available through `main.py`.

## Main features

- Upload a crop-leaf image through a Streamlit web interface.
- Use a trained TensorFlow/Keras model to classify supported leaf categories.
- Display the predicted class through the application.
- Keep model files and their class-name mapping in the repository.
- Review recent analyses in the session history and explore them in the analytics panel.
- Filter activity by predicted crop and label source, then download the filtered data as CSV.
- Download a private JSON history backup and restore it in a later session. Backups exclude uploaded images.

## Technologies used

- **Python and Streamlit** — application logic, interactive inputs, results and the analytics dashboard. The Python source embeds HTML and CSS for visual styling. Streamlit supplies the browser frontend, so there is no separate frontend application.
- **TensorFlow / Keras** — loading and running trained classification models.
- **NumPy** — numerical operations and mean model confidence.
- **Pandas** — analytics tables, filters, grouped counts and CSV export.
- **Pillow** — image handling.
- **Matplotlib** — crop activity chart grouped by label source.

## Datasets and data sources

The project used two public leaf-image sources during model development.

| Dataset | Images |
| --- | --- |
| [PlantVillage on GitHub](https://github.com/spMohanty/PlantVillage-Dataset) | Labelled healthy and diseased leaves, mainly photographed under controlled conditions |
| [Cropped PlantDoc on GitHub](https://github.com/pratikkayal/PlantDoc-Dataset) | Cropped leaf images from more varied real-world settings |

The report lists **32,428 training images**. The full datasets and original split manifests are external to this repository.

## Repository structure

```text
CropCare---AI/
├── main.py                   # M1 Unit 1 console program
├── app_redesigned.py
├── app.py                    # Main bilingual English/Kannada Streamlit application
├── app_redesigned23.py       # Previous redesigned version
├── history_analytics.py       # Session data, filters and summaries
├── history_charts.py          # Matplotlib chart
├── history_dashboard.py       # Streamlit analytics controls
├── history_records.py         # Observation classes and JSON backup and restore
├── validation.py              # Upload validation and custom exceptions
├── train_cropcare.py          # Optional MobileNetV2 training experiments
├── training_optimizers.py     # Eight Keras optimizer options
├── tests/                     # Analytics and Streamlit checks
├── requirements.txt
├── requirements-dev.txt       # App dependencies plus pytest
├── run_cropcare.bat          # Windows launcher (expects a local venv/)
├── models/
│   ├── best_cropcare_model.keras
│   ├── class_names.json
│   └── crop_validator.keras
├── expanded_training_output/
│   ├── class_names.json
│   └── cropcare_33class.keras
├── expanded_training_output_v2/
│   ├── class_names.json
│   └── cropcare_33class_best.keras
├── .devcontainer/
└── .gitignore
```

The repository also contains additional development and training assets. The folder listing above highlights the main application, dependency file and model locations.

## How to run it

### 1. Clone the repository

```bash
git clone https://github.com/leelaprasadkr/CropCare---AI.git
cd CropCare---AI
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```bat
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

TensorFlow installation can depend on your operating system, Python version and hardware. Use a TensorFlow-supported Python environment if installation fails.

### 4. Run the M1 console program

The M1 program is a separate Python console milestone. It records crop-health observations and provides simple rule-based risk guidance using only Unit 1 constructs.

```bash
python main.py
```

### 5. Start the Streamlit application

Run the latest bilingual English/Kannada application:

```bash
streamlit run app.py
```

The language selector is in the sidebar. The app loads the 33-class disease model and class labels from `expanded_training_output_v2/`, and the crop-image validator from `models/`. The optional hero photograph at `assets/hero.jpg` is not required; the app generates its own illustration when that file is absent.

### 6. Run in GitHub Codespaces

Open the repository in Codespaces. The development container installs the dependencies and starts the bilingual app on port 8501.

### 7. Deploy on Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
2. Choose **Create app** → **Yup, I have an app**.
3. Select repository `leelaprasadkr/CropCare---AI`, branch `main`, and entrypoint `app.py`.
4. In **Advanced settings**, select Python **3.12**, then deploy.
5. After the first deployment, future commits to `main` are automatically redeployed by Community Cloud.

Streamlit will print a local URL (usually `http://localhost:8501`) to open in your browser.

**Windows launcher:** after creating the local `venv` and installing the dependencies into it, you can also double-click `run_cropcare.bat`. The batch file specifically looks for `venv\Scripts\python.exe` and starts the bilingual `app.py`.

## Explore session analytics

1. Upload a supported leaf photograph and run an analysis.
2. Select **Analytics** in the sidebar or scroll past **Prediction history**.
3. Filter by **Predicted crop** or **Label source**. The crop comes from the model prediction. A manually selected demo label is counted separately from an AI label.
4. Check **Mean AI confidence** and its sample count. This is an average of valid scores from model-labelled records, not a measurement of correctness or disease severity.
5. Open **View chart data** to read the plotted counts in a table. Select **Download filtered CSV** to save the displayed subset. The export includes analysis metadata and omits thumbnails and uploaded images.

The analytics panel reads the current Streamlit session. Use **Clear History** to reset the existing timeline and analytics together. The new controls and explanations follow the language selector. Chart legends and model data labels are in English.

### Screenshots

The screenshots show the running app after two analyses of a synthetic test image: one model label and one manual demo selection. The scores illustrate the interface and do not measure model accuracy.

![English session analytics with filters, metrics, a stacked chart and CSV download](docs/screenshots/session-analytics.png)

[View the Kannada interface](docs/screenshots/session-analytics-kannada.png)

## Run the checks

From the repository root with the virtual environment active:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The suite covers upload validation, history backup and restore, analytics, Streamlit session state and optimizer smoke tests. See the [release checklist](docs/release-checklist.md) for the deployed-app checks.

## Models and class labels

| Role | Checkpoint | Input | Output |
| --- | --- | --- | --- |
| Active classifier | `expanded_training_output_v2/cropcare_33class_best.keras` | 160 × 160 RGB | 33 scores using the adjacent `class_names.json` |
| Active crop screening | `models/crop_validator.keras` | 160 × 160 RGB | One screening score |
| Earlier classifier | `models/best_cropcare_model.keras` | 224 × 224 RGB | Eight classes |

The report and slides describe ImageNet transfer learning and fine-tuning the last 30 MobileNetV2 layers. The documented baseline used Adam, batch size 32, an initial learning rate of `0.001` and a fine-tuning rate of `0.00001`. The active V2 classifier's saved configuration records Adam at approximately `0.000003`. The app pins TensorFlow 2.18.0 for deployment. The report lists TensorFlow 2.21 for model development.

**Why 160 × 160?** It matches the deployed models and processes 25,600 pixels per image. At 224 × 224, that rises to 50,176 pixels, about 1.96 times as many. Higher resolution can retain finer leaf detail at greater compute and memory cost. Trying it requires a compatible model and measured results on the same split. [Keras MobileNetV2 documentation](https://keras.io/api/applications/mobilenet/mobilenet_models/)

For the eight optimizer options and evaluation procedure, see [Training experiments](docs/training.md).

## Project milestones

- [x] **M0 — Repository setup:** project repository and initial application assets are present.
- [x] **M1 — Working console program:** `main.py` records crop-health observations, applies transparent rule-based risk guidance, stores entries in a list of dictionaries, and prints a formatted report. It uses only Unit 1 constructs and contains no functions, classes or imports.
- [x] **README team table:** names, SRNs and GitHub usernames added; verify all handles with the team before submission.
- [x] **M3 — Reliability and persistent records:** upload validation, record subclasses and JSON backup and restore are merged into `main`.
- [x] **M4 — Analytics:** bilingual session analytics, charting and filtered CSV are merged into `main`.
- [ ] **Assessment evidence:** record genuine teammate feedback and complete the individual portfolio and profile requirements.
- [ ] **Team contribution:** every group member must make at least one meaningful commit under their own GitHub account.
- [ ] **Submission check:** push all required files and verify that the repository is visible on GitHub.

## Course assignment note

The course assignment asks the **group repository** to contain the team charter, project description and milestone checklist in this README, along with the M1 console program as `main.py`. The M1 program is a separate course deliverable; the Streamlit application in this repository does not by itself replace that required console program. The console program gives rule-based field-observation guidance only; it does not load or execute the CropCare AI image-classification model.

## Disclaimer

CropCare AI is an academic prototype. Model predictions may be incorrect, especially for images, crops or disease classes not represented in the training data. Confirm important crop-health decisions with a qualified agricultural professional.

---

**Project:** CropCare AI  
**Course:** Python Programming and Applications  
**Institution:** REVA University, School of ECE
