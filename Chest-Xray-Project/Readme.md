# Chest X-Ray AI: Disease Detection, Localization & Explainability

An AI system that looks at a chest X-ray, predicts which thoracic diseases may be present, and highlights the regions of the image that influenced each prediction.

> **Research prototype. Not intended for clinical diagnosis or treatment.**

---

## What it does

Upload a chest X-ray and the system returns:

| Disease          | Probability |
| ---------------- | ----------: |
| Cardiomegaly     |         86% |
| Pleural Effusion |         74% |
| Pneumonia        |         21% |
| Pneumothorax     |          8% |

...plus a **Grad-CAM++ heatmap** showing where the model found evidence for a selected disease.

### Core solution
- **Multi-label classification:** several diseases can be predicted for a single X-ray (sigmoid outputs, not softmax)
- **Model comparison:** ResNet-50 (baseline) vs DenseNet-121 (main model)
- **Class imbalance study:** BCE vs Weighted BCE vs Focal Loss
- **Explainability:** Grad-CAM++ heatmaps per disease
- **Localization evaluation:** heatmap regions compared with radiologist bounding boxes using IoU
- **Demo app:** Streamlit web app (upload, predict, explain)

### Extended solution
- **Doctor view:** full technical output (probabilities, heatmap, confidence)
- **Patient view:** the same result in plain language, with a clear "consult your doctor" disclaimer

---

## Why this project

1. **Multiple diseases at once.** A single X-ray often shows more than one abnormality, so single-label classification is unrealistic.
2. **Rare diseases get ignored.** Imbalanced data biases models toward common classes. We compare loss functions to study this.
3. **AI should show its evidence.** A probability alone isn't enough; clinicians want to know *where* the model is looking.

---

## System pipeline

```text
Chest X-ray
    |
    v
Preprocessing
    |
    v
DenseNet-121 / ResNet-50
    |
    v
Multi-label disease scores
    |
    +------------------+
    |                  |
    v                  v
Predictions        Grad-CAM++
    |                  |
    |                  v
    |              Heatmap
    |                  |
    +--------+---------+
             v
         Streamlit
             |
             v
     Results + Heatmap

Evaluation: Grad-CAM++ region + radiologist box --> IoU
```

---

## Dataset

**VinDr-CXR**: 18,000 chest X-rays with radiologist-annotated findings and bounding boxes.
Download from PhysioNet: https://www.physionet.org/content/vindr-cxr/

The dataset is large and credentialed, so it is **not** included in this repo. Place it under `data/raw/` locally.

---

## Tech stack

| Area | Tools |
| --- | --- |
| Language | Python |
| Deep learning | PyTorch, Torchvision |
| Models | ResNet-50 (baseline), DenseNet-121 (main) |
| Data | Pandas, NumPy, Pillow, OpenCV, pydicom, Albumentations |
| Loss functions | BCE, Weighted BCE, Focal Loss |
| Explainability | Grad-CAM / Grad-CAM++ |
| Localization eval | IoU (`torchvision.ops.box_iou`) |
| Metrics | Scikit-learn, TorchMetrics (AUROC, AUPRC, F1, sensitivity, specificity) |
| Tracking | MLflow |
| Demo app | Streamlit |
| Training | Google Colab (GPU) |
| Collaboration | Git, GitHub |

---

## Repository structure

```text
chest-xray-ai/
├── data/
│   ├── raw/                 # VinDr-CXR (gitignored)
│   ├── processed/           # gitignored
│   └── splits/              # train.csv, val.csv, test.csv
├── src/
│   ├── data/                # preprocessing, augmentation
│   ├── models/              # ResNet-50, DenseNet-121, load_model()
│   ├── training/            # train loop, loss functions
│   ├── evaluation/          # metrics, MLflow logging
│   ├── explainability/      # Grad-CAM++ (generate_heatmap)
│   ├── localization/        # IoU analysis
│   └── app/                 # Streamlit app (Doctor / Patient views)
├── checkpoints/             # trained .pth files (gitignored)
├── notebooks/               # exploratory notebooks
├── results/                 # metrics_summary.csv, iou_results.csv, figures/
├── docs/                    # problem statement, paper draft
├── configs/                 # config.yaml (shared), paths.yaml (local, gitignored)
├── tests/
├── requirements.txt
├── Makefile
└── README.md
```

---

## Team and responsibilities

| Student | Focus | Delivers |
| --- | --- | --- |
| **Student 1** | Data, model training, evaluation | Checkpoints, splits, `metrics_summary.csv` |
| **Student 2** | Grad-CAM++, localization (IoU), Streamlit app, Doctor/Patient views | `generate_heatmap()`, `iou_results.csv`, working app |
| **Student 3** | Research paper and PPT | Paper, slides, documentation |

**Shared contracts** (don't change signatures without telling the other person):
- `src/models/densenet.py::load_model(checkpoint_path, device)`: Student 1 provides, Student 2 calls
- `src/explainability/gradcam.py::generate_heatmap(image, model, target_class)`: Student 2 provides
- `data/splits/*.csv` column names: Student 1 sets, Student 2 reads

---

## Getting started

```bash
git clone https://github.com/<your-username>/chest-xray-ai.git
cd chest-xray-ai

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp configs/paths.example.yaml configs/paths.yaml   # then edit with your local paths
```

### Common commands

```bash
make train        # train a model
make evaluate     # compute metrics
make app          # launch the Streamlit demo
make test         # run tests
make mlflow-ui    # view experiment tracking
```

Or run the app directly:

```bash
streamlit run src/app/streamlit_app.py
```

---

## Evaluation

| Metric | Used for |
| --- | --- |
| AUROC | Separation of positive vs negative cases across thresholds |
| AUPRC | Performance when positives are uncommon |
| F1-score | Precision/recall balance at a chosen threshold |
| Sensitivity / Specificity | True-positive and true-negative rates |
| IoU | Overlap between Grad-CAM++ regions and radiologist boxes |

### Results

_To be filled in once experiments finish._

| Model | Loss | AUROC | AUPRC | F1 |
| --- | --- | --- | --- | --- |
| ResNet-50 | BCE | - | - | - |
| DenseNet-121 | BCE | - | - | - |
| DenseNet-121 | Weighted BCE | - | - | - |
| DenseNet-121 | Focal Loss | - | - | - |

---

## Git workflow

- `main`: always working and demo-ready; no direct commits
- `dev`: integration branch
- `feature/<name>`: one branch per task

```bash
git checkout dev && git pull
git checkout -b feature/your-task
# work, commit
git push -u origin feature/your-task   # open a PR into dev
```

Merge `dev` into `main` weekly, once the pipeline runs end to end.

---

## Limitations

- Trained and evaluated on a public research dataset only; no external or clinical validation
- Grad-CAM++ heatmaps show what the model's activations focus on, not proof that its reasoning is medically correct
- Class imbalance and dataset bias may affect rare-disease performance
- The Patient view is for understanding only and is not a diagnosis

## Future work

- Supervised localization with YOLO / Faster R-CNN
- External dataset validation
- Calibration and uncertainty estimation
- Clinical validation studies and regulatory pathway research

---

## References

- VinDr-CXR: https://www.physionet.org/content/vindr-cxr/ (paper: arXiv 2012.15029)
- Grad-CAM++: https://arxiv.org/abs/1710.11063
- Grad-CAM: arXiv 1610.02391
- DenseNet: arXiv 1608.06993
- ResNet: arXiv 1512.03385
- Focal Loss: arXiv 1708.02002
- pytorch-grad-cam: https://github.com/jacobgil/pytorch-grad-cam

---

## Disclaimer

This project is a research prototype for automated analysis and explainability. It is **not** a medical device and must not be used for clinical diagnosis or treatment decisions. Always consult a qualified doctor.
