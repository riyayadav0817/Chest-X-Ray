# Model Performance

## 1. Model Overview

The Chest X-Ray AI Screening system uses a **DenseNet121** deep learning model for multi-label classification of chest X-ray images.

The model is trained to identify 14 different chest conditions from the NIH ChestX-ray14 dataset.

### Model Configuration

| Parameter         | Value                           |
| ----------------- | ------------------------------- |
| Architecture      | DenseNet121                     |
| Task              | Multi-label classification      |
| Number of classes | 14                              |
| Input image size  | 224 × 224                       |
| Loss function     | BCEWithLogitsLoss               |
| Optimizer         | Adam                            |
| Learning rate     | 0.0001                          |
| Best epoch        | 5                               |
| Model parameters  | ~7 million trainable parameters |
| Model file size   | ~27.16 MB                       |

---

## 2. Dataset

The model was trained using the **NIH ChestX-ray14** dataset.

The dataset contains chest X-ray images annotated with 14 disease/condition labels.

### Conditions

1. Atelectasis
2. Cardiomegaly
3. Consolidation
4. Edema
5. Effusion
6. Emphysema
7. Fibrosis
8. Hernia
9. Infiltration
10. Mass
11. Nodule
12. Pneumonia
13. Pneumothorax
14. Pleural Thickening

The dataset itself is **not included in this repository** because of its size and dataset distribution restrictions.

---

## 3. Dataset Split

The official dataset lists were used to separate the data into training/validation and test sets.

| Split      | Images |
| ---------- | -----: |
| Training   | 77,988 |
| Validation |  8,536 |
| Test       | 25,596 |

The test set was kept separate from the training process and was used for the final model evaluation.

---

## 4. Training

The DenseNet121 model was configured with a final classification layer containing 14 outputs.

The model was trained using:

* Input resolution: 224 × 224
* Batch size: 32
* Optimizer: Adam
* Learning rate: 1e-4
* Loss: Binary Cross Entropy with Logits
* Activation for predictions: Sigmoid

Because this is a multi-label classification problem, an individual X-ray can contain multiple conditions simultaneously.

The best model checkpoint was selected based on validation performance.

**Best epoch: 5**

---

## 5. Test Performance

The trained model was evaluated on the official test set containing **25,596 images**.

### Overall Performance

| Metric           |      Score |
| ---------------- | ---------: |
| Test Loss        |     1.3797 |
| Test Macro AUROC | **0.7472** |

The Macro AUROC is calculated by averaging the AUROC across all 14 conditions.

A higher AUROC indicates better ability of the model to distinguish between positive and negative examples for a particular condition.

---

## 6. Per-Condition AUROC

The following results were obtained on the test dataset:

| Condition          |  AUROC |
| ------------------ | -----: |
| Atelectasis        | 0.7195 |
| Cardiomegaly       | 0.8635 |
| Consolidation      | 0.7104 |
| Edema              | 0.8192 |
| Effusion           | 0.7825 |
| Emphysema          | 0.7594 |
| Fibrosis           | 0.7483 |
| Hernia             | 0.8598 |
| Infiltration       | 0.6718 |
| Mass               | 0.7176 |
| Nodule             | 0.6414 |
| Pleural Thickening | 0.7212 |
| Pneumonia          | 0.6595 |
| Pneumothorax       | 0.7874 |

### Highest-performing conditions

The strongest AUROC values were observed for:

* **Cardiomegaly:** 0.8635
* **Hernia:** 0.8598
* **Edema:** 0.8192
* **Pneumothorax:** 0.7874
* **Effusion:** 0.7825

### Lower-performing conditions

The comparatively lower AUROC values were:

* **Nodule:** 0.6414
* **Pneumonia:** 0.6595
* **Infiltration:** 0.6718

Performance can vary considerably between conditions because of differences in disease prevalence, image characteristics, label quality, and visual presentation.

---

## 7. Explainable AI — Grad-CAM

To make the model's predictions more interpretable, **Grad-CAM (Gradient-weighted Class Activation Mapping)** was implemented.

Grad-CAM generates a heatmap showing image regions that contributed strongly to the model's score for a selected condition.

The target convolutional layer used for Grad-CAM was:

```text
DenseNet121
└── features
    └── denseblock4
        └── denselayer16
            └── conv2
```

The generated heatmap is resized to the original X-ray dimensions and overlaid on the X-ray image.

This allows users to visually inspect the regions that influenced the model's prediction.

Example visualization:

```text
Original X-ray
      ↓
DenseNet121
      ↓
Selected condition
      ↓
Grad-CAM
      ↓
Heatmap overlay
```

The Grad-CAM visualization is intended to improve model interpretability and should not be considered a definitive indication of a disease location.

---

## 8. Model Output

The application uses a sigmoid activation on the model's raw logits to generate a score for each of the 14 conditions.

The application displays:

* The highest-scoring finding
* Scores for all 14 conditions
* Grad-CAM visualization for the highest-scoring finding

These scores represent **model outputs**, not medically validated probabilities.

For example, a model score of 72% should not be interpreted as meaning that the patient has a 72% probability of having that disease.

---

## 9. Limitations

This project has several important limitations:

### Dataset limitations

The model was trained using the NIH ChestX-ray14 dataset. Dataset labels and image characteristics may not represent every clinical environment or patient population.

### Model limitations

The test Macro AUROC of **0.7472** indicates that the model has useful predictive capability but is not sufficiently reliable to replace professional medical assessment.

Performance also differs between individual conditions.

### Clinical limitations

The model has not been clinically validated or approved for diagnosis.

The application should therefore be treated as a **research and screening-support system**, rather than a diagnostic tool.

### Explainability limitations

Grad-CAM highlights regions that influenced the model's prediction, but these regions should not automatically be interpreted as medically meaningful disease locations.

---

## 10. Medical Disclaimer

> **Important:** This project is an AI research and screening-support application. The predictions generated by the model are not medical diagnoses and should not be used as a substitute for professional medical advice, diagnosis, or treatment.

Any clinical interpretation should be performed by a qualified healthcare professional.

---

## 11. Future Improvements

Potential improvements to the model and application include:

* Training for more epochs with improved regularization
* Hyperparameter optimization
* Class imbalance handling
* Data augmentation
* Threshold optimization for each condition
* Improved calibration of model scores
* Comparison with additional architectures
* External dataset validation
* More advanced explainability techniques
* Clinical validation with expert annotations
* Integration with secure patient-management systems
* Improved reporting and visualization

---

## 12. Conclusion

The trained DenseNet121 model achieved a **test Macro AUROC of 0.7472** across 14 chest conditions on the NIH ChestX-ray14 test set.

The project combines:

* Deep learning
* Multi-label image classification
* DenseNet121
* PyTorch
* Computer vision
* Grad-CAM explainability
* Gradio-based application development

The resulting system demonstrates how deep learning can be applied to chest X-ray screening while emphasizing the importance of interpretability and responsible use of AI in healthcare.
