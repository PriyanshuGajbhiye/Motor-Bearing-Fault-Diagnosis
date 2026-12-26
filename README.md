# BearingSense — Intelligent Motor Bearing Fault Diagnosis

An end-to-end machine learning system for motor bearing
condition classification using vibration signal analysis,
feature engineering, cross-load evaluation and an
interactive Streamlit application.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)

## Overview

Motor bearing defects can produce characteristic vibration
patterns that may be used for condition monitoring and
predictive maintenance.

This project develops a machine learning pipeline that
analyses drive-end motor vibration recordings and
classifies them into three bearing conditions:

- Healthy
- Inner Race Fault
- Outer Race Fault

The project emphasizes feature engineering, recording-wise
dataset separation, model comparison, feature ablation,
robustness evaluation and application development.

## Application Demo

BearingSense provides an interactive interface for
uploading MATLAB vibration recordings and visualizing
their predicted bearing condition.

![BearingSense Dashboard](docs/screenshots/app_dashboard.png)

The application supports:

- MATLAB vibration signal uploads
- Sampling frequency validation
- Automatic signal segmentation
- Time-domain waveform visualization
- Frequency-domain spectrum visualization
- Window-wise fault classification
- Recording-level diagnosis
- Processing time measurements
- Downloadable diagnostic results

### Fault Detection

![Outer Race Fault Detection](docs/screenshots/app_fault_detection.png)

### Frequency-Domain Analysis

![Frequency Spectrum](docs/screenshots/app_frequency_spectrum.png)

### Window-wise Classification

![Classification Timeline](docs/screenshots/app_classification_timeline.png)

## Key Results

| Metric | Result |
|---|---:|
| Raw recordings | 12 |
| Motor operating loads | 4 |
| Extracted signal windows | 525 |
| Original features | 13 |
| Selected features | 5 |
| Feature count reduction | 61.54% |
| Final test windows | 150 |
| Held-out test accuracy | 100% |
| Test macro F1-score | 1.00 |
| Worst-case validation F1 under tested gain variations | 1.00 |
| Recording-level test accuracy | 3/3 |
| Serialized model size | 3,295 bytes |
| Average processing time per window | 1.82 ms |

Results were obtained on the selected CWRU dataset subset.

Processing time was measured on the development computer
and excludes file loading and application rendering.

These results do not establish generalization to
arbitrary industrial machines or unseen fault severities.

## System Architecture

```mermaid
flowchart TD
    A[Raw vibration recordings] --> B[Signal validation]
    B --> C[Non-overlapping windows]
    C --> D[Statistical and spectral features]
    D --> E[Feature dataset]
    E --> F[Recording-wise data separation]
    F --> G[Model training and comparison]
    G --> H[Hyperparameter optimization]
    H --> I[Feature ablation and gain robustness]
    I --> J[Compact Linear SVM]
    J --> K[Held-out load evaluation]
    K --> L[Saved model pipeline]
    L --> M[Streamlit fault diagnosis application]
```

## Dataset

The project uses the Case Western Reserve University
(CWRU) Bearing Data Center dataset.

### Dataset Configuration

- Sampling frequency: 48,000 Hz
- Sensor location: Drive end
- Signal window duration: 0.2 seconds
- Samples per window: 9,600
- Window overlap: 0%
- Motor loads: 0, 1, 2 and 3 HP
- Selected fault diameter: 0.007 inches
- Outer race fault position: 6 o'clock

Only the selected subset is used in this project.

### Dataset Distribution

| Condition | Windows |
|---|---:|
| Healthy | 175 |
| Inner Race Fault | 175 |
| Outer Race Fault | 175 |
| Total | 525 |

### Download Instructions

Download recordings from the official CWRU website:

- [Normal Baseline Data](https://engineering.case.edu/bearingdatacenter/normal-baseline-data)
- [48 kHz Drive-End Fault Data](https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data)

For the fault recordings, select the 0.007-inch
inner race and centred outer race fault entries.

Place the downloaded files inside `data/raw/`
and rename them according to the following table.

| Original record ID | Local filename | MATLAB variable |
|---|---|---|
| 97 | normal_load0.mat | X097_DE_time |
| 98 | normal_load1.mat | X098_DE_time |
| 99 | normal_load2.mat | X099_DE_time |
| 100 | normal_load3.mat | X100_DE_time |
| 109 | inner_load0.mat | X109_DE_time |
| 110 | inner_load1.mat | X110_DE_time |
| 111 | inner_load2.mat | X111_DE_time |
| 112 | inner_load3.mat | X112_DE_time |
| 135 | outer_load0.mat | X135_DE_time |
| 136 | outer_load1.mat | X136_DE_time |
| 137 | outer_load2.mat | X137_DE_time |
| 138 | outer_load3.mat | X138_DE_time |

The raw recordings are not redistributed in this repository.

## Feature Engineering

Each signal window is represented using 13 features.

### Time-Domain Features

1. Mean
2. Standard deviation
3. Root mean square
4. Peak amplitude
5. Peak-to-peak amplitude
6. Crest factor
7. Skewness
8. Kurtosis

### Frequency-Domain Features

1. Dominant frequency
2. Spectral centroid
3. Low-band power ratio
4. Mid-band power ratio
5. High-band power ratio

Frequency-domain features are extracted using
FFT-based spectral analysis.

### Signal Comparison

![Bearing Signal Comparison](results/bearing_signal_comparison.png)

## Dataset Splitting

Randomly splitting windows from the same recording can
lead to overly optimistic evaluation because nearby
windows often contain similar information.

This project separates recordings according to motor load.

| Dataset | Motor load | Windows |
|---|---|---:|
| Training | 0 and 1 HP | 225 |
| Validation | 2 HP | 150 |
| Final test | 3 HP | 150 |

No recording IDs are shared across these splits.

After model selection, the final model is retrained
using the training and validation sets, resulting in
375 training windows.

The 3 HP recordings are reserved for final testing.

The evaluation measures generalization to a held-out
operating load on the selected dataset, not to an
independent industrial machine.

## Model Comparison

The following classification approaches were evaluated:

- Dummy Classifier
- RMS-only Decision Tree
- Logistic Regression
- Linear Support Vector Machine
- RBF Support Vector Machine
- Random Forest

![Model Comparison](results/model_accuracy_comparison.png)

The RMS-only Decision Tree achieved perfect clean
validation accuracy but was sensitive to simulated
changes in signal amplitude.

This motivated a more detailed robustness evaluation.

## Model Optimization

The optimization procedure includes:

- Grouped cross-validation by operating load
- Hyperparameter search
- Time-domain and frequency-domain feature ablation
- Gain-invariant feature selection
- Simulated sensor gain robustness testing
- Compact model selection

### Feature Ablation

![Feature Ablation](results/feature_ablation.png)

### Sensor Gain Robustness

Validation signals were multiplied by gain factors of:

0.50, 0.75, 1.00, 1.25 and 1.50.

![Gain Robustness](results/gain_robustness.png)

The RMS-only baseline was sensitive to lower gain values.

The selected compact Linear SVM achieved a macro F1-score
of 1.00 across all tested validation gain factors.

These are simulated gain perturbations, not experiments
with physically different sensors.

## Final Model

The selected classifier is a Linear Support Vector Machine
with regularization parameter C = 0.1.

The five selected features are:

- Crest factor
- Kurtosis
- Spectral centroid
- Low-band power ratio
- Mid-band power ratio

The feature count was reduced from 13 to 5
without reducing accuracy on the selected validation data.

The fitted preprocessing and classification pipeline
is saved using Joblib.

The current implementation computes the original feature
set before selecting the five model inputs. A reduction
in feature count should not be interpreted as a measured
61.54% reduction in computation.

## Final Evaluation

The final model was evaluated on 150 signal windows
from three held-out recordings at 3 HP.

![Final Confusion Matrix](results/final_test_confusion_matrix.png)

| Condition | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Healthy | 1.00 | 1.00 | 1.00 | 50 |
| Inner Race Fault | 1.00 | 1.00 | 1.00 | 50 |
| Outer Race Fault | 1.00 | 1.00 | 1.00 | 50 |

All three held-out recordings were also classified
correctly using recording-level voting.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/PriyanshuGajbhiye/BearingSense.git
cd BearingSense
```

### 2. Create a virtual environment

Use the Python version documented in `python_version.txt`.

On Windows CMD:

```cmd
python -m venv .venv
.venv\Scripts\activate
```

On Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

A pretrained model is provided in the `models/` directory.

Upload a compatible 48 kHz MATLAB drive-end recording,
or download the sample recordings into `data/raw/`.

Only load trusted serialized model files.

## Reproducing the Experiments

Download all 12 recordings according to the dataset
instructions before building the feature dataset.

Run the following scripts from the project root:

```bash
python scripts/test_features.py
python scripts/audit_data.py
python scripts/build_dataset.py
python scripts/explore_features.py
python scripts/prepare_data.py
python scripts/scaling_demo.py
python scripts/train_baseline.py
python scripts/train_models.py
```

Run the optimization script to regenerate the
hyperparameter search, feature ablation and
gain robustness results.

Then execute:

```bash
python scripts/freeze_model.py
python scripts/train_final_model.py
```

## Command-Line Inference

The model can also be used without launching Streamlit.

Example:

```bash
python scripts/inference.py data/raw/normal_load3.mat --variable X100_DE_time --fs 48000
```

## Application Verification

The diagnostic application includes checks for:

- MATLAB signal compatibility
- Invalid numerical signal values
- Incorrect sampling frequencies
- Insufficient recording length
- Prediction export functionality
- Correct signal window timing

To reproduce the CSV verification test, run the application
on `outer_load3.mat`, download the diagnosis CSV, and
place it in the `results/` directory.

Then execute:

```bash
python scripts/verify_app_export.py
```

## Repository Structure

```text
BearingSense/
|
|-- .streamlit/       # Application configuration
|-- data/             # Local datasets, excluded from Git
|-- models/           # Serialized trained model
|-- results/          # Evaluation results and screenshots
|-- scripts/          # Data processing and ML pipeline
|-- app.py            # Streamlit application
|-- requirements.txt  # Python dependencies
|-- python_version.txt
|-- .gitignore
`-- README.md
```

## Limitations

- The dataset contains controlled laboratory bearing faults.
- Only three bearing conditions are evaluated.
- Evaluation covers a limited number of recordings.
- Different machines and fault severities are not independently tested.
- The model assumes a 48 kHz input sampling frequency.
- Recording-level vote share is not calibrated model confidence.
- This application performs offline file-based diagnosis.
- It is not validated for safety-critical industrial decisions.

## Future Improvements

- Evaluation on additional bearing datasets
- Generalization across fault severities and machines
- Robustness testing under additive sensor noise
- Direct computation of only the selected features
- Continuous vibration stream processing
- Comparison with 1D CNN-based classification
- Edge deployment and inference benchmarking

## Technology Stack

Python, NumPy, Pandas, SciPy, Matplotlib, Seaborn,
Scikit-learn, Joblib, Streamlit and Git.

## Acknowledgements

The vibration data used in this project originates from
the Case Western Reserve University Bearing Data Center.

Dataset source:
https://engineering.case.edu/bearingdatacenter/welcome

## Author

**Priyanshu Gajbhiye**

M.Tech — Signal Processing and Machine Learning  
Department of Electrical Engineering  
Indian Institute of Technology Kharagpur

[LinkedIn](https://www.linkedin.com/in/priyanshu-gajbhiye-379a2a233/)
|
[GitHub](https://github.com/PriyanshuGajbhiye)