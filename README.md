# Clinical Trial Patient Matcher

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PySpark 3.5](https://img.shields.io/badge/PySpark-3.5.0-orange.svg)](https://spark.apache.org/)
[![Delta Lake 3.0](https://img.shields.io/badge/Delta%20Lake-3.0.0-00ADD8.svg)](https://delta.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An intelligent patient-to-clinical-trial matching system using PySpark, Delta Lake, and machine learning. Matches synthetic patient data (FHIR format) against real clinical trials from ClinicalTrials.gov using fuzzy condition matching and NLP-based eligibility parsing.

## Features

- **Interactive Dashboard** — Streamlit app for exploring patients and trial matches
- **Multi-layer Data Lake Architecture** — Bronze, Silver, Gold layers with Delta Lake for ACID transactions
- **Fuzzy Condition Matching** — Levenshtein distance + Jaccard similarity for medical terminology
- **NLP Eligibility Parsing** — spaCy + medspaCy to extract structured criteria from free text
- **ML Model Training** — Enrollment prediction with MLflow experiment tracking
- **Real Clinical Trials** — Live data from ClinicalTrials.gov API

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          DATA PIPELINE                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌────────┐ │
│  │   RAW    │    │  BRONZE  │    │  SILVER  │    │  DELTA   │    │  GOLD  │ │
│  │          │───▶│          │───▶│          │───▶│   LAKE   │───▶│        │ │
│  │FHIR JSON │    │ Parquet  │    │Transformed│    │   ACID   │    │Matches │ │
│  └──────────┘    └──────────┘    └──────────┘    └──────────┘    └────────┘ │
│       │                                               │              │       │
│       │                                               │              ▼       │
│  1,194 patients                                  Time Travel      ML Model  │
│  60 clinical trials                              Versioning       Training  │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Results

The condition-based matching algorithm significantly outperforms naive age/gender matching:

| Metric | Age/Gender Only | Condition-Based | Improvement |
|--------|-----------------|-----------------|-------------|
| Total matches | 45,721 | 3,686 | — |
| Avg trials/patient | 40.1 | 4.9 | 8x more selective |
| Precision | Low | High | **12.4x higher** |
| False positive reduction | — | — | **91.9%** |

**Top Matched Conditions:**
1. Hypertension, Essential — 1,018 matches
2. Diabetes — 459 matches
3. Non-Small Cell Lung Cancer — 325 matches
4. Prediabetes — 247 matches
5. Hyperlipidemia — 219 matches

## Quick Start

### Prerequisites

- Python 3.10+
- Java 11 (required for Spark)

```bash
# macOS
brew install openjdk@11

# Set JAVA_HOME
export JAVA_HOME=/opt/homebrew/opt/openjdk@11
```

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/clinical-trial-matcher.git
cd clinical-trial-matcher

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download spaCy medical model
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.1/en_core_sci_sm-0.5.1.tar.gz

# Download Delta Lake JARs
mkdir -p jars && cd jars
curl -O https://repo1.maven.org/maven2/io/delta/delta-spark_2.12/3.0.0/delta-spark_2.12-3.0.0.jar
curl -O https://repo1.maven.org/maven2/io/delta/delta-storage/3.0.0/delta-storage-3.0.0.jar
curl -O https://repo1.maven.org/maven2/org/antlr/antlr4-runtime/4.9.3/antlr4-runtime-4.9.3.jar
cd ..
```

### Running the Dashboard

Launch the Streamlit dashboard to explore patients and trial matches:

```bash
streamlit run app.py
```

The dashboard includes:
- **Dashboard tab**: Summary statistics, charts, and visualizations
- **Patient Search tab**: Find patients and view their matched trials

> **Note:** Run notebooks 01-07 first to generate the required data.

### Running the Pipeline

Run notebooks in sequence:

```bash
jupyter notebook notebooks/
```

| Notebook | Description |
|----------|-------------|
| `01_data_ingestion.ipynb` | Parse FHIR JSON patient files |
| `02_bronze_layer.ipynb` | CSV → Bronze Parquet (partitioned by gender) |
| `03_silver_layer.ipynb` | Add transformations (age_group, high_risk flag) |
| `04_delta_lake_test.ipynb` | Convert to Delta Lake format |
| `05_clinical_trials_api.ipynb` | Fetch trials from ClinicalTrials.gov |
| `06_patient_trial_matching.ipynb` | Basic age/gender matching |
| `07_condition_matching.ipynb` | Fuzzy condition matching algorithm |
| `08_ml_model_training.ipynb` | Train enrollment prediction models |
| `09_nlp_eligibility_parsing.ipynb` | NLP extraction of eligibility criteria |

## Project Structure

```
clinical-trial-matcher/
├── app.py                   # Streamlit dashboard
├── notebooks/               # Jupyter notebooks (run in order)
│   ├── 01_data_ingestion.ipynb
│   ├── ...
│   └── 09_nlp_eligibility_parsing.ipynb
│
├── data/
│   ├── raw/                 # Raw FHIR JSON files
│   │   └── patients_raw/fhir/
│   ├── bronze/              # Parquet, partitioned by gender
│   ├── silver/              # Transformed, partitioned by age_group
│   └── delta/               # Delta Lake tables
│       ├── patients/                         # 1,194 patient records
│       ├── patient_conditions/               # 44,760 condition records
│       ├── clinical_trials/                  # 60 trials
│       ├── structured_eligibility/           # NLP-parsed criteria
│       └── patient_trial_condition_matches/  # Final matches
│
├── jars/                    # Delta Lake JARs for Spark
├── mlruns/                  # MLflow experiment tracking
├── requirements.txt
└── README.md
```

## Condition Matching Algorithm

The matching algorithm handles medical terminology variations:

```
Patient: "Diabetes mellitus type 2 (disorder)"
Trial:   "Type 2 Diabetes"
         ↓
    ┌────────────────┐
    │  Normalize     │  Remove SNOMED codes, lowercase, strip special chars
    └───────┬────────┘
            ▼
    ┌────────────────┐
    │  Levenshtein   │  Handle typos: "Diabete" → "Diabetes"
    └───────┬────────┘
            ▼
    ┌────────────────┐
    │   Jaccard      │  Compare medical term sets
    └───────┬────────┘
            ▼
    ┌────────────────┐
    │   Boosting     │  Extra weight for critical conditions
    └───────┬────────┘
            ▼
       Match Score ≥ 0.5 → MATCH
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| Dashboard | Streamlit, Plotly |
| Data Processing | PySpark 3.5.0 |
| Storage | Delta Lake 3.0.0 |
| ML Tracking | MLflow |
| NLP | spaCy, medspaCy, scispaCy |
| Data Source | ClinicalTrials.gov API |
| Patient Data | Synthea (FHIR format) |

## Key Statistics

**Patients:** 1,194 synthetic records
- High-risk: 158 (13.2%)
- Avg conditions per patient: 37.5
- Unique conditions: 269

**Clinical Trials:** 60 recruiting trials
- Categories: cancer, diabetes, cardiovascular, respiratory
- Age range: 5-95 years

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Synthea](https://synthetichealth.github.io/synthea/) for synthetic patient generation
- [ClinicalTrials.gov](https://clinicaltrials.gov/) for clinical trial data
- [Delta Lake](https://delta.io/) for reliable data lake storage