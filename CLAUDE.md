# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Clinical trial patient matching system using PySpark, Delta Lake, and ML. Matches synthetic patient data (FHIR format) against clinical trials from ClinicalTrials.gov.

## Tech Stack

- **Python 3.12** with **Java 11** (required for Spark)
- **PySpark 3.5.0** for distributed data processing
- **Delta Lake 3.0.0** for ACID transactions and time travel
- **MLflow** for experiment tracking
- **Jupyter Notebooks** for interactive development

## Environment Setup

Set JAVA_HOME before importing PySpark:
```python
import os
os.environ['JAVA_HOME'] = '/opt/homebrew/opt/openjdk@11'
```

Delta Lake requires loading JARs from `jars/` directory:
```python
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
jars_path = os.path.join(project_root, 'jars')

delta_jars = ','.join([
    f"{jars_path}/delta-spark_2.12-3.0.0.jar",
    f"{jars_path}/delta-storage-3.0.0.jar",
    f"{jars_path}/antlr4-runtime-4.9.3.jar"
])

spark = SparkSession.builder \
    .appName("ClinicalTrialMatching") \
    .master("local[*]") \
    .config("spark.jars", delta_jars) \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .getOrCreate()
```

## Data Pipeline Architecture

```
Raw FHIR JSON → Bronze (Parquet) → Silver (Transformed) → Delta Lake → Gold (Matches) → ML Model
```

### Delta Lake Layers (`data/delta/`)

| Layer | Description |
|-------|-------------|
| `patients/` | 1,194 patients (silver layer, partitioned by age_group) |
| `patient_conditions/` | 44,760 condition records extracted from FHIR |
| `clinical_trials/` | 60 trials from ClinicalTrials.gov |
| `patient_trial_matches/` | Age/gender-based matches (basic) |
| `patient_trial_condition_matches/` | Condition-based matches (advanced, used for ML) |

## Notebooks Workflow

Run notebooks in order:
1. `01_data_ingestion.ipynb` - Parse FHIR JSON files
2. `02_bronze_layer.ipynb` - CSV → Bronze Parquet (partitioned by gender)
3. `03_silver_layer.ipynb` - Add transformations (full_name, age_group, high_risk flag)
4. `04_delta_lake_test.ipynb` - Convert to Delta Lake format
5. `05_clinical_trials_api.ipynb` - Fetch trials from ClinicalTrials.gov API
6. `06_patient_trial_matching.ipynb` - Basic age/gender matching
7. `07_condition_matching.ipynb` - Fuzzy condition matching with Levenshtein + Jaccard
8. `08_ml_model_training.ipynb` - Train enrollment prediction models

## Condition Matching Algorithm

The matching uses fuzzy string matching for medical conditions:
- **Normalization**: Remove SNOMED parentheticals, lowercase, strip special characters
- **Fuzzy matching**: Levenshtein distance for typos (e.g., "Diabete" → "Diabetes")
- **Semantic matching**: Jaccard similarity on key medical terms
- **Boosting**: Extra weight for critical conditions (diabetes, cancer, hypertension)
- **Threshold**: Match score >= 0.5

## ML Training

Models trained via MLflow tracking (`mlruns/` directory):
- Logistic Regression (baseline)
- Random Forest
- Weighted Logistic Regression (for class imbalance)

Features include: match_score, condition_matches, patient_age, trial phase, age_fit_score, match_efficiency

## Performance Notes

- Cache DataFrames after expensive operations (UDFs, cross joins)
- Python UDFs are slow - prefer SQL/built-in functions when possible
- Cross joins with large datasets (7.9M combinations) can take several minutes locally