# Clinical Trial Patient Matching AI

## Goal
Match patients to eligible clinical trials using PySpark, Delta Lake, and ML

## Tech Stack
- **PySpark 3.5.0** - Distributed data processing
- **Delta Lake 3.0.0** - ACID transactions and time travel
- **Python 3.12** + **Java 11**
- **Jupyter Notebooks** - Interactive development

## Data Sources
- **1,194 synthetic patients** (Synthea FHIR format)
- **60 clinical trials** (ClinicalTrials.gov API)

## Project Architecture
```
Raw Data → Bronze Layer → Silver Layer → Delta Lake → Gold Layer → ML Model
```

## Current Status

### ✅ Completed Phases

**Phase 1: Data Ingestion**
- Generated 1,194 synthetic patient records
- Parsed FHIR JSON (demographics, conditions, medications)

**Phase 2: Bronze Layer**
- CSV → Parquet, partitioned by gender
- 624 female, 570 male patients

**Phase 3: Silver Layer**
- Applied transformations: full_name, age_group, total_complexity, high_risk flag
- Partitioned by age_group (209 pediatric, 694 adult, 291 senior)

**Phase 4: Delta Lake**
- Converted to Delta format with ACID transactions
- Enabled time travel and transaction logging

**Phase 5: Clinical Trials Integration**
- Fetched 60 recruiting trials across cancer, diabetes, cardiovascular, respiratory
- Parsed eligibility criteria (age, gender, conditions)
- Stored in Delta Lake bronze layer

**Phase 6: Basic Patient-Trial Matching**
- Built age + gender matching logic
- Generated 45,721 eligible patient-trial matches
- Average 40.1 trials per patient
- Saved to Delta Lake gold layer

**Phase 7: Advanced Condition-Based Matching**
- Extracted 44,760 condition records from FHIR data (269 unique conditions)
- Built fuzzy matching algorithm with Levenshtein distance + Jaccard similarity
- Handles typos, variations, and medical terminology
- Created 3,686 high-precision condition-based matches
- **12.4x more selective** than age/gender-only matching
- **91.9% reduction in false positives**
- Average 4.9 trials per patient (down from 40.1)
- 754 patients matched to 28 trials

**Phase 8: NLP Eligibility Parsing** ⭐ NEW
- Used spaCy + medspaCy to parse unstructured eligibility text
- Extracted structured criteria: age (63%), conditions (48%), treatments (33%), performance status (20%)
- Average parsing confidence: 34%
- Stored 60 structured eligibility records in Delta Lake

### Delta Lake Layers

```
data/delta/
├── patients/                         # 1,194 patients (silver layer)
├── patient_conditions/               # 44,760 condition records
├── clinical_trials/                  # 60 trials (bronze layer)
├── structured_eligibility/           # 60 NLP-parsed criteria ⭐ NEW
├── patient_trial_matches/            # 45,721 age/gender matches (old)
└── patient_trial_condition_matches/  # 3,686 condition-based matches
```

## Key Statistics

**Patients:**
- Total: 1,194
- High-risk: 158 (13.2%)
- Avg conditions: 37.5 per patient
- Avg medications: 56 per patient
- Unique conditions: 269

**Trials:**
- Total: 60 recruiting trials
- Conditions: cancer, diabetes, cardiovascular, respiratory
- Age range: 5-95 years
- Gender: 53 ALL, 5 FEMALE, 2 MALE
- Unique trial conditions: 133

**Matching Comparison:**

| Metric | Age/Gender Only | Condition-Based |
|--------|----------------|-----------------|
| Total matches | 45,721 | 3,686 |
| Patients matched | 1,141 | 754 |
| Trials matched | 55 | 28 |
| Avg trials/patient | 40.1 | 4.9 |
| Precision | Low (many false positives) | **12.4x higher** |

**Condition Matching Algorithm:**
- **Normalization**: Remove SNOMED parentheticals, lowercase, strip special chars
- **Fuzzy matching**: Levenshtein distance for typo handling (e.g., "Diabete" → "Diabetes")
- **Semantic matching**: Jaccard similarity on key medical terms
- **Boosting**: Extra weight for critical conditions (diabetes, cancer, hypertension)
- **Threshold**: Match score >= 0.5

**Top Matched Conditions:**
1. Hypertension, Essential - 1,018 matches
2. Diabetes - 459 matches
3. Non-Small Cell Lung Cancer - 325 matches
4. Prediabetes - 247 matches
5. Hyperlipidemia - 219 matches

## Notebooks

1. `01_data_ingestion.ipynb` - FHIR parsing
2. `02_bronze_layer.ipynb` - CSV → Bronze Parquet
3. `03_silver_layer.ipynb` - Bronze → Silver transformations
4. `04_delta_lake_test.ipynb` - Delta Lake setup
5. `05_clinical_trials_api.ipynb` - API fetching and trial storage
6. `06_patient_trial_matching.ipynb` - Age/gender matching logic
7. `07_condition_matching.ipynb` - Advanced condition-based matching
8. `09_nlp_eligibility_parsing.ipynb` - NLP extraction of structured criteria ⭐ NEW

## Environment Setup

**Delta Lake Spark Configuration:**
```python
import os
os.environ['JAVA_HOME'] = '/opt/homebrew/opt/openjdk@11'

from pyspark.sql import SparkSession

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

## File Structure

```
clinical-trial-matcher/
├── data/
│   ├── raw/
│   │   └── patients_raw/fhir/    # 1,196 FHIR JSON files
│   └── delta/
│       ├── patients/                         # 1,194 patient records
│       ├── patient_conditions/               # 44,760 condition records
│       ├── clinical_trials/                  # 60 trials
│       ├── structured_eligibility/           # 60 NLP-parsed criteria ⭐ NEW
│       ├── patient_trial_matches/            # 45,721 basic matches
│       └── patient_trial_condition_matches/  # 3,686 advanced matches
├── jars/ (Delta Lake JARs)
├── notebooks/ (8 notebooks)
└── .venv/

```

## Key Learnings & Best Practices

**Performance Optimization:**
- Cache DataFrames after expensive operations (UDFs, cross joins)
- Use Delta Lake partitioning for faster queries
- Python UDFs are slow - move logic to SQL/built-in functions when possible
- Cross joins with 7.9M combinations take 2-5 minutes on local machine

**Condition Matching Insights:**
- SNOMED CT format requires normalization (remove parentheticals)
- Fuzzy matching essential for handling typos and variations
- Medical term boosting improves precision for critical conditions
- Match score threshold of 0.5 balances recall and precision well

**Data Quality:**
- 269 unique patient conditions vs. 133 trial conditions = limited overlap
- Many patients have "administrative" conditions (medication review, employment status)
- Focus on clinical conditions improves match quality
- High-risk patients (>50 conditions) tend to have more trial options

**Production Considerations:**
- Need incremental processing for new patients/trials
- Consider pre-computing normalized conditions to avoid repeated UDF calls
- Implement confidence scores and explainability for clinical staff
- Add audit logging for match decisions (regulatory requirement)