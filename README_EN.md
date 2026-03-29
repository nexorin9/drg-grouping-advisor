# DRG Grouping Advisor

Based on diagnosis/procedure codes and DRG (Diagnosis Related Groups) grouping rules, this system assists clinical doctors and IT staff in selecting the correct DRG grouping, reducing revenue loss and compliance risks caused by grouping errors.

## Core Features

### Rule Engine Precision Grouping

- **MDC Major Diagnosis Classification**: Automatically determines the Major Diagnostic Category based on ICD-10 code prefixes
- **ADRG Group Matching**: Matches corresponding core DRG groups based on diagnosis and procedure operation combinations
- **Final DRG Group Determination**: Determines the final DRG group based on patient characteristics (age, complications, etc.)

### ML-Assisted Prediction

- Machine learning models trained on historical grouped data
- Grouping confidence assessment
- Dual-mode complementarity: rule engine (deterministic) + ML model (probabilistic)

### Multiple Output Formats

- **CLI Interface**: Fast batch processing of patient data
- **API Service**: RESTful interface for easy integration
- **Web Interface**: Visual operation with report download
- **HTML Report**: Detailed grouping rationale and alternative grouping explanations

## Features

| Feature | Description |
|---------|-------------|
| ICD Code Validation | Automatic validation of ICD-10 (diagnosis) and ICD-9-CM-3 (procedure) code formats |
| Code Correction Suggestions | Provides correction suggestions for similar codes with correct format |
| Dual-Mode Grouping | Rule engine (deterministic) + ML model (probabilistic) |
| Grouping Difference Explanation | Detailed explanation when rule and ML results are inconsistent |
| Batch Processing | Support CSV/Excel file batch grouping |
| Custom Rules | Support importing and maintaining custom DRG grouping rules |

## Tech Stack

- **Python 3.8+**
- **pandas** - Data processing
- **scikit-learn / XGBoost** - Machine learning
- **FastAPI** - API service
- **Streamlit** - Web interface
- **Click** - CLI tool
- **Rich** - Terminal beautification
- **Jinja2** - Report templating

## Installation

### Environment Requirements

- Python 3.8 or higher
- pip package manager
- Windows / Linux / macOS

### Installation Steps

#### 1. Clone the Project

```bash
cd drg-grouping-advisor
```

#### 2. Create Virtual Environment (Recommended)

**Windows PowerShell:**
```powershell
python -m venv venv
.\venv\Scripts\activate
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

#### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

#### 4. Configure Environment Variables (Optional)

```bash
# Copy environment variable template
cp .env.example .env

# Edit .env file to configure the following options (optional)
# API_PORT=8000
# WEB_PORT=8501
# MODEL_DIR=models
# DATA_DIR=data
# REPORTS_DIR=reports
```

#### 5. Verify Installation

```bash
# Verify Python version
python --version

# Verify dependency installation
pip list | grep -E "pandas|scikit-learn|fastapi|streamlit|click|rich"

# Verify CLI is available
python -m src.cli --help

# Verify data loading
python -m src.cli validate --icd10 K35.2
```

#### 6. Download Sample Data (Optional)

```bash
# Sample patient data is included in the data/ directory
ls data/

# To generate more test data, use the built-in tool
python -c "from src.data_loader import generate_sample_data; generate_sample_data('data/generated.csv', 100)"
```

## Usage

### CLI Command Line Tool

#### Basic Commands

```bash
# Load patient data
python -m src.cli load --input data/patients_sample.csv

# Execute grouping (default output to terminal)
python -m src.cli group --input data/patients_sample.csv

# Specify output directory
python -m src.cli group --input data/patients_sample.csv --output reports/

# Export results in specified format
python -m src.cli group --input data/patients_sample.csv --export csv --output reports/
python -m src.cli group --input data/patients_sample.csv --export json --output reports/
python -m src.cli group --input data/patients_sample.csv --export excel --output reports/
```

#### Detailed Output and Debugging

```bash
# Detailed output mode (shows grouping rationale)
python -m src.cli group --input data/patients_sample.csv --verbose

# View detailed grouping rationale for a single patient
python -m src.cli group --input data/patients_sample.csv --verbose --patient-id P001

# Show complete difference explanation (rule engine vs ML model)
python -m src.cli group --input data/patients_sample.csv --verbose --explain-discrepancy
```

#### Rule Engine and ML Model

```bash
# Use only rule engine for grouping
python -m src.cli group --input data/patients_sample.csv --mode rule

# Use only ML model for prediction
python -m src.cli group --input data/patients_sample.csv --mode ml

# Dual-mode grouping (default)
python -m src.cli group --input data/patients_sample.csv --mode hybrid

# Specify custom rules file
python -m src.cli group --input data/patients_sample.csv --rules rules/drg_rules_sample.yaml
```

#### Model Training and Prediction

```bash
# Train ML model
python -m src.cli train --input data/patients_labeled.csv --model-type xgboost

# Batch prediction using trained model
python -m src.cli predict --input data/patients_sample.csv --model models/drg_model.joblib

# Cross-validation to evaluate model performance
python -m src.cli train --input data/patients_labeled.csv --cross-validate --folds 5
```

#### Code Validation

```bash
# Validate ICD code format
python -m src.cli validate --icd10 K35.2
python -m src.cli validate --icd9cm3 47.0901

# Batch validate data file
python -m src.cli validate --input data/patients_sample.csv

# Get code correction suggestions
python -m src.cli validate --icd10 K35.3 --suggest
```

### API Service

```bash
# Start API service (default port 8000)
python -m src.api_server

# Custom port
python -m src.api_server --port 8080

# After service starts, visit http://localhost:8000/docs for interactive API documentation
```

**Main Endpoints**:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/group` | POST | Single patient grouping |
| `/group/batch` | POST | Batch grouping |
| `/group/upload` | POST | File upload grouping |
| `/model/train` | POST | Train ML model |
| `/health` | GET | Health check |

#### API Usage Examples

**Single Patient Grouping (curl)**

```bash
curl -X POST "http://localhost:8000/group" \
  -H "Content-Type: application/json" \
  -d '{
    "patient_id": "P001",
    "diagnoses": [
      {"code": "K35.2", "name": "Acute appendicitis with peritoneal abscess", "is_main": true},
      {"code": "K63.3", "name": "Intestinal abscess", "is_main": false}
    ],
    "procedures": [
      {"code": "47.0901", "name": "Appendectomy", "timing": "intraoperative"}
    ],
    "demographics": {
      "age": 45,
      "gender": "M"
    }
  }'
```

**Single Patient Grouping (Python requests)**

```python
import requests

url = "http://localhost:8000/group"
payload = {
    "patient_id": "P001",
    "diagnoses": [
        {"code": "K35.2", "name": "Acute appendicitis with peritoneal abscess", "is_main": True}
    ],
    "procedures": [
        {"code": "47.0901", "name": "Appendectomy", "timing": "intraoperative"}
    ],
    "demographics": {"age": 45, "gender": "M"}
}

response = requests.post(url, json=payload)
print(response.json())
```

**Batch Grouping (curl)**

```bash
curl -X POST "http://localhost:8000/group/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "cases": [
      {
        "patient_id": "P001",
        "diagnoses": [{"code": "K35.2", "is_main": true}],
        "procedures": [{"code": "47.0901", "timing": "intraoperative"}],
        "demographics": {"age": 45, "gender": "M"}
      },
      {
        "patient_id": "P002",
        "diagnoses": [{"code": "O80.0", "is_main": true}],
        "procedures": [],
        "demographics": {"age": 28, "gender": "F"}
      }
    ],
    "mode": "hybrid"
  }'
```

**File Upload Grouping**

```bash
curl -X POST "http://localhost:8000/group/upload" \
  -F "file=@data/patients_sample.csv" \
  -F "mode=rule"
```

**Train ML Model (curl)**

```bash
curl -X POST "http://localhost:8000/model/train" \
  -H "Content-Type: application/json" \
  -d '{
    "data_file": "data/patients_labeled.csv",
    "model_type": "xgboost",
    "cross_validate": true,
    "folds": 5
  }'
```

**Health Check**

```bash
curl "http://localhost:8000/health"
# Returns: {"status": "healthy", "version": "1.0.0"}
```

### Web Interface

```bash
# Start Web application (default port 8501)
python -m src.web_app

# Custom port
python -m src.web_app --server.port 8502

# Visit http://localhost:8501
```

#### Web Interface Usage Steps

**1. Data Upload and Grouping**

- Open browser and visit `http://localhost:8501`
- Select the "Data Upload" tab in the left sidebar
- Click "Browse files" button and select a CSV or Excel file
- Select grouping mode: Rule Engine / ML Model / Dual Mode
- Click "Start Grouping" button
- After grouping completes, results will display in the main area table

**2. View Grouping Result Details**

- Click on any patient row in the result table
- Expand the detail panel showing:
  - MDC classification result
  - ADRG matching rules
  - Final DRG grouping
  - Grouping confidence
  - Grouping rationale

**3. Confidence Visualization**

- Select "Confidence Analysis" tab
- View overall confidence distribution chart
- Identify low-confidence cases (requiring manual review)
- Click on low-confidence rows to view difference explanation

**4. Download Reports**

- Click "Export Report" below the result table
- Select format: HTML Report / CSV / Excel / JSON
- Report will automatically download locally

**5. Rule Management**

- Select "Rule Management" tab on the left
- View the list of currently loaded DRG rules
- Click "Test Rule" to input diagnosis and procedure codes
- View rule matching results
- To add custom rules, click "Import Rules" to upload a YAML file

**6. Model Training**

- Select "Model Training" tab on the left
- Upload labeled training data (CSV format)
- Select model type: Decision Tree / XGBoost
- Set whether to enable cross-validation
- Click "Start Training"
- After training completes, you can download the model file

#### Web Interface Quick Operations

| Operation | Description |
|-----------|-------------|
| Search Patient | Enter patient ID at the top of result table for quick positioning |
| Sort | Click column header to sort results |
| Filter | Filter by specific DRG group or confidence level |
| Refresh | Click "Refresh" button to reload latest results |

## Directory Structure

```
drg-grouping-advisor/
├── buymeacoffee.png          # Donation image
├── .gitignore                # Git ignore configuration
├── .env.example              # Environment variable template
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── src/
│   ├── __init__.py
│   ├── models.py             # Core data models
│   ├── data_loader.py        # HIS data loading
│   ├── mdc_classifier.py     # MDC major diagnosis classification
│   ├── adrg_engine.py        # ADRG grouping rule engine
│   ├── drg_grouper.py        # DRG final grouping
│   ├── hybrid_grouper.py     # Dual-mode grouping
│   ├── ml_predictor.py       # ML-assisted prediction
│   ├── explainer.py          # Grouping difference explanation
│   ├── icd_validator.py      # ICD code validation
│   ├── report_generator.py   # HTML report generation
│   ├── exporters.py          # Result export
│   ├── cli.py                # CLI interface
│   ├── api_server.py         # FastAPI service
│   └── web_app.py            # Streamlit Web
├── data/
│   ├── patients_sample.csv   # Sample patient data
│   └── patients_labeled.csv  # Labeled training data
├── rules/
│   └── drg_rules_sample.yaml # Sample DRG rules
├── templates/
│   └── report_template.html  # Report HTML template
├── reports/                   # Generated report output
├── models/                    # Trained model files
└── tests/                     # Unit tests
```

## Example Output

### CLI Output Example

```
$ python -m src.cli group --input data/patients_sample.csv

╭─────────────────────────────────────────────────────────╮
│           DRG Grouping Advisor - Grouping Results       │
╭─────────────────────────────────────────────────────────╯

Total Patients: 15
Successful: 14
Failed: 1

╭─────────────────────────────────────────────────────────╮
│ Grouping Results Overview                               │
├─────────┬────────────┬───────────────┬────────┬────────┤
│ PatientID │ DRG Code  │ DRG Name      │ Mode   │ Confidence │
├─────────┼────────────┼───────────────┼────────┼────────┤
│ P001    │ FR23       │ Digestive Surgery │ Rule  │ High    │
│ P002    │ OB19       │ Vaginal Delivery │ Rule  │ High    │
│ P003    │ IJ19       │ Musculoskeletal Surgery │ Dual │ Medium  │
╰─────────┴────────────┴───────────────┴────────┴────────╯
```

### Grouping Rationale Explanation

When viewing detailed grouping rationale for a patient:

```
$ python -m src.cli group --input data/patients_sample.csv --verbose --patient-id P001

Patient ID: P001
Main Diagnosis: K35.2 Acute appendicitis with peritoneal abscess
Procedure: 47.0901 Appendectomy

MDC Classification:
  - MDC Code: MDCG
  - MDC Name: Diseases and Disorders of the Digestive System

ADRG Matching:
  - FJ19 Other Digestive System Surgery (Primary)
  - GZ19 Other Digestive System Procedures (Alternative)

Final DRG Group:
  - FR23 Digestive System Surgery, without complications

Grouping Rationale:
  1. Main diagnosis K35.2 belongs to MDCG (Digestive System)
  2. Procedure 47.0901 matches ADRG FJ19
  3. Patient has no major complications, meeting FR23 grouping criteria
```

## ICD Code Reference

The system supports the following ICD code standards:

| Code Type | Standard | Description |
|-----------|----------|-------------|
| Diagnosis Code | ICD-10 | e.g., K35.2 (Acute appendicitis with peritoneal abscess) |
| Procedure Code | ICD-9-CM-3 | e.g., 47.0901 (Appendectomy) |

## FAQ

### Q: What to do if grouping results don't match actual results?

A: Please check the following:
1. Is the diagnosis code accurate?
2. Is the procedure code complete?
3. Is the patient's basic information (age, admission route, etc.) correct?
4. Is the grouping rule the latest version?
5. Check detailed output (`--verbose`) to confirm grouping rationale meets expectations

---

### Q: How to add custom grouping rules?

A: There are two ways:

**Method 1: Edit Rules File**
1. Create a new YAML file in the `rules/` directory
2. Write rules according to the existing format (reference `rules/drg_rules_sample.yaml`)
3. Load using `--rules` parameter:
   ```bash
   python -m src.cli group --input data/patients.csv --rules rules/my_custom_rules.yaml
   ```

**Method 2: Import via Web Interface**
1. Open Web interface → "Rule Management"
2. Click "Import Rules"
3. Upload YAML rules file

---

### Q: What if ML model predictions are inaccurate?

A: Try the following methods to improve:
1. **Increase training data**: Recommend 1000+ high-quality labeled records
2. **Check data quality**: Ensure labeled DRG groupings are correct
3. **Use cross-validation**: Evaluate if model is overfitting
   ```bash
   python -m src.cli train --input data/patients_labeled.csv --cross-validate --folds 5
   ```
4. **Try different models**: Decision Tree vs XGBoost

---

### Q: How to handle ICD code validation failures?

A: The system supports code correction suggestions:
```bash
# Get correction suggestions
python -m src.cli validate --icd10 K35.3 --suggest

# Batch validate codes in data file
python -m src.cli validate --input data/patients.csv
```
If the code is indeed not in the standard library, contact the hospital IT department to confirm the correct code.

---

### Q: When rule engine and ML model results are inconsistent, which one should prevail?

A: The system uses dual-mode grouping by default:
- **When consistent**: High confidence, use grouping result directly
- **When inconsistent**: Mark as "Requires Manual Review", explain the difference in detail

It is recommended that clinical doctors or coders make judgments based on the patient's actual situation. The rule engine is based on explicit coding rules and is more suitable for standard cases; the ML model references historical data distribution and may discover edge cases not covered by rules.

---

### Q: How to batch process large amounts of patient data?

A: CLI batch processing is recommended:
```bash
# Batch grouping and export
python -m src.cli group --input data/large_batch.csv --output reports/ --export excel

# Or use API batch endpoint
curl -X POST "http://localhost:8000/group/batch" -d '{"cases": [...]}'
```

For very large files (>100,000 records), it is recommended to process in batches to avoid memory issues.

---

### Q: Where are the generated HTML reports?

A: Default output is to the `reports/` directory. You can specify via parameter:
```bash
python -m src.cli group --input data/patients.csv --output /custom/path/ --export html
```
Reports contain complete information including grouping summary, grouping rationale, alternative grouping comparison, and difference explanations.

---

### Q: How to check the ICD code support scope of the system?

A: The system has built-in major classification rules for standard ICD-10 diagnosis codes and ICD-9-CM-3 procedure codes. To view the classification result of a specific code:
```bash
python -m src.cli validate --icd10 K35
# Returns: MDCG - Diseases and Disorders of the Digestive System
```

---

### Q: How to configure the API service for production environment?

A: Production environment deployment recommendations:
1. Use uvicorn or gunicorn to run:
   ```bash
   pip install uvicorn
   uvicorn src.api_server:app --host 0.0.0.0 --port 8000 --workers 4
   ```
2. Configure reverse proxy (Nginx)
3. Enable HTTPS
4. Set environment variables in `.env`
5. Consider Docker containerized deployment

## License

This project is for learning and research purposes only.

---

## Support Author

If you find this project helpful, you're welcome to support the author!
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Currency | Address |
|----------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
