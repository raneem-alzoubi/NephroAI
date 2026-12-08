# NephroAI – AI-Based Clinical Decision Support System

## Overview

NephroAI is a hybrid Clinical Decision Support System (CDSS) designed to support the assessment of Chronic Kidney Disease (CKD) risk through Machine Learning and rule-based analysis.

The system combines an XGBoost prediction model with laboratory report data extraction and a rule-based nephrotoxicity simulation module, providing an interactive environment for exploring kidney health indicators.

## Key Features

### 1. Machine Learning-Based CKD Risk Prediction
- Uses an XGBoost classification model to estimate CKD risk.
- Processes clinical and laboratory input features.
- Displays prediction results and supporting visualizations.

### 2. Laboratory Report Data Extraction (OCR)
- Uses EasyOCR to extract laboratory values from uploaded report images.
- Identifies selected medical indicators using text-processing techniques.
- Allows extracted values to be used within the assessment workflow.

### 3. Nephrotoxicity Simulator
- Provides an experimental rule-based simulation for selected medications.
- Considers factors such as age, creatinine level, dosage, and exposure duration.
- Estimates changes in risk indicators using predefined rules and assumptions.

### 4. Patient Records and History
- Uses SQLite to store patient information and assessment records locally.
- Supports reviewing previously recorded assessments.
- Provides visualizations for exploring changes in recorded indicators over time.

### 5. Data Visualization
- Presents prediction-related information through interactive charts.
- Displays patient trends and selected clinical indicators.

## Technologies Used

- **Programming Language:** Python
- **Machine Learning:** XGBoost, Scikit-learn
- **Data Processing:** Pandas, NumPy
- **OCR:** EasyOCR
- **Database:** SQLite
- **Web Application:** Streamlit
- **Visualization:** Plotly
- **Model Serialization:** Joblib

## Project Structure

```text
NephroAI/
│
├── .streamlit/
├── images/
├── templates/
│
├── app.py
├── kidney_disease_model.pkl
├── model_features.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

The SQLite database is generated locally when the application runs and is not included in the repository.

## Installation and Usage

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd NephroAI
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## Important Notes

- The trained model files (`kidney_disease_model.pkl` and `model_features.pkl`) must be available in the project directory.
- OCR-extracted laboratory values should be reviewed and verified by the user.
- The nephrotoxicity simulator is an experimental rule-based module and is not a clinically validated medication-risk assessment tool.

## Disclaimer

NephroAI is an academic graduation project developed for educational and research purposes. It is not intended to replace professional medical advice, clinical judgment, or a physician's diagnosis.