# Automated Data Anonymization & Privacy Compliance Toolkit

## 1. Introduction

This toolkit provides a Python library for applying common data anonymization techniques to datasets. It aims to help data scientists, developers, and researchers protect individual privacy in datasets while retaining analytical value. The current version implements K-Anonymity (using the Mondrian algorithm) and Differential Privacy (using the Laplace mechanism for numerical data).

It allows users to load data, define sensitive attributes and quasi-identifiers, apply anonymization, and assess the trade-offs between privacy (risk) and data utility.


## 2. Setup and Installation
    pip install -r requirements.txt


## 3. Using the Toolkit (Basic Example)

```python
import pandas as pd
from src import PrivacyToolkit

# 1. Load your data (example using pandas)
df = pd.read_csv("your_data.csv") 

# 2. Initialize the toolkit
toolkit = PrivacyToolkit(df)

# 3. Define column types and roles
col_types = {
    'Age': 'numerical',
    'ZipCode': 'categorical', 
    'Gender': 'categorical',
    'Diagnosis': 'sensitive', 
    'UserID': 'identifier'
    # ... add other columns as 'non_sensitive' if needed
}
toolkit.set_column_types(col_types)
# QIDs are inferred from types, or set explicitly:
# toolkit.set_quasi_identifiers(['Age', 'ZipCode', 'Gender'])

# 4. Assess initial risk (optional)
risk = toolkit.assess_risk()
print(f"Initial Risk: {risk}")

# 5. Apply K-Anonymity
anon_k_df = toolkit.apply_k_anonymity(k=5)
print("\nK-Anonymized Data:")
print(anon_k_df.head())

# 6. Assess K-Anonymity Utility (optional)
utility_k = toolkit.assess_utility(anon_k_df, assessment_type='k_anonymity')
print(f"\nK-Anon Utility: {utility_k}")

# 7. Apply Differential Privacy (Laplace on numerical QIDs)
# Reload original data state if needed (or use original toolkit instance)
toolkit_dp = PrivacyToolkit(df) 
toolkit_dp.set_column_types(col_types)

anon_dp_df = toolkit_dp.apply_differential_privacy(method='laplace', epsilon=1.0)
print("\nDifferentially Private Data:")
print(anon_dp_df.head())

# 8. Assess DP Utility (optional - compare specific query)
def calculate_average_age(dataframe):
    return dataframe['Age'].mean()

utility_dp = toolkit_dp.assess_utility(
    anon_dp_df, 
    assessment_type='differential_privacy', 
    query_function=calculate_average_age
)
print(f"\nDP Utility (Avg Age Query): {utility_dp}")

```

## 4. Project Structure

```
privacy_toolkit/
├── assets/                  # Data files (e.g., synthetic_patient_data.csv)
├── src/                     # Source code for the toolkit
│   ├── modules/             # Individual components (data loading, k-anon, dp, etc.)
│   │   ├── data_loader.py
│   │   ├── data_validator.py
│   │   ├── k_anonymity.py
│   │   ├── differential_privacy.py
│   │   ├── risk_assessment.py
│   │   ├── utility_assessment.py
│   │   └── helpers.py
│   └── __init__.py        # Main PrivacyToolkit class
├── README.md              # This file
              
```



## 5. Features

*   **Data Loading:** Supports loading data from CSV files and Pandas DataFrames.
*   **Column Role Definition:** Specify identifier, quasi-identifier, sensitive, and non-sensitive columns.
*   **K-Anonymity:** Implements the Mondrian algorithm for generalization-based k-anonymity.
*   **Differential Privacy:** Implements the Laplace mechanism for adding noise to numerical columns.
*   **Risk Assessment:** Calculates initial k-anonymity of the dataset.
*   **Utility Assessment:** 
    *   For K-Anonymity: Discernibility Metric (DM), Average Equivalence Class Size (CAVG), Normalized Certainty Penalty (NCP).
    *   For Differential Privacy: Compares query accuracy (e.g., mean, count) between original and anonymized data.


