import os
import pandas as pd
import numpy as np


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_ROOT = SCRIPT_DIR 



import sys
sys.path.append(PROJECT_ROOT) 

try:
    from src import PrivacyToolkit
    from src.modules.helpers import format_dataframe_for_display
except ImportError as e:
    print(f"Error: Could not import PrivacyToolkit: {e}")
    print("Please ensure you are running this script from the project root directory" 
          " or that the src directory is in your Python path.")
    exit(1)


DATA_FILE_PATH = os.path.join(PROJECT_ROOT, "assets", "synthetic_patient_data.csv")
K_VALUE = 5
EPSILON_VALUE = 1.0

COLUMN_TYPES = {
    "Age": "numerical",
    "ZipCode": "categorical", 
    "Gender": "categorical",
    "Nationality": "categorical",
    "Condition": "sensitive",
    "PatientID": "identifier",
    "VisitsLastYear": "numerical" 
}

DP_LAPLACE_COLUMNS = ["Age", "VisitsLastYear"]
SENSITIVITIES = {
    "Age": 67.0,
    "VisitsLastYear": 50.0
}

def run_demo():
    """Executes the main demonstration workflow."""
    print("=======================================")
    print("=== Privacy Toolkit Demonstration ===")
    print("=======================================")

    # --- 1. Load Data ---
    print("\n--- 1. Loading Data ---")
    if not os.path.exists(DATA_FILE_PATH):
        print(f"Error: Data file not found at {DATA_FILE_PATH}")
        print("Please run generate_data.py first.")
        return
    try:
        # Initialize toolkit with the data path
        toolkit = PrivacyToolkit(DATA_FILE_PATH)
        print("Original Data Snippet:")
        toolkit.display_data(which="original", max_rows=5, max_cols=8)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # --- 2. Set Column Types & Identify Roles ---
    print("\n--- 2. Setting Column Types & Identifying Roles ---")
    try:
        toolkit.set_column_types(COLUMN_TYPES)
        # QIDs are inferred within set_column_types based on non-identifier/sensitive roles
        print(f"Using Quasi-Identifiers: {toolkit.quasi_identifiers}")
        print(f"Using Sensitive Attribute: {toolkit.sensitive_attribute}")
    except Exception as e:
        print(f"Error setting column types: {e}")
        return

    # --- 3. Risk Assessment (Original Data) ---
    print("\n--- 3. Risk Assessment (Original Data) ---")
    try:
        risk_metrics = toolkit.get_risk_assessment()
        print(f"Initial Risk Assessment Metrics: {risk_metrics}")
    except Exception as e:
        print(f"Error during risk assessment: {e}")

    # --- 4. Apply K-Anonymity ---
    print(f"\n--- 4. Applying K-Anonymity (k={K_VALUE}) ---")
    try:
        toolkit.apply_k_anonymity(k=K_VALUE)
        print("K-Anonymized Data Snippet:")
        toolkit.display_data(which="anonymized", max_rows=5, max_cols=8)
    except Exception as e:
        print(f"Error applying K-Anonymity: {e}")

    # --- 5. Utility Assessment (K-Anonymized Data) ---
    print("\n--- 5. Utility Assessment (K-Anonymized Data) ---")
    if toolkit.get_anonymized_data() is not None:
        try:
            # Call get_utility_assessment without query_function for K-Anon
            utility_metrics_k = toolkit.get_utility_assessment()
            print(f"K-Anonymity Utility Metrics: {utility_metrics_k}")
        except Exception as e:
            print(f"Error during K-Anonymity utility assessment: {e}")
    else:
        print("Skipping K-Anonymity utility assessment as anonymized data is not available.")

    # --- 6. Apply Differential Privacy (Laplace) ---
    # Re-initialize toolkit for DP demo on original data
    print(f"\n--- 6. Applying Differential Privacy (Laplace, epsilon={EPSILON_VALUE}) ---")
    try:
        toolkit_dp = PrivacyToolkit(DATA_FILE_PATH)
        toolkit_dp.set_column_types(COLUMN_TYPES)
        
        print(f"Applying Laplace mechanism to columns: {DP_LAPLACE_COLUMNS}")
        toolkit_dp.apply_differential_privacy(
            epsilon=EPSILON_VALUE,
            method="laplace",
            columns_to_anonymize=DP_LAPLACE_COLUMNS,
            sensitivity=SENSITIVITIES
        )
        print("Differentially Private (Laplace) Data Snippet:")
        toolkit_dp.display_data(which="anonymized", max_rows=5, max_cols=8)
    except Exception as e:
        print(f"Error applying Differential Privacy: {e}")
        toolkit_dp = None # Ensure toolkit_dp is None if DP fails

    # --- 7. Utility Assessment (DP Data) ---
    print("\n--- 7. Utility Assessment (Differentially Private Data) ---")
    if toolkit_dp and toolkit_dp.get_anonymized_data() is not None:
        try:
            # Call get_utility_assessment without query_function.
            # The method internally calculates default query accuracy (e.g., avg of first numerical QID).
            utility_metrics_dp = toolkit_dp.get_utility_assessment()
            print(f"Differential Privacy Utility Metrics (Default Query): {utility_metrics_dp}")
        except Exception as e:
            print(f"Error during Differential Privacy utility assessment: {e}")
    else:
        print("Skipping Differential Privacy utility assessment as anonymized data is not available.")

    # --- 8. Generate Synthetic Data ---
    print("\n--- 8. Generating Synthetic Data ---")
    try:
        synthetic_data = toolkit.generate_synthetic_data(num_rows=10)
        print("Synthetic Data Snippet:")
        print(synthetic_data.head())
    except Exception as e:
        print(f"Error generating synthetic data: {e}")

    print("\n=======================================")
    print("=== Demonstration Complete          ===")
    print("=======================================")

if __name__ == "__main__":
    run_demo()

