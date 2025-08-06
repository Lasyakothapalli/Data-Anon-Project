import pandas as pd
from typing import List, Dict, Optional

class RiskAssessmentError(Exception):
   
    pass

class RiskAssessor:
   

    def __init__(self, df: pd.DataFrame, quasi_identifiers: List[str]):
        
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise RiskAssessmentError("Input must be a non-empty Pandas DataFrame.")
        if not quasi_identifiers or not all(qid in df.columns for qid in quasi_identifiers):
            raise RiskAssessmentError("Invalid or missing quasi-identifiers.")

        self.df = df
        self.quasi_identifiers = quasi_identifiers

    def calculate_initial_k(self) -> int:
        
        if not self.quasi_identifiers:
            
            return 0 

       
        df_complete_qids = self.df.dropna(subset=self.quasi_identifiers)

        if df_complete_qids.empty:
            
            return 0

        try:
           
            equivalence_classes = df_complete_qids.groupby(self.quasi_identifiers).size()

            if equivalence_classes.empty:
               
                return 0

            min_k = equivalence_classes.min()
            
            return int(min_k)
        except Exception as e:
            raise RiskAssessmentError(f"Error calculating initial k-anonymity: {e}") from e

    def identify_high_risk_records(self, threshold_k: int = 1) -> pd.DataFrame:
       
        if not self.quasi_identifiers:
            
            return pd.DataFrame(columns=self.df.columns)

        if threshold_k < 1:
            raise RiskAssessmentError("threshold_k must be at least 1.")

        try:
            
            df_complete_qids = self.df.dropna(subset=self.quasi_identifiers)
            if df_complete_qids.empty:
                return pd.DataFrame(columns=self.df.columns)

            
            eq_counts = df_complete_qids.groupby(self.quasi_identifiers).transform("size")
           
            high_risk_df = df_complete_qids[eq_counts <= threshold_k]

            
            return high_risk_df

        except Exception as e:
            raise RiskAssessmentError(f"Error identifying high-risk records: {e}") from e


if __name__ == '__main__':
    data = {
        'Age': [25, 30, 25, 35, 30, 40, 25, 60, 60, None],
        'ZipCode': ['12345', '54321', '12345', '67890', '54321', '12345', '12345', '99999', '99999', '12345'],
        'Gender': ['M', 'F', 'M', 'F', 'F', 'M', 'M', 'F', 'F', 'M'],
        'Condition': ['Flu', 'Cold', 'Flu', 'Healthy', 'Cold', 'Flu', 'Covid', 'Healthy', 'Cold', 'Flu']
    }
    df = pd.DataFrame(data)
    quasi_ids = ['Age', 'ZipCode', 'Gender']

    print("--- Initializing Risk Assessor ---")
    try:
        assessor = RiskAssessor(df, quasi_ids)

        print("\n--- Calculating Initial K --- ")
        initial_k = assessor.calculate_initial_k()
        print(f"Initial k = {initial_k}")

        print("\n--- Identifying High Risk Records (k=1) --- ")
        high_risk_1 = assessor.identify_high_risk_records(threshold_k=1)
        print(f"Found {len(high_risk_1)} records with k=1:")
        if not high_risk_1.empty:
            print(high_risk_1)
        else:
            print("(None)")

        print("\n--- Identifying High Risk Records (k=2) --- ")
        high_risk_2 = assessor.identify_high_risk_records(threshold_k=2)
        print(f"Found {len(high_risk_2)} records with k<=2:")
        if not high_risk_2.empty:
            print(high_risk_2)
        else:
            print("(None)")

    except RiskAssessmentError as e:
        print(f"An error occurred: {e}")
    except Exception as e:
        print(f"An unexpected error occurred during testing: {e}")

