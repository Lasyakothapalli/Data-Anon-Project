import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Union

class PrivacyError(Exception):
   
    pass

class DifferentialPrivacyAnonymizer:
    
    def __init__(self, df: pd.DataFrame, epsilon: float, sensitivity: Optional[Dict[str, float]] = None, col_types: Optional[Dict[str, str]] = None):
        
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise PrivacyError("Input must be a non-empty Pandas DataFrame.")
        if not isinstance(epsilon, (int, float)) or epsilon <= 0:
            raise PrivacyError(f"Epsilon must be a positive number, got {epsilon}.")

        self.df = df.copy() 
        self.epsilon = epsilon
        self.sensitivity = sensitivity if sensitivity is not None else {}
        self.col_types = col_types if col_types is not None else self._infer_col_types()

        
        for col in self.sensitivity:
            if col not in self.df.columns:
               
                raise PrivacyError(f"Column '{col}' provided in sensitivity not found in DataFrame.")

    def _infer_col_types(self) -> Dict[str, str]:
        """Basic inference of column types if not provided."""
        types = {}
        for col in self.df.columns:
            if pd.api.types.is_numeric_dtype(self.df[col]):
                
                types[col] = 'numerical'
            else:
                
                types[col] = 'categorical'

        return types

    def _estimate_sensitivity(self, col: str) -> float:

        
        if self.col_types.get(col) != 'numerical':
           
            raise PrivacyError(f"Cannot automatically estimate sensitivity for non-numerical column '{col}'. Please provide it.")

        
        col_min = self.df[col].min()
        col_max = self.df[col].max()
        if pd.isna(col_min) or pd.isna(col_max):
             
             raise PrivacyError(f"Cannot estimate sensitivity for column '{col}' with NaN min/max values.")
        estimated_sens = col_max - col_min
       
        return max(estimated_sens, 1e-6)

    def _get_sensitivity(self, col: str) -> float:
       
        if col in self.sensitivity:
            return self.sensitivity[col]
        else:
            
            estimated = self._estimate_sensitivity(col)
            self.sensitivity[col] = estimated 
            return estimated

    def apply_laplace_mechanism(self, columns: List[str]) -> pd.DataFrame:
       
        if not columns:
            raise PrivacyError("No columns specified for Laplace mechanism.")

        
        if len(columns) == 0:
             return self.df 
        epsilon_per_col = self.epsilon / len(columns)
        if epsilon_per_col <= 0:
            raise PrivacyError("Epsilon budget is too small for the number of columns.")

        anonymized_df = self.df.copy()

        for col in columns:
            if col not in self.df.columns:
               
                raise PrivacyError(f"Column '{col}' not found in DataFrame.")
            
            if self.col_types.get(col) != 'numerical':
               
                raise PrivacyError(f"Laplace mechanism can only be applied to numerical columns. '{col}' is not numerical.")

            sensitivity = self._get_sensitivity(col)
            if sensitivity <= 0:

                 raise PrivacyError(f"Sensitivity for column '{col}' must be positive, got {sensitivity}.")

            
            scale = sensitivity / epsilon_per_col

            
            noise = np.random.laplace(loc=0.0, scale=scale, size=len(anonymized_df))

            anonymized_df[col] = pd.to_numeric(anonymized_df[col], errors='coerce')
            anonymized_df[col] = anonymized_df[col] + noise
 
        return anonymized_df

    def apply_randomized_response(self, columns: List[str]) -> pd.DataFrame:
      
        if not columns:
            raise PrivacyError("No columns specified for Randomized Response.")

        
        if len(columns) == 0:
            return self.df
        epsilon_per_col = self.epsilon / len(columns)
        if epsilon_per_col <= 0:
            raise PrivacyError("Epsilon budget is too small for the number of columns.")

        anonymized_df = self.df.copy()

        for col in columns:
            if col not in self.df.columns:
                
                raise PrivacyError(f"Column '{col}' not found in DataFrame.")
            
            if self.col_types.get(col) != 'categorical':
               
                raise PrivacyError(f"Randomized Response here is intended for categorical columns. '{col}' is not.")

            unique_values = anonymized_df[col].dropna().unique()
            if len(unique_values) > 2:
                 
                 pass 

            
            p = np.exp(epsilon_per_col) / (np.exp(epsilon_per_col) + 1)
            
            q = 1 / (np.exp(epsilon_per_col) + 1)

            
            original_col = anonymized_df[col].copy()
            flipped_col = anonymized_df[col].copy()

           
            if len(unique_values) <= 1:
                
                 continue 

            if len(unique_values) == 2:
                val1, val2 = unique_values[0], unique_values[1]
                
                if pd.isna(val1):
                    flipped_col = np.where(original_col.isna(), val2, val1)
                elif pd.isna(val2):
                    flipped_col = np.where(original_col.isna(), val1, val2)
                else:
                    flipped_col = np.where(original_col == val1, val2, val1)
            else: 
                categories = list(unique_values)
                for i in range(len(flipped_col)):
                    current_val = flipped_col[i]
                    
                    if pd.isna(current_val):
                        possible_flips = [cat for cat in categories if not pd.isna(cat)]
                    else:
                        possible_flips = [cat for cat in categories if cat != current_val]
                        
                    if possible_flips:
                        flipped_col[i] = np.random.choice(possible_flips)
                   

           
            should_flip = np.random.rand(len(anonymized_df)) > p
           
            anonymized_df[col] = np.where(should_flip, flipped_col, original_col)

        return anonymized_df


if __name__ == '__main__':
   
    data = {
        'Age': [25, 30, 35, 40, 45, 50, 55, 60],
        'Salary': [50000, 60000, 75000, 90000, 110000, 130000, 150000, 170000],
        'HasLoan': ['Yes', 'No', 'Yes', 'No', 'Yes', 'No', 'Yes', 'No'],
        'Department': ['HR', 'Eng', 'Eng', 'Sales', 'HR', 'Eng', 'Sales', 'Sales']
    }
    df = pd.DataFrame(data)

    epsilon_total = 1.0

    sensitivities = {'Age': 100.0, 'Salary': 200000.0}
    col_types_def = {'Age': 'numerical', 'Salary': 'numerical', 'HasLoan': 'categorical', 'Department': 'categorical'}

    print("--- Initializing DP Anonymizer ---")
    try:
        dp_anonymizer = DifferentialPrivacyAnonymizer(df, epsilon_total, sensitivities, col_types_def)

        print("\n--- Applying Laplace Mechanism --- ")
        numerical_cols = ['Age', 'Salary']
        laplace_df = dp_anonymizer.apply_laplace_mechanism(numerical_cols)
        print("Original Data (Numerical):")
        print(df[numerical_cols].head())
        print("Laplace Anonymized Data (Numerical):")
        print(laplace_df[numerical_cols].head())

      
        dp_anonymizer_rr = DifferentialPrivacyAnonymizer(df, epsilon_total, sensitivities, col_types_def)
        print("\n--- Applying Randomized Response --- ")
        categorical_cols = ['HasLoan', 'Department']
        rr_df = dp_anonymizer_rr.apply_randomized_response(categorical_cols)
        print("Original Data (Categorical):")
        print(df[categorical_cols].head())
        print("Randomized Response Anonymized Data (Categorical):")
        print(rr_df[categorical_cols].head())

    except PrivacyError as e:
        print(f"An error occurred: {e}")
    except Exception as e:
        print(f"An unexpected error occurred during testing: {e}")

