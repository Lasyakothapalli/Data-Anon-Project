import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Any, Optional

class DataValidationError(Exception):
    
    pass

class DataValidator:
   

    def __init__(self, max_unique_categorical: int = 50):
       
        self.max_unique_categorical = max_unique_categorical

    def validate_dataframe(self, df: pd.DataFrame) -> None:
        
        if not isinstance(df, pd.DataFrame):
            raise DataValidationError("Input must be a Pandas DataFrame.")
        if df.empty:
            raise DataValidationError("Input DataFrame cannot be empty.")
        if df.columns.has_duplicates:
            duplicates = df.columns[df.columns.duplicated()].tolist()
            raise DataValidationError(f"DataFrame contains duplicate column names: {duplicates}")
        

    def identify_column_types(self, df: pd.DataFrame, force_types: Optional[Dict[str, str]] = None) -> Dict[str, str]:
       
        self.validate_dataframe(df)
        col_types = {}
        forced_types = force_types or {}

       
        valid_forced_types = {"numerical", "categorical", "identifier"}
        for col, ftype in forced_types.items():
            if col not in df.columns:
                
                raise DataValidationError(f"Column '{col}' specified in force_types not found in DataFrame.")
            if ftype not in valid_forced_types:
                
                raise DataValidationError(f"Invalid forced type '{ftype}' for column '{col}'. Valid types are: {valid_forced_types}")

        for col in df.columns:
            if col in forced_types:
                col_types[col] = forced_types[col]
                continue

            dtype = df[col].dtype
            unique_count = df[col].nunique(dropna=False)

            if pd.api.types.is_numeric_dtype(dtype):
              
                if unique_count == len(df) or unique_count > self.max_unique_categorical * 2: 
                     col_types[col] = 'identifier'
                else:
                    col_types[col] = 'numerical'
            elif pd.api.types.is_string_dtype(dtype) or pd.api.types.is_categorical_dtype(dtype) or pd.api.types.is_object_dtype(dtype):
                if unique_count <= self.max_unique_categorical:
                    col_types[col] = 'categorical'
                else:
                    
                    col_types[col] = 'identifier'
            elif pd.api.types.is_datetime64_any_dtype(dtype) or pd.api.types.is_timedelta64_dtype(dtype):
                 
                 col_types[col] = 'categorical'
            else:
                
                col_types[col] = 'categorical'

       
        return col_types

    def check_missing_values(self, df: pd.DataFrame) -> Dict[str, int]:
      
        self.validate_dataframe(df)
        missing_counts = df.isnull().sum()
        missing_dict = missing_counts[missing_counts > 0].to_dict()
        
        return missing_dict

    def validate_anonymization_params(
        self,
        df: pd.DataFrame,
        k: Optional[int] = None,
        quasi_identifiers: Optional[List[str]] = None,
        sensitive_attribute: Optional[str] = None,
        epsilon: Optional[float] = None
    ) -> None:
       
        self.validate_dataframe(df)

        if k is not None:
            if not isinstance(k, int) or k < 1:
                raise DataValidationError(f"k must be a positive integer, got {k}.")

        if quasi_identifiers is not None:
            if not isinstance(quasi_identifiers, list) or not quasi_identifiers:
                raise DataValidationError("quasi_identifiers must be a non-empty list of column names.")
            for qid in quasi_identifiers:
                if qid not in df.columns:
                   
                    raise DataValidationError(f"Quasi-identifier column '{qid}' not found in DataFrame.")

        if sensitive_attribute is not None:
            if not isinstance(sensitive_attribute, str) or not sensitive_attribute:
                 raise DataValidationError("sensitive_attribute must be a non-empty string.")
            if sensitive_attribute not in df.columns:
               
                raise DataValidationError(f"Sensitive attribute column '{sensitive_attribute}' not found in DataFrame.")
            if quasi_identifiers and sensitive_attribute in quasi_identifiers:
                
                raise DataValidationError(f"Sensitive attribute '{sensitive_attribute}' cannot also be a quasi-identifier.")

        if epsilon is not None:
            if not isinstance(epsilon, (int, float)) or epsilon <= 0:
                raise DataValidationError(f"Epsilon must be a positive number, got {epsilon}.")

       
if __name__ == '__main__':
    validator = DataValidator()
    data = {
        'UserID': [101, 102, 103, 104, 105, 106],
        'Age': [25, 30, 25, 35, 30, 40],
        'ZipCode': ['12345', '54321', '12345', '67890', '54321', '12345'],
        'Salary': [50000, 60000, 52000, 75000, 65000, np.nan], # Added NaN
        'Condition': ['Flu', 'Cold', 'Flu', 'Healthy', 'Cold', 'Flu'],
        'JoinDate': pd.to_datetime(['2023-01-15', '2022-05-20', '2023-01-15', '2021-11-30', '2022-05-20', '2023-08-10'])
    }
    test_df = pd.DataFrame(data)

    print("\n--- Testing Basic Validation ---")
    try:
        validator.validate_dataframe(test_df)
        
    except DataValidationError as e:
        print(f"Caught UNEXPECTED error: {e}") 
    try:
        validator.validate_dataframe(test_df.rename(columns={'Age': 'ZipCode'})) # Test duplicate cols
    except DataValidationError as e:
        print(f"Caught expected error for duplicate columns: {e}")

    print("\n--- Testing Column Type Identification ---")
    col_types = validator.identify_column_types(test_df)
    print(f"Auto-identified types: {col_types}")
    forced_types = {'UserID': 'identifier', 'Age': 'numerical', 'ZipCode': 'categorical', 'Salary': 'numerical'}
    col_types_forced = validator.identify_column_types(test_df, force_types=forced_types)
    print(f"Forced types: {col_types_forced}")
    try:
        validator.identify_column_types(test_df, force_types={'NonExistent': 'numerical'})
    except DataValidationError as e:
        print(f"Caught expected error for non-existent forced column: {e}")
    try:
        validator.identify_column_types(test_df, force_types={'Age': 'invalid_type'})
    except DataValidationError as e:
        print(f"Caught expected error for invalid forced type: {e}")

    print("\n--- Testing Missing Value Check ---")
    missing = validator.check_missing_values(test_df)
    print(f"Missing values found: {missing}")
    missing_clean = validator.check_missing_values(test_df.drop(columns=['Salary']))
    print(f"Missing values found (Salary dropped): {missing_clean}")

    print("\n--- Testing Anonymization Param Validation ---")
    qids = ['Age', 'ZipCode']
    sa = 'Condition'
    validator.validate_anonymization_params(test_df, k=5, quasi_identifiers=qids, sensitive_attribute=sa, epsilon=0.1)
    print("Validation passed for valid params.")
    try:
        validator.validate_anonymization_params(test_df, k=0)
    except DataValidationError as e:
        print(f"Caught expected error for invalid k: {e}")
    try:
        validator.validate_anonymization_params(test_df, quasi_identifiers=['Age', 'NonExistent'])
    except DataValidationError as e:
        print(f"Caught expected error for non-existent QID: {e}")
    try:
        validator.validate_anonymization_params(test_df, quasi_identifiers=qids, sensitive_attribute='Age')
    except DataValidationError as e:
        print(f"Caught expected error for SA in QID: {e}")
    try:
        validator.validate_anonymization_params(test_df, epsilon=-0.5)
    except DataValidationError as e:
        print(f"Caught expected error for invalid epsilon: {e}")

