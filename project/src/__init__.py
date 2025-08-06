import pandas as pd
from typing import List, Dict, Optional, Union, Any, Literal


from .modules.data_loader import DataLoader, DataLoaderError
from .modules.data_validator import DataValidator, DataValidationError
from .modules.k_anonymity import MondrianKAnonymizer, AnonymizationError
from .modules.differential_privacy import DifferentialPrivacyAnonymizer, PrivacyError
from .modules.risk_assessment import RiskAssessor, RiskAssessmentError
from .modules.utility_assessment import UtilityAssessor, UtilityAssessmentError
from .modules.helpers import format_dataframe_for_display
from .modules.synthetic_data_generator import SyntheticDataGenerator

class PrivacyToolkit:

    def __init__(self, data: Union[str, pd.DataFrame], **kwargs):
        self.loader = DataLoader()
        self.validator = DataValidator() 
        self.original_df: Optional[pd.DataFrame] = None
        self.anonymized_df: Optional[pd.DataFrame] = None
        self.col_types: Optional[Dict[str, str]] = None
        self.quasi_identifiers: Optional[List[str]] = None
        self.sensitive_attribute: Optional[str] = None

        try:
            if isinstance(data, str):
                self.original_df = self.loader.load_csv(data, **kwargs)
            elif isinstance(data, pd.DataFrame):
                self.original_df = self.loader.load_dataframe(data)
            else:
                raise TypeError("Input data must be a file path (str) or a Pandas DataFrame.")
            
            print("Data loaded successfully.")
           
            self.validator.validate_dataframe(self.original_df)
            
            self.col_types = self.validator.identify_column_types(self.original_df)
            print(f"Initial column types inferred: {self.col_types}")

        except (DataLoaderError, DataValidationError, FileNotFoundError, TypeError) as e:
            print(f"Error during initialization: {e}")
           
            raise RuntimeError(f"Failed to initialize PrivacyToolkit: {e}") from e

    def set_column_types(self, types: Dict[str, Literal["numerical", "categorical", "identifier", "sensitive"]]):
        if self.original_df is None:
             raise RuntimeError("Toolkit not properly initialized. Load data first.")

        sa_count = 0
        temp_col_types = {}
        valid_types = {"numerical", "categorical", "identifier", "sensitive"}
        self.sensitive_attribute = None

        for col, type_val in types.items():
            if col not in self.original_df.columns:
                
                raise ValueError(f"Column '{col}' specified in types not found in the DataFrame.")
            if type_val not in valid_types:
                 
                 raise ValueError(f"Invalid type '{type_val}' for column '{col}'. Valid types are: {valid_types}")
            
            if type_val == "sensitive":
                sa_count += 1
                self.sensitive_attribute = col
                
            else:
                 temp_col_types[col] = type_val

        if sa_count != 1:
            
            raise ValueError(f"Exactly one column must be marked as 'sensitive', found {sa_count}.")

        self.col_types = temp_col_types
        
        self.quasi_identifiers = [col for col, type_val in self.col_types.items() if type_val in ["numerical", "categorical"]]
        
        print(f"Column types updated: {self.col_types}")
        
        print(f"Sensitive Attribute set to: '{self.sensitive_attribute}'")
        print(f"Quasi-identifiers identified: {self.quasi_identifiers}")

    def get_risk_assessment(self) -> Dict[str, Any]:

        if self.original_df is None or self.quasi_identifiers is None:
            raise RuntimeError("Data not loaded or QIDs not set. Call set_column_types first.")
        
        try:
            assessor = RiskAssessor(self.original_df, self.quasi_identifiers)
            initial_k = assessor.calculate_initial_k()
            
            return {"initial_k": initial_k}
        except RiskAssessmentError as e:
            print(f"Error during risk assessment: {e}")
            return {"error": str(e)}

    def apply_k_anonymity(self, k: int) -> None:
   
        if self.original_df is None or self.quasi_identifiers is None or self.col_types is None:
            raise RuntimeError("Data not loaded or QIDs/types not set. Call set_column_types first.")
        
        print(f"\nApplying K-Anonymity with k={k}...")
        try:
            # Pass only the QID types needed by the anonymizer
            qid_types = {qid: self.col_types[qid] for qid in self.quasi_identifiers}
            anonymizer = MondrianKAnonymizer(self.original_df, k, self.quasi_identifiers, qid_types)
            self.anonymized_df = anonymizer.anonymize()
            print("K-Anonymity applied successfully.")
        except AnonymizationError as e:
            print(f"Error applying K-Anonymity: {e}")# Reset anonymized df on error
            raise 

    def apply_differential_privacy(self, epsilon: float, method: Literal["laplace", "randomized_response"], columns_to_anonymize: List[str], sensitivity: Optional[Dict[str, float]] = None) -> None:
        
        if self.original_df is None or self.col_types is None:
             raise RuntimeError("Data not loaded or column types not set.")

        print(f"\nApplying Differential Privacy (method={method}, epsilon={epsilon})...")
        try:
            
            dp_anonymizer = DifferentialPrivacyAnonymizer(self.original_df, epsilon, sensitivity, self.col_types)
            
            if method == "laplace":
                self.anonymized_df = dp_anonymizer.apply_laplace_mechanism(columns_to_anonymize)
            elif method == "randomized_response":
                 self.anonymized_df = dp_anonymizer.apply_randomized_response(columns_to_anonymize)
            else:
                raise ValueError(f"Unsupported differential privacy method: {method}")
            
            print(f"Differential Privacy ({method}) applied successfully.")
        except PrivacyError as e:
            print(f"Error applying Differential Privacy: {e}")
            self.anonymized_df = None
            raise

    def get_utility_assessment(self) -> Dict[str, Any]:
       
        if self.original_df is None or self.anonymized_df is None or self.quasi_identifiers is None or self.col_types is None:
            raise RuntimeError("Original or anonymized data missing, or QIDs/types not set.")

        print("\nPerforming Utility Assessment...")
        try:
            
            qid_types = {qid: self.col_types[qid] for qid in self.quasi_identifiers}
            assessor = UtilityAssessor(self.original_df, self.anonymized_df, self.quasi_identifiers, qid_types)
            
            metrics = {}
            
            try:
                 metrics["discernibility_metric"] = assessor.discernibility_metric()
                 metrics["average_equivalence_class_size"] = assessor.average_equivalence_class_size()
                 metrics["normalized_certainty_penalty"] = assessor.normalized_certainty_penalty()
            except UtilityAssessmentError as e:
                 print(f"Could not calculate K-Anon utility metrics (may not be applicable): {e}")
            except Exception as e: 
                 print(f"Unexpected error calculating K-Anon utility metrics: {e}")

            
            numerical_qids = [qid for qid in self.quasi_identifiers if self.col_types[qid] == 'numerical']
            if numerical_qids:
                first_num_qid = numerical_qids[0]
                def query_avg(df): return df[first_num_qid].mean() if pd.api.types.is_numeric_dtype(df[first_num_qid]) else None
                try:
                    accuracy = assessor.compare_query_accuracy(query_avg)
                    metrics[f"accuracy_avg_{first_num_qid}"] = accuracy
                except UtilityAssessmentError as e:
                    print(f"Could not calculate query accuracy for avg({first_num_qid}): {e}")
                except Exception as e:
                    print(f"Unexpected error calculating query accuracy for avg({first_num_qid}): {e}")
            else:
                 print("No numerical QIDs found to perform example query accuracy test.")

            return metrics
        except UtilityAssessmentError as e:
            print(f"Error during utility assessment: {e}")
            return {"error": str(e)}

    def get_anonymized_data(self) -> Optional[pd.DataFrame]:
       
        return self.anonymized_df

    def display_data(self, which: Literal["original", "anonymized"] = "anonymized", max_rows: int = 10, max_cols: int = 10):
       
        df_to_show = None
        if which == "original":
            df_to_show = self.original_df
            title = "Original Data"
        elif which == "anonymized":
            df_to_show = self.anonymized_df
            title = "Anonymized Data"
        else:
            print("Invalid value for 'which'. Choose 'original' or 'anonymized'.")
            return

        print(f"\n--- {title} --- ")
        if df_to_show is None:
            print("(Data not available)")
        else:
            print(format_dataframe_for_display(df_to_show, max_rows, max_cols))

    def generate_synthetic_data(self, num_rows: int, column_types: Optional[Dict[str, str]] = None) -> pd.DataFrame:
        if self.original_df is None:
            raise RuntimeError("Data not loaded. Load data first.")
        
        generator = SyntheticDataGenerator(self.original_df)
        synthetic_data = generator.generate_statistical_synthetic_data(num_rows, column_types)
        print(f"Synthetic data generated with {num_rows} rows.")
        return synthetic_data

