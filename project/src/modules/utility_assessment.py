
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Union, Callable, Any

class UtilityAssessmentError(Exception):
    
    pass

class UtilityAssessor:
    

    def __init__(self, df_original: pd.DataFrame, df_anonymized: pd.DataFrame, quasi_identifiers: List[str], col_types: Dict[str, str]):

        if not isinstance(df_original, pd.DataFrame) or df_original.empty:
            raise UtilityAssessmentError("Original DataFrame must be a non-empty Pandas DataFrame.")
        if not isinstance(df_anonymized, pd.DataFrame) or df_anonymized.empty:
            raise UtilityAssessmentError("Anonymized DataFrame must be a non-empty Pandas DataFrame.")
        
        if len(df_original) != len(df_anonymized):
            print(f"Warning: Original ({len(df_original)} rows) and anonymized ({len(df_anonymized)} rows) DataFrames have different lengths. Metrics might be affected.")
            

        if not quasi_identifiers or not all(qid in df_original.columns and qid in df_anonymized.columns for qid in quasi_identifiers):
            raise UtilityAssessmentError("Invalid or missing quasi-identifiers in one or both DataFrames.")
        if not col_types or not all(qid in col_types for qid in quasi_identifiers):
             raise UtilityAssessmentError("Column types dictionary is missing or incomplete for QIDs.")

        self.df_original = df_original
        self.df_anonymized = df_anonymized
        self.quasi_identifiers = quasi_identifiers
        
        self.col_types = {qid: col_types.get(qid, self._infer_type(df_original, qid)) for qid in quasi_identifiers}
        self.equivalence_classes = None 

    def _infer_type(self, df: pd.DataFrame, col: str) -> str:
        
        if pd.api.types.is_numeric_dtype(df[col]):
           
            return 'numerical'
        else:
            
            return 'categorical'

    def _get_equivalence_classes(self) -> pd.Series:
        
        if self.equivalence_classes is None:
            try:
               
                qids_in_anon = [qid for qid in self.quasi_identifiers if qid in self.df_anonymized.columns]
                if not qids_in_anon:
                     raise UtilityAssessmentError("No QIDs found in the anonymized DataFrame for grouping.")

                
                anon_qids_str = self.df_anonymized[qids_in_anon].astype(str)
                self.equivalence_classes = anon_qids_str.groupby(qids_in_anon).size()

                if self.equivalence_classes.empty:
                     print("Warning: No equivalence classes formed in the anonymized data.")
                     
                     return pd.Series(dtype=int)

            except Exception as e:
                raise UtilityAssessmentError(f"Error calculating equivalence classes on anonymized data: {e}") from e
        return self.equivalence_classes

    

    def discernibility_metric(self) -> float:

        eq_classes = self._get_equivalence_classes()
        if eq_classes.empty:
            return np.nan
        dm = (eq_classes ** 2).sum()
        
        return float(dm)

    def average_equivalence_class_size(self) -> float:
 
        eq_classes = self._get_equivalence_classes()
        if eq_classes.empty or len(eq_classes) == 0:
            return np.nan

        total_records = len(self.df_anonymized)
        num_classes = len(eq_classes)
        cavg = total_records / num_classes
        
        return float(cavg)

    def normalized_certainty_penalty(self, global_spans: Optional[Dict[str, float]] = None) -> float:

        if global_spans is None:
            global_spans = self._calculate_global_spans()

        total_penalty = 0.0
        num_qids = len(self.quasi_identifiers)
        if num_qids == 0:
            return 0.0 

        try:
            
            qids_in_anon = [qid for qid in self.quasi_identifiers if qid in self.df_anonymized.columns]
            if not qids_in_anon:
                raise UtilityAssessmentError("No QIDs found in anonymized data for NCP calculation.")

            
            anon_qids_str = self.df_anonymized[qids_in_anon].astype(str)
            grouped = anon_qids_str.groupby(qids_in_anon)

            for name, group in grouped:
                group_size = len(group)
                partition_penalty = 0.0
                
                generalized_values = group.iloc[0]

                for qid in qids_in_anon:
                    global_span = global_spans.get(qid, 1.0)
                    if global_span <= 0: continue 

                    gen_val_str = str(generalized_values[qid]) 
                    qid_penalty = 0.0

                   
                    if self.col_types[qid] == 'numerical':
                      
                        try:
                            
                            if gen_val_str.startswith('[') and '-' in gen_val_str and gen_val_str.endswith(']'):
                                
                                parts = gen_val_str.strip('[]').split('-')
                                qid_min = float(parts[0])
                                qid_max = float(parts[1])
                                qid_penalty = (qid_max - qid_min) / global_span
                            else:
                                
                                qid_penalty = 0.0 
                        except (ValueError, IndexError):
                             
                             qid_penalty = 0.0
                   
                    elif self.col_types[qid] == 'categorical':
                        
                        try:
                            
                            if gen_val_str.startswith('{') and gen_val_str.endswith('}'):
                                
                                num_categories_in_group = len(gen_val_str.strip('{}').split(','))
                               
                                if global_span > 1:
                                     qid_penalty = (num_categories_in_group - 1) / (global_span - 1)
                                else: qid_penalty = 0.0 
                            elif isinstance(gen_val_str, str):
                                qid_penalty = 0.0
                            else:
                                
                                qid_penalty = 0.0
                        except Exception as e:
                            
                            qid_penalty = 0.0

                    partition_penalty += max(0.0, min(1.0, qid_penalty)) 

                
                total_penalty += group_size * partition_penalty

            
            ncp = total_penalty / (len(self.df_anonymized) * num_qids) if len(self.df_anonymized) > 0 else np.nan
           
            return float(ncp)

        except Exception as e:
            raise UtilityAssessmentError(f"Error calculating NCP: {e}") from e

    def _calculate_global_spans(self) -> Dict[str, float]:
       
        spans = {}
        for qid in self.quasi_identifiers:
            if qid not in self.df_original.columns:
                 continue
        
            if self.col_types[qid] == 'numerical':
                spans[qid] = self.df_original[qid].max() - self.df_original[qid].min()
            
            elif self.col_types[qid] == 'categorical':
                spans[qid] = self.df_original[qid].nunique()
            else:
                spans[qid] = 0
            
            if spans.get(qid, 0) == 0:
                spans[qid] = 1.0 
        return spans

 

    def compare_query_accuracy(self, query_func: Callable[[pd.DataFrame], Any], *args, **kwargs) -> Dict[str, Any]:
     
        try:
            original_result = query_func(self.df_original, *args, **kwargs)
        except Exception as e:
            raise UtilityAssessmentError(f"Error executing query function on original data: {e}") from e

        try:
            anonymized_result = query_func(self.df_anonymized, *args, **kwargs)
        except Exception as e:
            raise UtilityAssessmentError(f"Error executing query function on anonymized data: {e}") from e

      
        results = {
            'original_result': original_result,
            'anonymized_result': anonymized_result
        }

       
        if isinstance(original_result, (int, float)) and isinstance(anonymized_result, (int, float)):
          
            results['absolute_error'] = abs(original_result - anonymized_result)
            if original_result != 0:
                 results['relative_error'] = abs(original_result - anonymized_result) / abs(original_result)
            else:
                 results['relative_error'] = np.inf if anonymized_result != 0 else 0.0

       
        return results

if __name__ == '__main__':
    data_orig = {
        'Age': [25, 28, 22, 35, 32, 40, 45, 42],
        'ZipCode': [10001, 10002, 10001, 10003, 10002, 10004, 10003, 10004],
        'Gender': ['M', 'F', 'M', 'F', 'M', 'F', 'M', 'F'],
        'Salary': [50000, 60000, 52000, 75000, 65000, 80000, 90000, 85000]
    }
    df_orig = pd.DataFrame(data_orig)
    data_anon_k = {
        'Age': ['[22-28]', '[22-28]', '[22-28]', '[32-40]', '[32-40]', '[32-40]', '[42-45]', '[42-45]'],
        'ZipCode': ['{10001,10002}', '{10001,10002}', '{10001,10002}', '{10002,10003,10004}', '{10002,10003,10004}', '{10002,10003,10004}', '{10003,10004}', '{10003,10004}'],
        'Gender': ['{F,M}', '{F,M}', '{F,M}', '{F,M}', '{F,M}', '{F,M}', '{F,M}', '{F,M}'],
        'Salary': [50000, 60000, 52000, 75000, 65000, 80000, 90000, 85000] # SA not anonymized here
    }
    df_anon_k = pd.DataFrame(data_anon_k)
    data_anon_dp = data_orig.copy()
    np.random.seed(42)
    data_anon_dp['Salary'] = data_anon_dp['Salary'] + np.random.laplace(0, 10000, size=len(data_anon_dp))
    df_anon_dp = pd.DataFrame(data_anon_dp)

    
    quasi_ids = ['Age', 'ZipCode', 'Gender']
    col_types_def = {'Age': 'numerical', 'ZipCode': 'categorical', 'Gender': 'categorical', 'Salary': 'numerical'}

    print("--- Initializing Utility Assessor (K-Anonymity) ---")
    try:
        assessor_k = UtilityAssessor(df_orig, df_anon_k, quasi_ids, col_types_def)

        print("\n--- Calculating K-Anon Utility Metrics ---")
        dm = assessor_k.discernibility_metric()
        cavg = assessor_k.average_equivalence_class_size()
        ncp = assessor_k.normalized_certainty_penalty()
        print(f"DM: {dm}, CAVG: {cavg:.2f}, NCP: {ncp:.4f}")

    except UtilityAssessmentError as e:
        print(f"An error occurred during K-Anon assessment: {e}")

    print("\n--- Initializing Utility Assessor (Differential Privacy) ---")
    try:
        assessor_dp = UtilityAssessor(df_orig, df_anon_dp, quasi_ids, col_types_def)

        print("\n--- Comparing Query Accuracy (DP) ---")
       
        def mean_salary(df):
            if 'Salary' in df.columns and pd.api.types.is_numeric_dtype(df['Salary']):
                return df['Salary'].mean()
            return np.nan

        accuracy_results_mean = assessor_dp.compare_query_accuracy(mean_salary)
        print(f"Mean Salary Query Results: {accuracy_results_mean}")

        
        def count_gender_m(df):
            if 'Gender' in df.columns:
                return (df['Gender'] == 'M').sum()
            return 0
            
        accuracy_results_count = assessor_dp.compare_query_accuracy(count_gender_m)
        print(f"Count Gender='M' Query Results: {accuracy_results_count}")

    except UtilityAssessmentError as e:
        print(f"An error occurred during DP assessment: {e}")
    except Exception as e:
        
        print(f"An unexpected error occurred during DP testing: {e}")

