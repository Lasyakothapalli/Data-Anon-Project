
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Union, Tuple

class AnonymizationError(Exception):
 
    pass

class Partition:
    
    def __init__(self, df: pd.DataFrame, lower_bounds: pd.Series, upper_bounds: pd.Series):
        self.df = df
        self.lower_bounds = lower_bounds
        self.upper_bounds = upper_bounds
        self.allow_split = True 

    def __len__(self) -> int:
        return len(self.df)

    def get_spans(self, quasi_identifiers: List[str], col_types: Dict[str, str], global_spans: Dict[str, float]) -> Dict[str, float]:
   
        spans = {}
        for qid in quasi_identifiers:
            if col_types[qid] == 'numerical':
                span = self.upper_bounds[qid] - self.lower_bounds[qid]
            elif col_types[qid] == 'categorical':

                span = len(self.df[qid].unique())
            else: 
                 span = 0

           
            global_span = global_spans.get(qid, 1.0) 
            if global_span > 0:
                spans[qid] = span / global_span
            else:
                spans[qid] = 0.0 
        return spans

class MondrianKAnonymizer:
    

    def __init__(self, df: pd.DataFrame, k: int, quasi_identifiers: List[str], col_types: Dict[str, str]):

        if not isinstance(df, pd.DataFrame) or df.empty:
            raise AnonymizationError("Input must be a non-empty Pandas DataFrame.")
        if not isinstance(k, int) or k < 1:
            raise AnonymizationError(f"k must be a positive integer, got {k}.")
        if not quasi_identifiers or not all(qid in df.columns for qid in quasi_identifiers):
            raise AnonymizationError("Invalid or missing quasi-identifiers.")
        if not col_types or not all(qid in col_types for qid in quasi_identifiers):
             raise AnonymizationError("Column types dictionary is missing or incomplete for QIDs.")

        self.df = df.copy() 
        self.k = k
        self.quasi_identifiers = quasi_identifiers
        self.col_types = {qid: col_types[qid] for qid in quasi_identifiers} 
        self.result_partitions: List[Partition] = []
        self.global_spans = self._calculate_global_spans()
        self.global_bounds = self._get_global_bounds()

    def _calculate_global_spans(self) -> Dict[str, float]:
        """Calculate the global span for each quasi-identifier."""
        spans = {}
        for qid in self.quasi_identifiers:
            if self.col_types[qid] == 'numerical':
                spans[qid] = self.df[qid].max() - self.df[qid].min()
            elif self.col_types[qid] == 'categorical':
             
                spans[qid] = self.df[qid].nunique()
            else:
                spans[qid] = 0 
          
            if spans[qid] == 0:
                spans[qid] = 1.0 
        return spans

    def _get_global_bounds(self) -> Tuple[pd.Series, pd.Series]:
         """Get the global min/max bounds for numerical QIDs."""
         lower = pd.Series(index=self.quasi_identifiers, dtype=float)
         upper = pd.Series(index=self.quasi_identifiers, dtype=float)
         for qid in self.quasi_identifiers:
             if self.col_types[qid] == 'numerical':
                 lower[qid] = self.df[qid].min()
                 upper[qid] = self.df[qid].max()
            
         return lower, upper

    def _choose_dimension(self, partition: Partition) -> Optional[str]:
        
        spans = partition.get_spans(self.quasi_identifiers, self.col_types, self.global_spans)
       
        valid_spans = {qid: span for qid, span in spans.items() if self._can_split_dimension(partition, qid)}

        if not valid_spans:
            return None 

        
        return max(valid_spans, key=valid_spans.get)

    def _can_split_dimension(self, partition: Partition, dim: str) -> bool:
        
        if self.col_types[dim] == 'numerical':
            
            if pd.isna(partition.lower_bounds[dim]) or pd.isna(partition.upper_bounds[dim]):
                return False 
            return partition.upper_bounds[dim] > partition.lower_bounds[dim]
        elif self.col_types[dim] == 'categorical':
            
            return partition.df[dim].nunique() > 1
        return False

    def _find_split_value(self, partition: Partition, dim: str) -> Any:
        
        try:
            sorted_df = partition.df.sort_values(by=dim)
        except TypeError:
            
             sorted_df = partition.df.astype({dim: str}).sort_values(by=dim)

        
        split_index = len(sorted_df) // 2 
       
        if split_index > 0:
             split_index -= 1 
        else:
             split_index = 0

        if self.col_types[dim] == 'numerical':
            
            median_val = sorted_df.iloc[split_index][dim]
           
            if split_index + 1 < len(sorted_df):
                next_val = sorted_df.iloc[split_index + 1][dim]
               
                if median_val == next_val:
                   
                    return median_val 
                return (median_val + next_val) / 2.0
            else:
                
                return median_val
        elif self.col_types[dim] == 'categorical':
            
            return sorted_df.iloc[split_index][dim]
        else:
            
            raise AnonymizationError(f"Cannot find split value for dimension type of '{dim}''. Type: {self.col_types.get(dim)}")

    def _split_partition(self, partition: Partition, dim: str, split_value: Any) -> Tuple[Partition, Partition]:
        
        df = partition.df
        lower_bounds = partition.lower_bounds.copy()
        upper_bounds = partition.upper_bounds.copy()

        if self.col_types[dim] == 'numerical':
        
            if pd.isna(split_value):
                 raise AnonymizationError(f"Cannot split numerical dimension '{dim}' with NaN split value.")
            
            lhs_df = df[df[dim] < split_value]
            rhs_df = df[df[dim] >= split_value]

            lhs_upper = upper_bounds.copy()
            lhs_upper[dim] = split_value
            rhs_lower = lower_bounds.copy()
            rhs_lower[dim] = split_value

            lhs_partition = Partition(lhs_df, lower_bounds, lhs_upper)
            rhs_partition = Partition(rhs_df, rhs_lower, upper_bounds)

        elif self.col_types[dim] == 'categorical':
            
            if pd.isna(split_value):
                
                lhs_df = df[df[dim].isna()]
                rhs_df = df[df[dim].notna()]
            else:
                
                lhs_df = df[df[dim] == split_value]
                rhs_df = df[df[dim] != split_value]
                
                if lhs_df.empty:
                    lhs_df = df 
                    rhs_df = pd.DataFrame(columns=df.columns) 

           
            
            lhs_partition = Partition(lhs_df, lower_bounds, upper_bounds)
            rhs_partition = Partition(rhs_df, lower_bounds, upper_bounds)
        else:
             
             raise AnonymizationError(f"Cannot split partition for dimension type of '{dim}'. Type: {self.col_types.get(dim)}")

        return lhs_partition, rhs_partition

    def _anonymize_partition(self, partition: Partition) -> None:
        """Mark partition as anonymized (cannot be split further) and add to results."""
        if len(partition) > 0: 
             partition.allow_split = False
             self.result_partitions.append(partition)
       

    def anonymize(self) -> pd.DataFrame:
        
        self.result_partitions = []
        initial_partition = Partition(self.df, self.global_bounds[0], self.global_bounds[1])
        partitions_to_process = [initial_partition]

        while partitions_to_process:
            current_partition = partitions_to_process.pop(0)

            
            if not current_partition.allow_split or len(current_partition) < self.k:
               
                self._anonymize_partition(current_partition)
                continue

            
            if len(current_partition) < 2 * self.k:
                self._anonymize_partition(current_partition)
                continue

            dim_to_split = self._choose_dimension(current_partition)

            if dim_to_split is None:
                
                self._anonymize_partition(current_partition)
                continue

            try:
                split_value = self._find_split_value(current_partition, dim_to_split)
                lhs_partition, rhs_partition = self._split_partition(current_partition, dim_to_split, split_value)
            except Exception as e:
                
                print(f"Warning: Failed to split partition on dim '{dim_to_split}'. Error: {e}. Anonymizing as is.")
                self._anonymize_partition(current_partition)
                continue

            
            if len(lhs_partition) >= self.k and len(rhs_partition) >= self.k:
                partitions_to_process.extend([lhs_partition, rhs_partition])
            else:
                
                self._anonymize_partition(current_partition)

       
        anonymized_dfs = []
        if not self.result_partitions:
            print("Warning: No valid partitions were generated after splitting.")
            
            return pd.DataFrame(columns=self.df.columns)
            
        print(f"Generalizing {len(self.result_partitions)} final partitions...")
        for i, partition in enumerate(self.result_partitions):
            if len(partition) == 0: continue 
            
            anon_df_part = partition.df.copy()
            
            for qid in self.quasi_identifiers:
                if self.col_types[qid] == 'numerical':
                    min_val = partition.lower_bounds[qid]
                    max_val = partition.upper_bounds[qid]
                  
                    if pd.isna(min_val) or pd.isna(max_val):
                         anon_df_part[qid] = "*" 
                    else:
                        
                        anon_df_part[qid] = f"[{min_val:.2f}-{max_val:.2f}]"
                elif self.col_types[qid] == 'categorical':
                   
                    unique_vals = partition.df[qid].dropna().unique()
                    if len(unique_vals) == 0:
                        anon_df_part[qid] = "*" 
                    elif len(unique_vals) == 1:
                         anon_df_part[qid] = unique_vals[0]
                    else:
                        
                        try:
                            
                            val_str = ",".join(sorted([str(v) for v in unique_vals]))
                        except TypeError:
                            
                            val_str = ",".join([str(v) for v in unique_vals])
                        anon_df_part[qid] = f"{{{val_str}}}"
            anonymized_dfs.append(anon_df_part)

        if not anonymized_dfs:
             print("Warning: No dataframes generated after generalization step.")
             return pd.DataFrame(columns=self.df.columns)

        
        try:
            final_anonymized_df = pd.concat(anonymized_dfs, ignore_index=True)
        except ValueError as e:
             print(f"Error during concatenation: {e}. Likely due to empty partitions.")
             
             valid_dfs = [df for df in anonymized_dfs if not df.empty]
             if not valid_dfs:
                 print("Error: All partitions resulted in empty dataframes after generalization.")
                 return pd.DataFrame(columns=self.df.columns)
             final_anonymized_df = pd.concat(valid_dfs, ignore_index=True)


        
        for qid in self.quasi_identifiers:
             if qid in final_anonymized_df.columns:
                 final_anonymized_df[qid] = final_anonymized_df[qid].astype(str)
                 
        
        original_cols = self.df.columns
        final_anonymized_df = final_anonymized_df.reindex(columns=original_cols)
        
        non_qid_cols = [col for col in original_cols if col not in self.quasi_identifiers]
        
        if non_qid_cols:
             final_anonymized_df[non_qid_cols] = self.df.loc[final_anonymized_df.index, non_qid_cols]


        print(f"Anonymization complete. Final dataset size: {final_anonymized_df.shape}")
        return final_anonymized_df


if __name__ == '__main__':
    # Sample Data
    data = {
        'Age': [25, 28, 22, 35, 32, 40, 45, 42, 50, 55, 23, 33, 38, 48, 52],
        'ZipCode': [10001, 10002, 10001, 10003, 10002, 10004, 10003, 10004, 10005, 10005, 10001, 10002, 10003, 10004, 10005],
        'Gender': ['M', 'F', 'M', 'F', 'M', 'F', 'M', 'F', 'M', 'F', 'F', 'M', 'F', 'M', 'F'],
        'Condition': ['Flu', 'Cold', 'Flu', 'Healthy', 'Cold', 'Flu', 'Healthy', 'Cold', 'Flu', 'Healthy', 'Cold', 'Healthy', 'Flu', 'Cold', 'Healthy']
    }
    df = pd.DataFrame(data)

    k_value = 3
    quasi_ids = ['Age', 'ZipCode', 'Gender']
    
    column_types = {'Age': 'numerical', 'ZipCode': 'categorical', 'Gender': 'categorical', 'Condition': 'sensitive'}

    print("--- Initializing Mondrian Anonymizer ---")
    try:
        anonymizer = MondrianKAnonymizer(df, k_value, quasi_ids, column_types)
        print(f"Global Spans: {anonymizer.global_spans}")

        print("\n--- Running Anonymization ---")
        anonymized_df = anonymizer.anonymize()

        print("\n--- Anonymized Data (First 5 rows) ---")
      
        if not anonymized_df.empty:
            print(anonymized_df.head())
        else:
            print("Anonymized DataFrame is empty.")

        print("\n--- Checking K-Anonymity --- ")
        if not anonymized_df.empty:

       
            valid_qids = [qid for qid in quasi_ids if qid in anonymized_df.columns]
            if valid_qids:
                eq_classes = anonymized_df.groupby(valid_qids).size()
                print("Equivalence Class Sizes:")
                print(eq_classes)
                is_k_anonymous = all(count >= k_value for count in eq_classes)
                print(f"\nIs the result {k_value}-anonymous? {is_k_anonymous}")
                if not is_k_anonymous:
                    print("Warning: Some equivalence classes have size less than k!")
                    print(eq_classes[eq_classes < k_value])
            else:
                print("Could not check k-anonymity: No valid QIDs found in the anonymized data.")
        else:
            print("Cannot check k-anonymity on empty DataFrame.")

    except AnonymizationError as e:
        print(f"An error occurred: {e}")
    except Exception as e:
        print(f"An unexpected error occurred during testing: {e}")


