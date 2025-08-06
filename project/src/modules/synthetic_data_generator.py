import pandas as pd
import numpy as np
from typing import Optional, Dict

class SyntheticDataGenerator:
    def __init__(self, df: pd.DataFrame):
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("Input must be a non-empty Pandas DataFrame.")
        self.df = df
    # def generate(self,method: str = "statistical"):
    #     return self.data

    def generate(self, method: str = "statistical"):
        if method == "statistical":
            return self.generate_statistical_synthetic_data(num_rows=len(self.df))
        else:
            raise ValueError(f"Unsupported generation method: {method}")
    
    
    def generate_statistical_synthetic_data(self, num_rows: int, column_types: Optional[Dict[str, str]] = None) -> pd.DataFrame:
        if num_rows <= 0:
            raise ValueError("Number of rows must be a positive integer.")
        
        synthetic_data = {}
        column_types = column_types or {}

        for col in self.df.columns:
            col_type = column_types.get(col, "numerical" if pd.api.types.is_numeric_dtype(self.df[col]) else "categorical")
            
            if col_type == "numerical":
                synthetic_data[col] = np.random.normal(
                    loc=self.df[col].mean(),
                    scale=self.df[col].std(),
                    size=num_rows
                )
            elif col_type == "categorical":
                synthetic_data[col] = np.random.choice(
                    self.df[col].dropna().unique(),
                    size=num_rows,
                    replace=True
                )
            else:
                raise ValueError(f"Unsupported column type '{col_type}' for column '{col}'.")

        return pd.DataFrame(synthetic_data)
