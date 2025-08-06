import pandas as pd
import os
from typing import Union, Optional

class DataLoaderError(Exception):
    
    pass

class DataLoader:
    

    def __init__(self):
        
       
        pass

    def load_csv(
        self,
        filepath: str,
        delimiter: str = ",",
        header: Optional[int] = 0,
        **kwargs
    ) -> pd.DataFrame:
        
        if not os.path.isabs(filepath):
            raise DataLoaderError(f"Filepath must be absolute: {filepath}")
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"CSV file not found at path: {filepath}")

        try:
            print(f"Loading CSV from: {filepath}")
            df = pd.read_csv(filepath, delimiter=delimiter, header=header, **kwargs)
            if df.empty:
                raise pd.errors.EmptyDataError("CSV file is empty.")
            print(f"Successfully loaded CSV with shape: {df.shape}")
            return df
        except FileNotFoundError as e:
            
            raise FileNotFoundError(f"CSV file not found at path: {filepath}") from e
        except pd.errors.EmptyDataError as e:
            raise DataLoaderError(f"Error loading CSV: The file '{filepath}' is empty.") from e
        except pd.errors.ParserError as e:
            raise DataLoaderError(f"Error parsing CSV file '{filepath}'. Check format and delimiter.") from e
        except Exception as e:
            raise DataLoaderError(f"An unexpected error occurred while loading CSV '{filepath}': {e}") from e

    def load_dataframe(
        self,
        dataframe: pd.DataFrame
    ) -> pd.DataFrame:
      
        if not isinstance(dataframe, pd.DataFrame):
            raise DataLoaderError("Input must be a Pandas DataFrame.")
        if dataframe.empty:
            raise DataLoaderError("Input DataFrame cannot be empty.")

        print(f"Loading DataFrame with shape: {dataframe.shape}")
       
        return dataframe.copy()


if __name__ == '__main__':
    loader = DataLoader()


    dummy_csv_path = 'privacy_toolkit/assets/dummy_data.csv'
    os.makedirs(os.path.dirname(dummy_csv_path), exist_ok=True)
    dummy_df_content = {'Age': [25, 30, 35, 40], 'ZipCode': [12345, 54321, 67890, 98765], 'Condition': ['Flu', 'Cold', 'Flu', 'Healthy']}
    dummy_df = pd.DataFrame(dummy_df_content)
    dummy_df.to_csv(dummy_csv_path, index=False)

    try:
        print("\n--- Testing CSV Loading ---")
        loaded_csv_df = loader.load_csv(dummy_csv_path)
        print("CSV Loaded DataFrame Head:")
        print(loaded_csv_df.head())

     
        try:
            loader.load_csv('/path/to/nonexistent/file.csv')
        except FileNotFoundError as e:
            print(f"\nCaught expected error: {e}")


        empty_csv_path = 'assets/empty.csv'
        with open(empty_csv_path, 'w') as f:
            pass # Create empty file
        try:
            loader.load_csv(empty_csv_path)
        except DataLoaderError as e:
            print(f"\nCaught expected error: {e}")
        os.remove(empty_csv_path)

        print("\n--- Testing DataFrame Loading ---")
        existing_df = pd.DataFrame({'col1': [1, 2], 'col2': [3, 4]})
        loaded_df = loader.load_dataframe(existing_df)
        print("Loaded DataFrame Head:")
        print(loaded_df.head())

     
        try:
            loader.load_dataframe([1, 2, 3])
        except DataLoaderError as e:
            print(f"\nCaught expected error: {e}")

      
        try:
            loader.load_dataframe(pd.DataFrame())
        except DataLoaderError as e:
            print(f"\nCaught expected error: {e}")

    except DataLoaderError as e:
        print(f"An error occurred during testing: {e}")
    finally:
       
        if os.path.exists(dummy_csv_path):
            os.remove(dummy_csv_path)

