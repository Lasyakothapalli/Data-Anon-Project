import pandas as pd


def format_dataframe_for_display(df: pd.DataFrame, max_rows: int = 10, max_cols: int = 10) -> str:
   
    if not isinstance(df, pd.DataFrame):
        return "Invalid input: Not a DataFrame."
    
    rows, cols = df.shape
    limited_df = df.head(max_rows)
    
    if cols > max_cols:
        limited_df = limited_df.iloc[:, :max_cols]
        cols_display = f"(showing first {max_cols} of {cols} columns)"
    else:
        cols_display = f"({cols} columns)"
        
    rows_display = f"Showing first {min(rows, max_rows)} of {rows} rows"
    
    return f"{rows_display} {cols_display}\n---\n{limited_df.to_string()}\n---"



if __name__ == '__main__':
   
    data = {'A': range(15), 'B': list('abcdefghijklmno'), 'C': np.random.rand(15)}
    df_test = pd.DataFrame(data)
    print(format_dataframe_for_display(df_test, max_rows=5, max_cols=2))

