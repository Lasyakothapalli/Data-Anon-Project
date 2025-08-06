# To test any functionality we gonna use a testing framework like pytest to validate our functionality.

import pandas as pd 
from src.modules.synthetic_data_generator import SyntheticDataGenerator

def test_statistical_synthetic_data_generation():
    # creating a sample input data
    data = pd.DataFrame({
        'Age' : [25,30,35,40],
        'Gender' : ['M','F','M','F'],
        'Income' : [50000,60000,70000,80000]
    })

#  creating an object for SyntheticDataGenerator class and we are sending the data as the argument to the consturctor.
    generator = SyntheticDataGenerator(data)

# Generating synthetic data
    synthetic_data = generator.generate(method="statistical")

    assert isinstance(synthetic_data,pd.DataFrame)
    assert len(synthetic_data) > 0, "Synthethic data should not be empty"
    assert set(synthetic_data.columns) == set(data.columns), "columns should match the original data"


