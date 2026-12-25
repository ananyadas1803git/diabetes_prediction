import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.preprocessing.preprocessor import DataPreprocessor
from src.utils.config import load_config
@pytest.fixture
def config():
    return load_config("config.yaml")
@pytest.fixture
def sample_data():
    np.random.seed(42)
    data = {'Pregnancies': np.random.randint(0, 10, 100),'Glucose': np.random.randint(70, 200, 100),'BloodPressure': np.random.randint(50, 100, 100),'SkinThickness': np.random.randint(0, 50, 100),'Insulin': np.random.randint(0, 300, 100),'BMI': np.random.uniform(18, 40, 100),'DiabetesPedigreeFunction': np.random.uniform(0, 2, 100),'Age': np.random.randint(20, 70, 100),'Diabetes_binary': np.random.randint(0, 2, 100)}
    return pd.DataFrame(data)
@pytest.fixture
def preprocessor(config):
    from src.utils.logger import setup_logger
    logger = setup_logger("test", level="ERROR")
    return DataPreprocessor(config, logger)
def test_data_preprocessor_initialization(preprocessor):
    assert preprocessor is not None
    assert preprocessor.config is not None
    assert preprocessor.target_column == "Diabetes_binary"
def test_handle_missing_values(preprocessor, sample_data):
    preprocessor.zero_as_missing_columns = ('Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI')
    sample_data.loc[0:5, 'Glucose'] = 0
    sample_data.loc[10:15, 'BloodPressure'] = 0
    result = preprocessor.handle_missing_values(sample_data)
    assert result['Glucose'].iloc[0] != 0
    assert result['BloodPressure'].iloc[10] != 0


def test_brfss_age_group_encoding(preprocessor):
    df = pd.DataFrame({
        'HighBP': [0, 1, 1, 1],
        'HighChol': [0, 1, 0, 1],
        'GenHlth': [2, 3, 4, 5],
        'BMI': [22.0, 27.0, 31.0, 18.0],
        'Age': [1, 5, 8, 12],
        'Diabetes_binary': [0, 0, 1, 1],
    })
    result = preprocessor.apply_feature_engineering(df)
    assert result['Age_group'].tolist() == [0, 1, 2, 3]
    assert result['BMI_category'].tolist() == [1, 2, 3, 0]


def test_empty_zero_as_missing_columns_is_respected(preprocessor, sample_data):
    sample_data.loc[0, 'BMI'] = 0
    result = preprocessor.handle_missing_values(sample_data)
    assert result['BMI'].iloc[0] == 0
def test_detect_outliers(preprocessor, sample_data):
    result = preprocessor.detect_outliers(sample_data, method="iqr")
    assert result is not None
    assert len(result) == len(sample_data)
def test_split_data(preprocessor, sample_data):
    train_df, test_df = preprocessor.split_data(sample_data, test_size=0.2)
    assert len(train_df) + len(test_df) == len(sample_data)
    assert len(train_df) > len(test_df)

def test_train_validation_test_split_keeps_duplicate_predictors_together(preprocessor, sample_data):
    duplicated = sample_data.iloc[[0, 1]].copy()
    duplicated['Diabetes_binary'] = 1 - duplicated['Diabetes_binary']
    data = pd.concat([sample_data, duplicated], ignore_index=True)
    train_df, validation_df, test_df = preprocessor.split_train_validation_test(data)
    feature_columns = [column for column in data.columns if column != 'Diabetes_binary']
    signatures = {
        name: set(map(tuple, partition[feature_columns].to_numpy()))
        for name, partition in {
            'train': train_df,
            'validation': validation_df,
            'test': test_df,
        }.items()
    }
    assert not signatures['train'] & signatures['validation']
    assert not signatures['train'] & signatures['test']
    assert not signatures['validation'] & signatures['test']
    assert preprocessor.split_manifest['predictor_groups_with_conflicting_labels'] >= 2
    assert preprocessor.split_manifest['cross_partition_duplicate_groups'] == {
        'train_validation': 0,
        'train_test': 0,
        'validation_test': 0,
    }

def test_missing_values_reuse_training_medians(preprocessor, sample_data):
    training = sample_data.iloc[:20].copy()
    validation = sample_data.iloc[20:25].copy()
    expected = training['Glucose'].median()
    validation.loc[validation.index[0], 'Glucose'] = np.nan
    preprocessor.handle_missing_values(training, fit=True)
    transformed = preprocessor.handle_missing_values(validation, fit=False)
    assert transformed['Glucose'].iloc[0] == expected
def test_scale_features(preprocessor, sample_data):
    preprocessor.config['preprocessing']['scale_features'] = True
    result = preprocessor.scale_features(sample_data, fit=True)
    numeric_cols = result.select_dtypes(include=[np.number]).columns
    numeric_cols = [col for col in numeric_cols if col != preprocessor.target_column]
    for col in numeric_cols:
        assert abs(result[col].mean()) < 1.0
        assert abs(result[col].std() - 1.0) < 0.5
