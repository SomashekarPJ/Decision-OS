import sys
from pathlib import Path
import pandas as pd
import pytest

# Ensure project root is in path so we can import from app_streamlit_fixed
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

# Import the function to test
from app_streamlit_fixed import _normalize_churn_df

def test_normalize_churn_df_renames():
    """Test that columns are correctly renamed to match application expectations."""
    # Dummy data using Kaggle/IBM standard column names
    data = {
        "TotalCharges": ["29.85", "1889.5", "108.15", " "],
        "MonthlyCharges": [29.85, 56.95, 53.85, 42.30],
        "tenure": [1, 34, 2, 45],
        "InternetService": ["DSL", "DSL", "DSL", "Fiber optic"],
        "PaymentMethod": ["Electronic check", "Mailed check", "Mailed check", "Bank transfer"],
        "Churn": ["No", "No", "Yes", "false"]
    }
    df = pd.DataFrame(data)
    
    # Run the normalization function
    normalized_df = _normalize_churn_df(df)
    
    # Assert column renames worked
    assert "Total Charges" in normalized_df.columns
    assert "Monthly Charges" in normalized_df.columns
    assert "Tenure Months" in normalized_df.columns
    assert "Internet Service" in normalized_df.columns
    assert "Payment Method" in normalized_df.columns

def test_normalize_churn_df_target_creation():
    """Test that the 'Churn Label' and 'Churn Value' targets are created accurately."""
    data = {
        "Churn": ["Yes", "No", "1", "0", "true", "false", " "]
    }
    df = pd.DataFrame(data)
    
    normalized_df = _normalize_churn_df(df)
    
    # Check 'Churn Label' string resolution
    labels = normalized_df["Churn Label"].tolist()
    assert labels == ["Yes", "No", "Yes", "No", "Yes", "No", "No"]
    
    # Check 'Churn Value' integer resolution
    values = normalized_df["Churn Value"].tolist()
    assert values == [1, 0, 1, 0, 1, 0, 0]

def test_normalize_churn_df_cltv_creation():
    """Test that CLTV (Customer Lifetime Value) proxy is correctly calculated."""
    data = {
        "MonthlyCharges": [50.0, 100.0, 25.5],
        "tenure": [10, 5, 2]
    }
    df = pd.DataFrame(data)
    
    normalized_df = _normalize_churn_df(df)
    
    # Assert CLTV was added and computed mathematically
    assert "CLTV" in normalized_df.columns
    cltv_values = normalized_df["CLTV"].tolist()
    assert cltv_values == [500.0, 500.0, 51.0]

def test_normalize_churn_df_idempotent():
    """Test that running normalisation twice doesn't break already clean data."""
    data = {
        "Total Charges": [100.0],
        "Monthly Charges": [10.0],
        "Tenure Months": [10],
        "Internet Service": ["DSL"],
        "Payment Method": ["Cash"],
        "Churn Label": ["Yes"],
        "Churn Value": [1],
        "CLTV": [123.4]
    }
    df = pd.DataFrame(data)
    
    normalized_df = _normalize_churn_df(df)
    
    # The dataframe shouldn't have changed structure
    assert list(normalized_df.columns) == list(df.columns)
    assert normalized_df["Churn Label"].iloc[0] == "Yes"
    assert normalized_df["Churn Value"].iloc[0] == 1
