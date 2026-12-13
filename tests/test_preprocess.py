import numpy as np
import pandas as pd

from src.preprocess import preprocess_dataframe


def make_df():
    return pd.DataFrame(
        {
            "date": ["2024-01-03", "2024-01-01", "not-a-date", "2024-01-02"],
            "Tn": [24.0, 8888, 25.0, 26.0],
            "Tx": [31.0, 32.0, 9999, 33.0],
            "Tavg": [27.0, 28.0, 29.0, np.nan],
            "RH_avg": [80.0, 85.0, 90.0, 70.0],
            "RR": [0.0, 10.0, 5.0, 20.0],
            "ss": [5.0, 6.0, 7.0, 8.0],
            "ff_x": [3.0, 4.0, 5.0, 6.0],
            "ddd_x": [200.0, 210.0, 220.0, 230.0],
            "ff_avg": [2.0, 2.0, 2.0, 2.0],
            "ddd_car": ["N", None, "N", " S "],
            "station_name": ["A", "A", "B", "B"],
            "region_name": ["R1", "R1", "R2", "R2"],
            "flood": [0, 1, 0, 1],
        }
    )


def test_invalid_dates_are_dropped_and_rows_sorted():
    out = preprocess_dataframe(make_df())
    assert len(out) == 3
    assert out["day"].tolist() == [1, 2, 3]


def test_date_features_created_and_raw_date_removed():
    out = preprocess_dataframe(make_df())
    for col in ["year", "month", "day", "dayofweek"]:
        assert col in out.columns
    assert "date" not in out.columns
    assert (out["year"] == 2024).all()


def test_missing_value_sentinels_replaced_by_nan():
    out = preprocess_dataframe(make_df())

    
    assert out[["Tn", "Tx", "Tavg"]].isna().any().any()

    assert not out[
        ["Tn", "Tx", "Tavg"]
    ].isin([8888, 9999]).any().any()

def test_numeric_columns_allow_nan_for_pipeline_imputation():
    out = preprocess_dataframe(make_df())

    numeric_columns = [
        "Tn",
        "Tx",
        "Tavg",
        "RH_avg",
        "RR",
        "ss",
        "ff_x",
        "ddd_x",
        "ff_avg",
    ]

    existing_columns = [
        col for col in numeric_columns
        if col in out.columns
    ]

    # All existing numeric columns must have numeric dtypes.
    assert all(
        pd.api.types.is_numeric_dtype(out[col])
        for col in existing_columns
    )

    # Missing values are allowed because SimpleImputer
    # handles them inside the training pipeline.
    assert out[existing_columns].isna().any().any()


def test_categoricals_are_one_hot_encoded_with_unknown_and_stripped():
    out = preprocess_dataframe(make_df())
    for raw in ["ddd_car", "station_name", "region_name"]:
        assert raw not in out.columns
    assert "ddd_car_UNKNOWN" in out.columns  # None -> UNKNOWN
    assert "ddd_car_S" in out.columns  # " S " -> "S"
    assert "station_name_A" in out.columns


def test_target_column_preserved():
    out = preprocess_dataframe(make_df())
    assert "flood" in out.columns
    assert set(out["flood"]).issubset({0, 1})


def test_input_dataframe_not_mutated():
    df = make_df()
    before = df.copy()
    preprocess_dataframe(df)
    pd.testing.assert_frame_equal(df, before)
