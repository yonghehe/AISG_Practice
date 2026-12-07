# Standard library imports
import logging
from typing import Any, Dict

# Related third-party imports
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class DataPreparation:
    """
    A class used to clean and preprocess O-level Mathematics scores & student data.

    Attributes:
    -----------
    config : Dict[str, Any]
        Configuration dictionary containing parameters for data cleaning and preprocessing.
    preprocessor : sklearn.compose.ColumnTransformer
        A preprocessor pipeline for transforming numerical and nominal features.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initializes the DataPreparation class with a configuration dictionary.

        Args:
        -----
        config (Dict[str, Any]): Configuration dictionary containing parameters for data cleaning and preprocessing.
        """
        self.config = config
        self.preprocessor = self._create_preprocessor()

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cleans the input DataFrame by performing deterministic preprocessing steps.
        Statistical imputations (e.g., mean/mode) are deferred to the sklearn
        preprocessor so they are fit only on the training split.

        Args:
        -----
        df (pd.DataFrame): The input DataFrame containing the raw data.

        Returns:
        --------
        pd.DataFrame: The cleaned DataFrame.
        """
        logging.info("Starting data cleaning.")
        df = df.copy()

        target_col = self.config["target_column"]
        df = df.dropna(subset=[target_col])

        # Normalize CCA values (missing values represent no CCA) and lowercase to avoid duplicate categories
        df["CCA"] = df["CCA"].fillna("None").str.strip().str.lower()

        # Standardize tuition flags ("Y"/"N" -> "Yes"/"No")
        df["tuition"] = df["tuition"].replace({"Y": "Yes", "N": "No"})

        # Correct known age entry typos (5 -> 15, 6 -> 16, -5 -> 15) and drop the -4 outlier
        df["age"] = df["age"].replace({5: 15, 6: 16, -5: 15})
        df = df[df["age"] != -4].copy() # type: ignore

        # Compute sleeping_hours from sleep_time and wake_time
        df = self._convert_sleep_and_wake_times(
            df, wake_column="wake_time", sleep_column="sleep_time"
        )

        # Drop identifier and irrelevant columns
        drop_columns = self.config.get(
            "drop_columns", ["index", "student_id", "bag_color"]
        )
        df = df.drop(columns=drop_columns, errors="ignore")

        logging.info("Data cleaning completed. Resulting shape: %s", df.shape)
        return df

    def _create_preprocessor(self) -> ColumnTransformer:
        """
        Creates a preprocessor pipeline for transforming numerical and nominal features.

        Returns:
        --------
        sklearn.compose.ColumnTransformer: A ColumnTransformer object for preprocessing the data.
        """
        numerical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="mean")),
                ("scaler", StandardScaler()),
            ]
        )
        nominal_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numerical_transformer, self.config["numerical_features"]),
                ("nom", nominal_transformer, self.config["nominal_features"]),
            ],
            remainder="drop",
        )
        return preprocessor

    @staticmethod
    def _convert_sleep_and_wake_times(
        df: pd.DataFrame, wake_column: str, sleep_column: str
    ) -> pd.DataFrame:
        """
        Converts sleep and wake time columns into a single `sleeping_hours` column.

        Args:
        -----
        df (pd.DataFrame): The DataFrame containing the time columns.
        wake_column (str): The name of the column containing the wake time.
        sleep_column (str): The name of the column containing the sleeping time.

        Returns:
        --------
        pd.DataFrame: The DataFrame with `sleep_column` and `wake_column` replaced by `sleeping_hours`.
        """
        df = df.copy()

        wake_str = df[wake_column].astype("string").str.strip()
        sleep_str = df[sleep_column].astype("string").str.strip()

        # Append ':00' when times are formatted as HH:MM so pandas parses them as HH:MM:SS
        wake_str = wake_str.where(wake_str.str.count(":") != 1, wake_str + ":00")
        sleep_str = sleep_str.where(sleep_str.str.count(":") != 1, sleep_str + ":00")

        wake = pd.to_timedelta(wake_str, errors="coerce")
        sleep = pd.to_timedelta(sleep_str, errors="coerce")

        # Handle midnight wrap-around (e.g., sleeping at 22:00, waking at 06:00)
        delta = wake - sleep
        delta = delta.where(delta >= pd.Timedelta(0), delta + pd.Timedelta(days=1))

        # Convert to fractional hours in a unit-agnostic way
        df["sleeping_hours"] = delta.dt.total_seconds() / 3600.0
        df = df.drop(columns=[sleep_column, wake_column])

        return df
