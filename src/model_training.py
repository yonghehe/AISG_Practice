# Standard library imports
import logging
from typing import Any, Dict, Tuple

# Related third-party imports
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline


class ModelTraining:
    """
    A class used to split data, train, tune, and evaluate regression models
    for predicting O-level Mathematics scores.

    Attributes:
    -----------
    config : Dict[str, Any]
        Configuration dictionary containing parameters for splitting, tuning, and evaluation.
    preprocessor : sklearn.compose.ColumnTransformer
        A preprocessor pipeline for transforming numerical and nominal features.
    """

    def __init__(self, config: Dict[str, Any], preprocessor: ColumnTransformer):
        """
        Initialize the ModelTraining class with configuration and preprocessor.

        Args:
        -----
        config (Dict[str, Any]): Configuration dictionary containing parameters for model training and evaluation.
        preprocessor (sklearn.compose.ColumnTransformer): A preprocessor pipeline for transforming numerical and nominal features.
        """
        self.config = config
        self.preprocessor = preprocessor

    @staticmethod
    def _get_models() -> Dict[str, Any]:
        """
        Returns fresh regressor instances for model training and evaluation.
        """
        return {
            "LinearRegression": LinearRegression(),
            "Ridge": Ridge(),
            "Lasso": Lasso(),
            "KNeighborsRegressor": KNeighborsRegressor(),
        }

    def split_data(
        self, df: pd.DataFrame
    ) -> Tuple[
        pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series
    ]:
        """
        Split the data into training, validation, and test sets.

        Args:
        -----
        df (pd.DataFrame): The input DataFrame containing the cleaned data.

        Returns:
        --------
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
            A tuple containing (X_train, X_val, X_test, y_train, y_val, y_test).
        """
        logging.info("Starting data splitting.")
        target_col = self.config["target_column"]
        val_test_size = self.config.get("val_test_size", 0.2)
        val_size = self.config.get("val_size", 0.5)
        random_state = self.config.get("random_state", 42)

        X = df.drop(columns=[target_col])
        y = df[target_col]

        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=val_test_size, random_state=random_state
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=1 - val_size, random_state=random_state
        )

        logging.info(
            "Data split completed. Train: %d, Validation: %d, Test: %d",
            len(X_train),
            len(X_val),
            len(X_test),
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    def _evaluate_model(
        self,
        model: Pipeline,
        X: pd.DataFrame,
        y: pd.Series,
        model_name: str,
        split_name: str,
    ) -> Dict[str, float]:
        """
        Evaluate a fitted model pipeline on the given dataset and return regression metrics.
        """
        y_pred = model.predict(X)
        metrics = {
            "mae": float(mean_absolute_error(y, y_pred)),
            "mse": float(mean_squared_error(y, y_pred)),
            "rmse": float(root_mean_squared_error(y, y_pred)),
            "r2": float(r2_score(y, y_pred)),
        }
        logging.info(
            "[%s] %s - MAE: %.4f | MSE: %.4f | RMSE: %.4f | R2: %.4f",
            split_name,
            model_name,
            metrics["mae"],
            metrics["mse"],
            metrics["rmse"],
            metrics["r2"],
        )
        return metrics

    def train_and_evaluate_baseline_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> Tuple[Dict[str, Pipeline], Dict[str, Dict[str, float]]]:
        """
        Train baseline models with default hyperparameters and evaluate them on the validation set.
        """
        logging.info("Training and evaluating baseline models.")
        baseline_models: Dict[str, Pipeline] = {}
        baseline_metrics: Dict[str, Dict[str, float]] = {}

        for name, estimator in self._get_models().items():
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", clone(self.preprocessor)),
                    ("regressor", estimator),
                ]
            )
            pipeline.fit(X_train, y_train)
            metrics = self._evaluate_model(
                pipeline, X_val, y_val, model_name=name, split_name="Validation Baseline"
            )
            baseline_models[name] = pipeline
            baseline_metrics[name] = metrics

        return baseline_models, baseline_metrics

    def train_and_evaluate_tuned_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> Tuple[Dict[str, Pipeline], Dict[str, Dict[str, float]]]:
        """
        Perform hyperparameter tuning with GridSearchCV for models that have a configured
        param grid, then evaluate each best estimator on the validation set.
        """
        logging.info("Starting hyperparameter tuning.")
        param_grids = self.config.get("param_grids", {})
        cv = self.config.get("cv", 5)
        scoring = self.config.get("scoring", "r2")

        tuned_models: Dict[str, Pipeline] = {}
        tuned_metrics: Dict[str, Dict[str, float]] = {}

        for name, estimator in self._get_models().items():
            model_param_grid = param_grids.get(name)
            if not model_param_grid:
                logging.info(
                    "No hyperparameter grid configured for %s; skipping tuning.", name
                )
                continue

            pipeline = Pipeline(
                steps=[
                    ("preprocessor", clone(self.preprocessor)),
                    ("regressor", estimator),
                ]
            )
            grid_search = GridSearchCV(
                estimator=pipeline,
                param_grid=model_param_grid,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
            )
            grid_search.fit(X_train, y_train)

            logging.info(
                "Best params for %s (CV %s=%.4f): %s",
                name,
                scoring,
                grid_search.best_score_,
                grid_search.best_params_,
            )

            best_pipeline = grid_search.best_estimator_
            metrics = self._evaluate_model(
                best_pipeline,
                X_val,
                y_val,
                model_name=name,
                split_name="Validation Tuned",
            )
            tuned_models[name] = best_pipeline
            tuned_metrics[name] = metrics

        return tuned_models, tuned_metrics

    def evaluate_final_model(
        self,
        model: Pipeline,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_name: str,
    ) -> Dict[str, float]:
        """
        Evaluate the selected best model on the held-out test set.
        """
        logging.info("Evaluating final model (%s) on test set.", model_name)
        return self._evaluate_model(
            model, X_test, y_test, model_name=model_name, split_name="Test"
        )
