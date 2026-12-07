import logging
from pathlib import Path

# Third-party imports
import pandas as pd
import yaml

# Local application/library specific imports
from src.data_preparation import DataPreparation
from src.model_training import ModelTraining

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


def main() -> None:
    # Resolve paths relative to project root
    base_dir = Path(__file__).resolve().parent
    config_path = base_dir / "src" / "config.yaml"

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    data_path = Path(config["file_path"])
    if not data_path.is_absolute():
        data_path = (base_dir / data_path).resolve()

    # Load CSV file into a DataFrame
    df = pd.read_csv(data_path)

    # Initialize and run data preparation
    data_prep = DataPreparation(config)
    cleaned_df = data_prep.clean_data(df)

    # Initialize model training with the created preprocessor
    model_training = ModelTraining(config, data_prep.preprocessor)

    # Split the data
    X_train, X_val, X_test, y_train, y_val, y_test = model_training.split_data(
        cleaned_df
    )

    # Train and evaluate baseline models with default hyperparameters
    baseline_models, baseline_metrics = (
        model_training.train_and_evaluate_baseline_models(
            X_train, y_train, X_val, y_val
        )
    )

    # Train and evaluate tuned models with hyperparameter tuning
    tuned_models, tuned_metrics = model_training.train_and_evaluate_tuned_models(
        X_train, y_train, X_val, y_val
    )

    # Combine all models and their metrics with distinct labels to avoid key collisions
    all_models = {
        **{f"{name} (Baseline)": model for name, model in baseline_models.items()},
        **{f"{name} (Tuned)": model for name, model in tuned_models.items()},
    }
    all_metrics = {
        **{f"{name} (Baseline)": metrics for name, metrics in baseline_metrics.items()},
        **{f"{name} (Tuned)": metrics for name, metrics in tuned_metrics.items()},
    }

    # Find the best model based on the configured scoring metric
    selection_metric = config.get("scoring", "r2")
    best_model_name = max(
        all_metrics, key=lambda name: all_metrics[name][selection_metric]
    )
    best_model = all_models[best_model_name]
    logging.info(
        "Best model found: %s (%s=%.4f)",
        best_model_name,
        selection_metric,
        all_metrics[best_model_name][selection_metric],
    )

    # Evaluate the best model on the test set
    final_metrics = model_training.evaluate_final_model(
        best_model, X_test, y_test, best_model_name
    )
    logging.info("Final test metrics for %s: %s", best_model_name, final_metrics)


if __name__ == "__main__":
    main()
