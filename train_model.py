"""Model training, benchmarking, cross-validation, and diagnostics pipeline.

Trains and benchmarks multiple regression pipelines on `data/cleaned_mobiles.csv`,
evaluates holdout and K-fold cross-validation metrics, breaks down residuals by
brand and price tier, extracts grouped feature importances, saves the winning
pipeline to `models/price_predictor.joblib`, and optionally exports a JSON model card.

Preserves the pipeline step names (`"preprocessor"` and `"model"`) and transformer
keys (`"cat"` and `"num"`) required by `app.py` and the feature modules.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "cleaned_mobiles.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "price_predictor.joblib"
DEFAULT_MODEL_CARD_PATH = PROJECT_ROOT / "models" / "model_card.json"

TARGET_COLUMN = "Price_USD"
CATEGORICAL_FEATURES = ["Company"]

FEATURE_LABEL_MAP = {
    "Weight_g": "Weight (g)",
    "RAM_GB": "RAM (GB)",
    "Front_Camera_MP": "Front Camera (MP)",
    "Back_Camera_MP": "Back Camera (MP)",
    "Battery_mAh": "Battery (mAh)",
    "Screen_Size_in": "Screen Size (in)",
    "Launched_Year": "Launch Year",
}


@dataclass
class TrainingConfig:
    """Configuration options controlling dataset split, CV, and artifact saving."""

    data_path: Path = DEFAULT_DATASET_PATH
    model_output_path: Path = DEFAULT_MODEL_PATH
    model_card_path: Path | None = DEFAULT_MODEL_CARD_PATH
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5
    n_estimators: int = 200
    include_extended_models: bool = True
    dry_run: bool = False


@dataclass
class ModelEvaluationMetrics:
    """Holdout and cross-validation accuracy metrics for a candidate model."""

    name: str
    mae_usd: float
    rmse_usd: float
    median_ae_usd: float
    mape_pct: float
    r2_score: float
    cv_r2_mean: float | None = None
    cv_r2_std: float | None = None
    cv_mae_mean: float | None = None
    residual_p90_abs_usd: float = 0.0
    within_90_usd_pct: float = 0.0


@dataclass
class SegmentErrorBreakdown:
    """Prediction accuracy summary scoped to a brand or price bracket."""

    segment: str
    sample_count: int
    mean_actual_usd: float
    mae_usd: float
    rmse_usd: float
    median_abs_error_usd: float


@dataclass
class ModelTrainingReport:
    """Complete training run report and persisted model card metadata."""

    trained_at_utc: str
    dataset_path: str
    total_rows: int
    train_rows: int
    test_rows: int
    feature_columns: list[str]
    best_model_name: str
    best_r2: float
    best_mae_usd: float
    typical_error_margin_usd: float
    evaluations: list[ModelEvaluationMetrics] = field(default_factory=list)
    grouped_feature_importance_pct: dict[str, float] = field(default_factory=dict)
    brand_error_breakdown: list[SegmentErrorBreakdown] = field(default_factory=list)
    price_tier_error_breakdown: list[SegmentErrorBreakdown] = field(default_factory=list)


def assign_price_bracket(price_usd: float) -> str:
    """Bucket a smartphone price into commercial market tiers."""
    if price_usd < 250.0:
        return "Budget (<$250)"
    if price_usd < 500.0:
        return "Midrange ($250-$499)"
    if price_usd < 850.0:
        return "Upper-Midrange ($500-$849)"
    if price_usd < 1200.0:
        return "Flagship ($850-$1199)"
    return "Ultra-Flagship ($1200+)"


def build_preprocessor(numeric_features: list[str]) -> ColumnTransformer:
    """Create the ColumnTransformer matching `app.py` feature name conventions."""
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", "passthrough", numeric_features),
        ]
    )


def build_candidate_pipelines(
    numeric_features: list[str],
    random_state: int = 42,
    n_estimators: int = 200,
    include_extended: bool = True,
) -> dict[str, Pipeline]:
    """Instantiate candidate regression pipelines sharing a consistent preprocessor."""
    candidates: dict[str, Pipeline] = {
        "Linear Regression": Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_features)),
                ("model", LinearRegression()),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_features)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=n_estimators,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }
    if include_extended:
        candidates["Ridge Regression"] = Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_features)),
                ("model", Ridge(alpha=1.0)),
            ]
        )
        candidates["Decision Tree"] = Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_features)),
                ("model", DecisionTreeRegressor(max_depth=12, random_state=random_state)),
            ]
        )
        candidates["Extra Trees"] = Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_features)),
                (
                    "model",
                    ExtraTreesRegressor(
                        n_estimators=n_estimators,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        candidates["Gradient Boosting"] = Pipeline(
            [
                ("preprocessor", build_preprocessor(numeric_features)),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=min(250, max(100, n_estimators)),
                        learning_rate=0.06,
                        max_depth=4,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    return candidates


def extract_grouped_feature_importance(pipeline: Pipeline) -> dict[str, float]:
    """Group one-hot brand importances into `Brand` alongside numeric feature shares."""
    preprocessor = pipeline.named_steps.get("preprocessor")
    estimator = pipeline.named_steps.get("model")
    if preprocessor is None or estimator is None:
        return {}

    raw_names = preprocessor.get_feature_names_out()
    if hasattr(estimator, "feature_importances_"):
        weights = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coefs = np.abs(np.asarray(estimator.coef_, dtype=float))
        total = float(coefs.sum())
        weights = coefs / total if total > 0 else coefs
    else:
        return {}

    grouped: dict[str, float] = {}
    for name, score in zip(raw_names, weights):
        if str(name).startswith("cat__Company"):
            label = "Brand"
        else:
            raw_col = str(name).replace("num__", "")
            label = FEATURE_LABEL_MAP.get(raw_col, raw_col)
        grouped[label] = grouped.get(label, 0.0) + float(score)

    total_score = sum(grouped.values()) or 1.0
    normalized = {
        k: round((v / total_score) * 100.0, 2)
        for k, v in sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)
    }
    return normalized


def compute_segment_errors(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    predictions: np.ndarray,
    group_by: str,
) -> list[SegmentErrorBreakdown]:
    """Evaluate holdout prediction error broken down by brand or price tier."""
    eval_frame = pd.DataFrame(
        {
            "Company": X_test["Company"].values,
            "actual": y_test.values,
            "pred": predictions,
        }
    )
    eval_frame["abs_err"] = (eval_frame["actual"] - eval_frame["pred"]).abs()
    eval_frame["sq_err"] = (eval_frame["actual"] - eval_frame["pred"]) ** 2
    eval_frame["Price_Tier"] = eval_frame["actual"].apply(assign_price_bracket)

    col_key = "Company" if group_by == "brand" else "Price_Tier"
    rows: list[SegmentErrorBreakdown] = []
    for segment, grp in eval_frame.groupby(col_key):
        rows.append(
            SegmentErrorBreakdown(
                segment=str(segment),
                sample_count=int(len(grp)),
                mean_actual_usd=round(float(grp["actual"].mean()), 2),
                mae_usd=round(float(grp["abs_err"].mean()), 2),
                rmse_usd=round(float(np.sqrt(grp["sq_err"].mean())), 2),
                median_abs_error_usd=round(float(grp["abs_err"].median()), 2),
            )
        )
    rows.sort(key=lambda item: item.sample_count, reverse=True)
    return rows


def compute_tree_prediction_intervals(
    pipeline: Pipeline,
    input_df: pd.DataFrame,
    confidence_level: float = 0.90,
) -> dict[str, float]:
    """Estimate predictive spread across individual trees for tree-ensemble models."""
    preprocessor = pipeline.named_steps.get("preprocessor")
    estimator = pipeline.named_steps.get("model")
    if preprocessor is None or estimator is None:
        return {}

    point_pred = float(pipeline.predict(input_df)[0])
    if not hasattr(estimator, "estimators_") or not isinstance(
        estimator, (RandomForestRegressor, ExtraTreesRegressor)
    ):
        return {
            "point_usd": round(point_pred, 2),
            "lower_usd": round(max(50.0, point_pred - 90.0), 2),
            "upper_usd": round(point_pred + 90.0, 2),
            "std_usd": 90.0,
        }

    transformed = preprocessor.transform(input_df)
    tree_preds = np.array([float(tree.predict(transformed)[0]) for tree in estimator.estimators_])
    alpha = (1.0 - confidence_level) / 2.0
    lower = float(np.quantile(tree_preds, alpha))
    upper = float(np.quantile(tree_preds, 1.0 - alpha))
    return {
        "point_usd": round(point_pred, 2),
        "mean_tree_usd": round(float(tree_preds.mean()), 2),
        "median_tree_usd": round(float(np.median(tree_preds)), 2),
        "std_usd": round(float(tree_preds.std(ddof=1)), 2),
        "lower_usd": round(lower, 2),
        "upper_usd": round(upper, 2),
    }


class SmartphoneModelTrainer:
    """Orchestrates dataset loading, CV benchmarking, diagnostics, and saving."""

    def __init__(self, config: TrainingConfig | None = None) -> None:
        self.config = config or TrainingConfig()
        self.best_model_name: str = ""
        self.best_model: Pipeline | None = None
        self.report: ModelTrainingReport | None = None

    def load_dataset(self) -> tuple[pd.DataFrame, pd.Series]:
        """Load cleaned smartphone dataset and split into features and target."""
        if not self.config.data_path.exists():
            raise FileNotFoundError(f"Cleaned dataset not found: {self.config.data_path}")
        df = pd.read_csv(self.config.data_path)
        if TARGET_COLUMN not in df.columns:
            raise ValueError(f"Expected target column '{TARGET_COLUMN}' in {self.config.data_path}")
        X = df.drop(columns=[TARGET_COLUMN])
        y = df[TARGET_COLUMN]
        return X, y

    def evaluate_pipeline(
        self,
        name: str,
        pipeline: Pipeline,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        X_full: pd.DataFrame,
        y_full: pd.Series,
    ) -> tuple[ModelEvaluationMetrics, np.ndarray]:
        """Fit a candidate pipeline and compute holdout + K-fold CV diagnostics."""
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        abs_errors = np.abs(y_test.values - predictions)
        mae = float(mean_absolute_error(y_test, predictions))
        rmse = float(root_mean_squared_error(y_test, predictions))
        med_ae = float(median_absolute_error(y_test, predictions))
        mape = float(mean_absolute_percentage_error(y_test, predictions)) * 100.0
        r2 = float(r2_score(y_test, predictions))
        p90_abs = float(np.quantile(abs_errors, 0.90))
        within_90 = float((abs_errors <= 90.0).mean()) * 100.0

        cv_r2_mean: float | None = None
        cv_r2_std: float | None = None
        cv_mae_mean: float | None = None
        if self.config.cv_folds >= 2 and len(X_full) >= self.config.cv_folds:
            splitter = KFold(
                n_splits=self.config.cv_folds,
                shuffle=True,
                random_state=self.config.random_state,
            )
            cv_r2 = cross_val_score(pipeline, X_full, y_full, cv=splitter, scoring="r2")
            cv_neg_mae = cross_val_score(
                pipeline,
                X_full,
                y_full,
                cv=splitter,
                scoring="neg_mean_absolute_error",
            )
            cv_r2_mean = round(float(cv_r2.mean()), 4)
            cv_r2_std = round(float(cv_r2.std(ddof=1)), 4)
            cv_mae_mean = round(float(-cv_neg_mae.mean()), 2)

        metrics = ModelEvaluationMetrics(
            name=name,
            mae_usd=round(mae, 2),
            rmse_usd=round(rmse, 2),
            median_ae_usd=round(med_ae, 2),
            mape_pct=round(mape, 2),
            r2_score=round(r2, 4),
            cv_r2_mean=cv_r2_mean,
            cv_r2_std=cv_r2_std,
            cv_mae_mean=cv_mae_mean,
            residual_p90_abs_usd=round(p90_abs, 2),
            within_90_usd_pct=round(within_90, 2),
        )
        return metrics, predictions

    def train_and_evaluate(self) -> tuple[Pipeline, ModelTrainingReport]:
        """Run full training, model comparison, selection, and artifact saving."""
        X, y = self.load_dataset()
        numeric_features = [col for col in X.columns if col not in CATEGORICAL_FEATURES]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
        )

        candidates = build_candidate_pipelines(
            numeric_features=numeric_features,
            random_state=self.config.random_state,
            n_estimators=self.config.n_estimators,
            include_extended=self.config.include_extended_models,
        )

        evaluations: list[ModelEvaluationMetrics] = []
        best_r2 = float("-inf")
        best_name = ""
        best_pipeline: Pipeline | None = None
        best_predictions: np.ndarray | None = None

        print("=== MODEL EVALUATION RESULTS ===")
        for name, pipeline in candidates.items():
            metrics, preds = self.evaluate_pipeline(
                name=name,
                pipeline=pipeline,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                X_full=X,
                y_full=y,
            )
            evaluations.append(metrics)

            print(f"\n{name}:")
            print(f"  Mean Absolute Error (MAE): ${metrics.mae_usd:.2f}")
            print(f"  RMSE:                      ${metrics.rmse_usd:.2f}")
            print(f"  Median Absolute Error:     ${metrics.median_ae_usd:.2f}")
            print(f"  R² Score:                  {metrics.r2_score:.4f}")
            if metrics.cv_r2_mean is not None:
                print(
                    f"  {self.config.cv_folds}-Fold CV R² / MAE:       "
                    f"{metrics.cv_r2_mean:.4f} ± {metrics.cv_r2_std:.4f} | ${metrics.cv_mae_mean:.2f}"
                )

            if metrics.r2_score > best_r2:
                best_r2 = metrics.r2_score
                best_name = name
                best_pipeline = pipeline
                best_predictions = preds

        assert best_pipeline is not None and best_predictions is not None
        self.best_model_name = best_name
        self.best_model = best_pipeline

        best_metrics = next(m for m in evaluations if m.name == best_name)
        grouped_importance = extract_grouped_feature_importance(best_pipeline)
        brand_errors = compute_segment_errors(X_test, y_test, best_predictions, group_by="brand")
        tier_errors = compute_segment_errors(X_test, y_test, best_predictions, group_by="tier")

        report = ModelTrainingReport(
            trained_at_utc=datetime.now(timezone.utc).isoformat(),
            dataset_path=str(self.config.data_path),
            total_rows=int(len(X)),
            train_rows=int(len(X_train)),
            test_rows=int(len(X_test)),
            feature_columns=X.columns.tolist(),
            best_model_name=best_name,
            best_r2=best_metrics.r2_score,
            best_mae_usd=best_metrics.mae_usd,
            typical_error_margin_usd=round(best_metrics.mae_usd, 0),
            evaluations=evaluations,
            grouped_feature_importance_pct=grouped_importance,
            brand_error_breakdown=brand_errors,
            price_tier_error_breakdown=tier_errors,
        )
        self.report = report

        if not self.config.dry_run:
            self.config.model_output_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(best_pipeline, self.config.model_output_path)
            print(f"\nSaved best model ({best_name}) to {self.config.model_output_path}")

            if self.config.model_card_path is not None:
                self.config.model_card_path.parent.mkdir(parents=True, exist_ok=True)
                self.config.model_card_path.write_text(
                    json.dumps(asdict(report), indent=2),
                    encoding="utf-8",
                )
                print(f"Saved model evaluation card to {self.config.model_card_path}")
        else:
            print(f"\nDry-run complete. Best candidate: {best_name} (R² = {best_r2:.4f})")

        print("\n=== FEATURE IMPORTANCE SUMMARY (BEST MODEL) ===")
        for feat, pct in grouped_importance.items():
            print(f"  {feat:<20} {pct:>6.2f}%")

        return best_pipeline, report


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for smartphone price model training."""
    parser = argparse.ArgumentParser(
        description="Train, cross-validate, and benchmark smartphone launch price predictors."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET_PATH, help="Cleaned CSV path")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_MODEL_PATH, help="Output joblib path"
    )
    parser.add_argument(
        "--model-card",
        type=Path,
        default=DEFAULT_MODEL_CARD_PATH,
        help="JSON model card output path",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Holdout split fraction")
    parser.add_argument("--cv-folds", type=int, default=5, help="K-fold CV splits (0 to skip)")
    parser.add_argument("--n-estimators", type=int, default=200, help="Tree count for ensembles")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="Compare only Linear Regression and Random Forest",
    )
    parser.add_argument("--dry-run", action="store_true", help="Evaluate without writing files")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for training and evaluating the price prediction model."""
    args = parse_args()
    config = TrainingConfig(
        data_path=args.data,
        model_output_path=args.output,
        model_card_path=args.model_card,
        test_size=args.test_size,
        random_state=args.seed,
        cv_folds=args.cv_folds,
        n_estimators=args.n_estimators,
        include_extended_models=not args.core_only,
        dry_run=args.dry_run,
    )
    trainer = SmartphoneModelTrainer(config)
    trainer.train_and_evaluate()


if __name__ == "__main__":
    main()
