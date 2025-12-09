import math
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NUMERIC_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET_COLUMN = "Outcome"
RANDOM_STATE = 42


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Загружено {len(df)} объектов с признаками: {', '.join(df.columns)}")
    return df


def preprocess(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    work_df = df.copy()
    zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for column in zero_as_missing:
        mask = work_df[column] == 0
        if mask.any():
            median_value = work_df.loc[~mask, column].median()
            work_df.loc[mask, column] = median_value
            print(f"Столбец {column}: {mask.sum()} нулей заменены на медиану {median_value:.2f}")
    features = work_df.drop(columns=[TARGET_COLUMN])
    target = work_df[TARGET_COLUMN]
    return features, target


def describe_and_visualize(df: pd.DataFrame) -> pd.DataFrame:
    stats = (
        df[NUMERIC_COLUMNS]
        .describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
        .round(2)
    )
    print("\nОписательная статистика:\n", stats)
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(stats, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(stats.columns)))
    ax.set_xticklabels(stats.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(stats.index)))
    ax.set_yticklabels(stats.index)
    for i in range(len(stats.index)):
        for j in range(len(stats.columns)):
            ax.text(j, i, stats.iloc[i, j], ha="center", va="center", color="white", fontsize=8)
    ax.set_title("Описательная статистика признаков")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    stats_path = Path("stats_heatmap.png")
    fig.tight_layout()
    fig.savefig(stats_path, dpi=200)
    plt.close(fig)
    print(f"График с описательной статистикой сохранён в {stats_path.resolve()}")
    return stats


def train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(random_state)
    indices = rng.permutation(len(X))
    test_count = math.floor(len(X) * test_size)
    test_idx = indices[:test_count]
    train_idx = indices[test_count:]
    return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]


def standardize(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, pd.Series, pd.Series]:
    mean = train_df.mean()
    std = train_df.std(ddof=0).replace(0, 1)
    X_train = ((train_df - mean) / std).to_numpy(dtype=float)
    X_test = ((test_df - mean) / std).to_numpy(dtype=float)
    return X_train, X_test


class LogisticRegressionScratch:
    def __init__(
        self,
        learning_rate: float = 0.01,
        n_iter: int = 1000,
        optimizer: str = "gd",
        tol: float = 1e-6,
        damping: float = 1e-4,
    ) -> None:
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.optimizer = optimizer
        self.tol = tol
        self.damping = damping
        self.weights: np.ndarray | None = None
        self.loss_history: list[float] = []

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    @staticmethod
    def _loss(pred: np.ndarray, target: np.ndarray) -> float:
        eps = 1e-12
        loss = -np.mean(target * np.log(pred + eps) + (1 - target) * np.log(1 - pred + eps))
        return float(loss)

    @staticmethod
    def _add_bias(X: np.ndarray) -> np.ndarray:
        bias = np.ones((X.shape[0], 1))
        return np.hstack([bias, X])

    def fit(self, X: np.ndarray, y: Iterable[int]) -> "LogisticRegressionScratch":
        y_arr = np.asarray(y, dtype=float)
        Xb = self._add_bias(X)
        n_samples, n_features = Xb.shape
        self.weights = np.zeros(n_features)
        self.loss_history.clear()

        for iteration in range(self.n_iter):
            logits = Xb @ self.weights
            probs = self._sigmoid(logits)
            gradient = (Xb.T @ (probs - y_arr)) / n_samples

            if self.optimizer == "gd":
                step = self.learning_rate * gradient
            elif self.optimizer == "newton":
                R = probs * (1 - probs)
                hessian = (Xb.T @ (Xb * R[:, None])) / n_samples
                hessian += self.damping * np.eye(n_features)
                try:
                    step = np.linalg.solve(hessian, gradient)
                except np.linalg.LinAlgError:
                    print("Гессиан вырожден, переключаюсь на градиентный шаг")
                    step = self.learning_rate * gradient
                if self.learning_rate != 1.0:
                    step = self.learning_rate * step
            else:
                raise ValueError(f"Неизвестный оптимизатор: {self.optimizer}")

            self.weights -= step
            loss_value = self._loss(probs, y_arr)
            self.loss_history.append(loss_value)

            if np.linalg.norm(step) < self.tol:
                print(f"Итерация {iteration}: достигнут критерий остановки")
                break

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Сначала нужно обучить модель")
        Xb = self._add_bias(X)
        return self._sigmoid(Xb @ self.weights)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "accuracy": round(accuracy, 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def run_experiments(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
    experiments = [
        {"learning_rate": 0.01, "n_iter": 2000, "optimizer": "gd"},
        {"learning_rate": 0.05, "n_iter": 1500, "optimizer": "gd"},
        {"learning_rate": 0.1, "n_iter": 800, "optimizer": "gd"},
        {"learning_rate": 1.0, "n_iter": 50, "optimizer": "newton"},
        {"learning_rate": 0.5, "n_iter": 100, "optimizer": "newton"},
    ]
    rows = []
    for config in experiments:
        model = LogisticRegressionScratch(**config)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = classification_metrics(y_test, preds)
        rows.append({**config, **metrics, "loss_final": round(model.loss_history[-1], 4)})
        print(
            "Конфигурация",
            config,
            "-> метрики",
            metrics,
            f"финальная потеря {model.loss_history[-1]:.4f}",
        )
    return pd.DataFrame(rows)


def main() -> None:
    dataset_path = Path(__file__).with_name("diabetes.csv")
    df = load_dataset(dataset_path)
    features, target = preprocess(df)
    describe_and_visualize(features.join(target))

    X_train_df, X_test_df, y_train, y_test = train_test_split(features, target, test_size=0.2)
    print(f"Размеры выборок: train={len(X_train_df)}, test={len(X_test_df)}")

    X_train, X_test = standardize(X_train_df, X_test_df)
    y_train_arr = y_train.to_numpy()
    y_test_arr = y_test.to_numpy()

    results_df = run_experiments(X_train, y_train_arr, X_test, y_test_arr)
    print("\nИтоговая таблица гиперпараметров:")
    print(results_df)
    results_path = Path("logreg_results.csv")
    results_df.to_csv(results_path, index=False)
    print(f"Таблица сохранена в {results_path.resolve()}")


if __name__ == "__main__":
    main()
