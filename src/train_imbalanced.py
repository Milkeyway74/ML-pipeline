"""
Обучение моделей для дисбалансированных данных - ИСПРАВЛЕННАЯ ВЕРСИЯ
"""
import json
import logging
import time
import warnings
from collections import defaultdict  # noqa: F401
from datetime import datetime  # noqa: F401
from pathlib import Path  # noqa: F401
from typing import Any, Dict, List, Tuple  # noqa: F401

import joblib

# Утилиты
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd  # noqa: F401
import seaborn as sns
import yaml
from catboost import CatBoostClassifier
from imblearn.combine import SMOTETomek

# Методы борьбы с дисбалансом
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier

# Модели
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Метрики и валидация
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class FraudDetectionTrainer:
    """Класс для обучения моделей fraud detection"""

    def __init__(self, config_path="config.yaml", params_path="params.yaml"):
        self.config = self._load_config(config_path)
        self.params = self._load_config(params_path)
        self.setup_mlflow()
        self.results = []

    def _load_config(self, path):
        """Загрузка конфигурации"""
        with open(path, "r") as f:
            return yaml.safe_load(f)

    def setup_mlflow(self):
        """Настройка MLflow"""
        mlflow.set_tracking_uri(self.config["mlflow"]["tracking_uri"])
        mlflow.set_experiment(self.config["mlflow"]["experiment_name"])

    def load_data(self):
        """Загрузка данных"""
        logger.info("Загрузка данных...")

        X_train = np.load(f"{self.config['data']['processed_path']}X_train.npy")
        y_train = np.load(f"{self.config['data']['processed_path']}y_train.npy")
        X_val = np.load(f"{self.config['data']['processed_path']}X_val.npy")
        y_val = np.load(f"{self.config['data']['processed_path']}y_val.npy")
        X_test = np.load(f"{self.config['data']['processed_path']}X_test.npy")
        y_test = np.load(f"{self.config['data']['processed_path']}y_test.npy")

        # Загружаем имена фич
        with open(f"{self.config['model']['model_path']}selected_features.json", "r") as f:
            self.feature_names = json.load(f)

        logger.info("Данные загружены:")
        logger.info(f"  Train: {X_train.shape}, Class 1: {y_train.sum()} ({y_train.sum()/len(y_train)*100:.3f}%)")
        logger.info(f"  Val: {X_val.shape}, Class 1: {y_val.sum()} ({y_val.sum()/len(y_val)*100:.3f}%)")
        logger.info(f"  Test: {X_test.shape}, Class 1: {y_test.sum()} ({y_test.sum()/len(y_test)*100:.3f}%)")

        return X_train, y_train, X_val, y_val, X_test, y_test

    def create_sampling_strategy(self, technique, X_train, y_train):
        """Создание стратегии семплирования"""

        if technique == "none":
            return None, X_train, y_train

        elif technique == "smote":
            sampler = SMOTE(
                random_state=self.params["prepare"]["random_state"],
                k_neighbors=self.params["imbalance_handling"]["smote"]["k_neighbors"],
                sampling_strategy=self.params["imbalance_handling"]["smote"]["sampling_strategy"],
            )
            X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)

        elif technique == "adasyn":
            sampler = ADASYN(
                random_state=self.params["prepare"]["random_state"],
                sampling_strategy=self.params["imbalance_handling"]["smote"]["sampling_strategy"],
            )
            X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)

        elif technique == "undersampling":
            sampler = RandomUnderSampler(
                random_state=self.params["prepare"]["random_state"],
                sampling_strategy=self.params["imbalance_handling"]["undersampling"]["sampling_strategy"],
            )
            X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)

        elif technique == "smote_tomek":
            sampler = SMOTETomek(
                random_state=self.params["prepare"]["random_state"],
                smote=SMOTE(sampling_strategy=self.params["imbalance_handling"]["smote"]["sampling_strategy"]),
            )
            X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)

        else:
            return None, X_train, y_train

        logger.info(
            f"  После {technique}: {X_resampled.shape}, Class 1: {y_resampled.sum()} ({y_resampled.sum()/len(y_resampled)*100:.2f}%)"
        )
        return sampler, X_resampled, y_resampled

    def create_model_grid(self, technique):
        """Создание сетки моделей"""

        models_config = []

        # Random Forest
        if "random_forest" in self.params["models_to_train"]:
            rf_params = self.params["hyperparameters"]["random_forest"].copy()

            # Настройка class_weight в зависимости от техники
            if technique != "class_weight":
                rf_params["class_weight"] = [None]

            models_config.append(
                {
                    "name": "random_forest",
                    "estimator": RandomForestClassifier(
                        random_state=self.params["prepare"]["random_state"],
                        n_jobs=1,  # GridSearch будет контролировать параллелизм
                    ),
                    "param_grid": rf_params,
                }
            )

        # XGBoost
        if "xgboost" in self.params["models_to_train"]:
            xgb_params = self.params["hyperparameters"]["xgboost"].copy()

            models_config.append(
                {
                    "name": "xgboost",
                    "estimator": XGBClassifier(
                        random_state=self.params["prepare"]["random_state"],
                        n_jobs=1,
                        verbosity=0,
                        use_label_encoder=False,
                        eval_metric="logloss",
                    ),
                    "param_grid": xgb_params,
                }
            )

        # LightGBM
        if "lightgbm" in self.params["models_to_train"]:
            lgb_params = self.params["hyperparameters"]["lightgbm"].copy()

            models_config.append(
                {
                    "name": "lightgbm",
                    "estimator": LGBMClassifier(
                        random_state=self.params["prepare"]["random_state"],
                        n_jobs=1,
                        verbose=-1,
                    ),
                    "param_grid": lgb_params,
                }
            )

        # Logistic Regression
        if "logistic_regression" in self.params["models_to_train"]:
            lr_params = self.params["hyperparameters"]["logistic_regression"].copy()

            models_config.append(
                {
                    "name": "logistic_regression",
                    "estimator": LogisticRegression(
                        random_state=self.params["prepare"]["random_state"],
                        max_iter=10000,  # Увеличиваем для сходимости
                    ),
                    "param_grid": lr_params,
                }
            )

        # CatBoost
        if "catboost" in self.params["models_to_train"]:
            cat_params = self.params["hyperparameters"]["catboost"].copy()

            models_config.append(
                {
                    "name": "catboost",
                    "estimator": CatBoostClassifier(
                        random_state=self.params["prepare"]["random_state"],
                        verbose=False,
                        thread_count=1,
                    ),
                    "param_grid": cat_params,
                }
            )

        return models_config

    def calculate_business_metrics(self, y_true, y_pred, y_prob):
        """Расчет бизнес-метрик для fraud detection"""

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        metrics = {
            # Стандартные метрики
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0,
            "average_precision": average_precision_score(y_true, y_prob),
            # Бизнес-метрики
            "true_positive_rate": tp / (tp + fn) if (tp + fn) > 0 else 0,
            "false_positive_rate": fp / (fp + tn) if (fp + tn) > 0 else 0,
            "true_negative_rate": tn / (tn + fp) if (tn + fp) > 0 else 0,
            "false_negative_rate": fn / (fn + tp) if (fn + tp) > 0 else 0,
            # Абсолютные значения
            "true_positives": int(tp),
            "false_positives": int(fp),
            "true_negatives": int(tn),
            "false_negatives": int(fn),
            # Cost-based метрики
            "total_cost": fp * self.config["evaluation"]["cost_matrix"]["fp_cost"]
            + fn * self.config["evaluation"]["cost_matrix"]["fn_cost"],
            "cost_per_transaction": 0,
        }

        metrics["cost_per_transaction"] = metrics["total_cost"] / len(y_true)

        return metrics

    def find_optimal_threshold(self, y_true, y_prob):
        """Поиск оптимального порога по бизнес-стоимости"""

        thresholds = np.arange(0.1, 0.9, 0.05)
        costs = []

        fp_cost = self.config["evaluation"]["cost_matrix"]["fp_cost"]
        fn_cost = self.config["evaluation"]["cost_matrix"]["fn_cost"]

        for threshold in thresholds:
            y_pred = (y_prob >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            cost = fp * fp_cost + fn * fn_cost
            costs.append(cost)

        optimal_idx = np.argmin(costs)
        optimal_threshold = thresholds[optimal_idx]
        min_cost = costs[optimal_idx]

        return optimal_threshold, min_cost

    def evaluate_model(self, model, X_test, y_test, model_name, technique):
        """Расширенная оценка модели"""

        # Получаем вероятности
        y_prob = model.predict_proba(X_test)[:, 1]

        # Оценка с порогом 0.5
        y_pred_05 = (y_prob >= 0.5).astype(int)
        metrics_05 = self.calculate_business_metrics(y_test, y_pred_05, y_prob)

        # Поиск оптимального порога
        optimal_threshold, min_cost = self.find_optimal_threshold(y_test, y_prob)
        y_pred_opt = (y_prob >= optimal_threshold).astype(int)
        metrics_opt = self.calculate_business_metrics(y_test, y_pred_opt, y_prob)

        # Кривые
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_prob)

        results = {
            "model_name": model_name,
            "technique": technique,
            "metrics_threshold_05": metrics_05,
            "metrics_optimal": metrics_opt,
            "optimal_threshold": float(optimal_threshold),
            "min_cost": float(min_cost),
            "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
            "pr_curve": {
                "precision": precision_curve.tolist(),
                "recall": recall_curve.tolist(),
            },
            "y_true": y_test.tolist(),
            "y_prob": y_prob.tolist(),
            "y_pred_optimal": y_pred_opt.tolist(),
        }

        return results

    def log_results_to_mlflow(self, model, results, training_time, model_config):
        """Логирование результатов в MLflow"""

        run_name = f"{results['model_name']}_{results['technique']}"

        with mlflow.start_run(run_name=run_name, nested=True):
            # Логируем параметры
            mlflow.log_params(model.get_params())
            mlflow.log_param("sampling_technique", results["technique"])
            mlflow.log_param("model_name", results["model_name"])

            # Логируем метрики с порогом 0.5
            for metric, value in results["metrics_threshold_05"].items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(f"threshold_0.5_{metric}", value)

            # Логируем оптимальные метрики
            mlflow.log_metric("optimal_threshold", results["optimal_threshold"])
            mlflow.log_metric("min_cost", results["min_cost"])

            for metric, value in results["metrics_optimal"].items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(f"optimal_{metric}", value)

            # Логируем время обучения
            mlflow.log_metric("training_time_seconds", training_time)

            # Логируем модель
            mlflow.sklearn.log_model(model, "model")

            # Логируем кривые как артефакты
            self.save_and_log_curves(results)

            # Логируем confusion matrix
            self.save_and_log_confusion_matrix(results)

    def save_and_log_curves(self, results):
        """Сохранение и логирование кривых"""

        # ROC Curve
        plt.figure(figsize=(10, 8))
        plt.plot(
            results["roc_curve"]["fpr"],
            results["roc_curve"]["tpr"],
            label=f"ROC (AUC = {results['metrics_threshold_05']['roc_auc']:.3f})",
        )
        plt.plot([0, 1], [0, 1], "k--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curve - {results['model_name']} ({results['technique']})")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("roc_curve.png", dpi=150)
        plt.close()

        mlflow.log_artifact("roc_curve.png")

        # Precision-Recall Curve
        plt.figure(figsize=(10, 8))
        plt.plot(
            results["pr_curve"]["recall"],
            results["pr_curve"]["precision"],
            label=f"PR (AP = {results['metrics_threshold_05']['average_precision']:.3f})",
        )
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"Precision-Recall Curve - {results['model_name']} ({results['technique']})")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("pr_curve.png", dpi=150)
        plt.close()

        mlflow.log_artifact("pr_curve.png")

    def save_and_log_confusion_matrix(self, results):
        """Сохранение confusion matrix"""

        cm = confusion_matrix(results["y_true"], results["y_pred_optimal"])

        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Legit", "Fraud"],
            yticklabels=["Legit", "Fraud"],
        )
        plt.title(f"Confusion Matrix (threshold={results['optimal_threshold']:.2f})")
        plt.ylabel("Actual")
        plt.xlabel("Predicted")
        plt.tight_layout()
        plt.savefig("confusion_matrix.png", dpi=150)
        plt.close()

        mlflow.log_artifact("confusion_matrix.png")

    def train_model_with_technique(self, model_config, technique, X_train, y_train, X_val, y_val):
        """Обучение модели с конкретной техникой борьбы с дисбалансом"""

        logger.info(f"\nОбучение {model_config['name']} с техникой {technique}")

        # Применяем технику семплирования
        sampler, X_resampled, y_resampled = self.create_sampling_strategy(technique, X_train, y_train)

        # Настройка class_weight для техники class_weight
        if technique == "class_weight":
            if "class_weight" in model_config["param_grid"]:
                model_config["param_grid"]["class_weight"] = ["balanced"]
            elif "scale_pos_weight" in model_config["param_grid"]:
                # Для XGBoost/LightGBM рассчитываем оптимальный weight
                ratio = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
                model_config["param_grid"]["scale_pos_weight"] = [ratio]

        # Создаем pipeline если нужен семплер
        if sampler is not None:
            pipeline = ImbPipeline([("sampler", sampler), ("classifier", model_config["estimator"])])

            # Адаптируем param_grid для pipeline
            param_grid = {f"classifier__{k}": v for k, v in model_config["param_grid"].items()}
            estimator = pipeline
        else:
            estimator = model_config["estimator"]
            param_grid = model_config["param_grid"]

        # Настраиваем кросс-валидацию
        cv = StratifiedKFold(
            n_splits=self.params["grid_search"]["cv"],
            shuffle=True,
            random_state=self.params["prepare"]["random_state"],
        )

        # Создаем GridSearchCV
        grid_search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            scoring=self.params["grid_search"]["scoring"],
            cv=cv,
            refit=self.params["grid_search"]["refit"],
            n_jobs=self.params["grid_search"]["n_jobs"],
            verbose=self.params["grid_search"]["verbose"],
            return_train_score=self.params["grid_search"]["return_train_score"],
        )

        # Обучение
        start_time = time.time()
        grid_search.fit(X_resampled, y_resampled)
        training_time = time.time() - start_time

        # Получаем лучшую модель
        best_model = grid_search.best_estimator_

        # Если использовали pipeline, получаем классификатор
        if sampler is not None:
            best_model = best_model.named_steps["classifier"]

        logger.info(f"  Лучшие параметры: {grid_search.best_params_}")
        logger.info(f"  Лучший CV {self.params['grid_search']['scoring']}: {grid_search.best_score_:.4f}")
        logger.info(f"  Время обучения: {training_time:.2f} сек")

        return best_model, grid_search, training_time

    def select_best_model_overall(self):
        """Выбор лучшей модели по комбинации метрик"""

        if not self.results:
            logger.error("Нет результатов для выбора!")
            return None

        # Рассчитываем скоринг для каждой модели
        scores = []

        for result in self.results:
            # Берем оптимальные метрики
            metrics = result["evaluation"]["metrics_optimal"]

            # Комбинированный score
            # Веса: ROC-AUC (30%), Precision (20%), Recall (25%), Cost (25%)
            score = (
                0.3 * metrics["roc_auc"]
                + 0.2 * metrics["precision"]
                + 0.25 * metrics["recall"]
                + 0.25 * (1 - metrics["cost_per_transaction"] / 100)  # Нормализуем cost
            )

            # Штраф за низкий precision (ложные срабатывания дороги)
            if metrics["precision"] < 0.8:
                score *= 0.8

            scores.append(
                {
                    "model_name": result["model_name"],
                    "technique": result["technique"],
                    "score": score,
                    "roc_auc": metrics["roc_auc"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "cost": metrics["cost_per_transaction"],
                    "result": result,
                }
            )

        # Сортировка по score
        scores.sort(key=lambda x: x["score"], reverse=True)

        # Выводим топ-3
        logger.info("\n" + "=" * 60)
        logger.info("ТОП-3 МОДЕЛИ:")
        logger.info("=" * 60)

        for i, item in enumerate(scores[:3], 1):
            logger.info(f"\n{i}. {item['model_name']} ({item['technique']}):")
            logger.info(f"   Score: {item['score']:.4f}")
            logger.info(f"   ROC-AUC: {item['roc_auc']:.4f}")
            logger.info(f"   Precision: {item['precision']:.4f}")
            logger.info(f"   Recall: {item['recall']:.4f}")
            logger.info(f"   Cost per transaction: {item['cost']:.4f}")

        best_result = scores[0]["result"]

        logger.info("\n" + "=" * 60)
        logger.info("ВЫБРАНА ЛУЧШАЯ МОДЕЛЬ:")
        logger.info(f"  {best_result['model_name']} с техникой {best_result['technique']}")
        logger.info(f"  ROC-AUC: {best_result['evaluation']['metrics_optimal']['roc_auc']:.4f}")
        logger.info(f"  Precision: {best_result['evaluation']['metrics_optimal']['precision']:.4f}")
        logger.info(f"  Recall: {best_result['evaluation']['metrics_optimal']['recall']:.4f}")
        logger.info(f"  Оптимальный порог: {best_result['evaluation']['optimal_threshold']:.3f}")

        return best_result

    def save_best_model(self, best_result):
        """Сохранение лучшей модели и конфигурации"""

        model_name = best_result["model_name"]
        technique = best_result["technique"]

        # Сохраняем модель
        model_path = f"{self.config['model']['model_path']}best_{model_name}_{technique}.pkl"
        joblib.dump(best_result["model"], model_path)

        # Сохраняем threshold
        threshold_path = f"{self.config['model']['model_path']}threshold.json"
        with open(threshold_path, "w") as f:
            json.dump(
                {
                    "optimal_threshold": best_result["evaluation"]["optimal_threshold"],
                    "model_name": model_name,
                    "technique": technique,
                },
                f,
                indent=2,
            )

        # Обновляем конфиг
        self.config["production"]["best_model"] = model_name
        self.config["production"]["best_technique"] = technique
        self.config["production"]["model_path"] = model_path
        self.config["production"]["threshold"] = best_result["evaluation"]["optimal_threshold"]
        self.config["production"]["metrics"] = best_result["evaluation"]["metrics_optimal"]

        with open("config.yaml", "w") as f:
            yaml.dump(self.config, f, default_flow_style=False)

        logger.info(f"\n✅ Лучшая модель сохранена: {model_path}")
        logger.info(f"✅ Порог сохранен: {threshold_path}")

        return model_path

    def run(self):
        """Основной метод запуска обучения"""

        logger.info("=" * 60)
        logger.info("ЗАПУСК ОБУЧЕНИЯ FRAUD DETECTION МОДЕЛЕЙ")
        logger.info("=" * 60)

        # Загрузка данных
        X_train, y_train, X_val, y_val, X_test, y_test = self.load_data()

        # Объединяем train и val для обучения
        X_train_full = np.vstack([X_train, X_val])
        y_train_full = np.hstack([y_train, y_val])

        # Основной run в MLflow
        with mlflow.start_run(run_name="fraud_detection_experiment"):
            # Логируем общую информацию
            mlflow.log_param("dataset", "fraud_detection")
            mlflow.log_param(
                "imbalance_ratio",
                f"{len(y_train_full[y_train_full==0])/len(y_train_full[y_train_full==1]):.0f}:1",
            )
            mlflow.log_param("n_features", X_train_full.shape[1])

            # Перебираем техники борьбы с дисбалансом
            techniques = self.params["imbalance_handling"]["techniques"]

            for technique in techniques:
                logger.info(f"\n{'='*40}")
                logger.info(f"ТЕХНИКА: {technique.upper()}")
                logger.info(f"{'='*40}")

                # Создаем конфигурации моделей для этой техники
                model_configs = self.create_model_grid(technique)

                for model_config in model_configs:
                    try:
                        # Обучение модели
                        (
                            model,
                            grid_search,
                            training_time,
                        ) = self.train_model_with_technique(
                            model_config,
                            technique,
                            X_train_full,
                            y_train_full,
                            X_val,
                            y_val,
                        )

                        # Оценка на тестовых данных
                        evaluation = self.evaluate_model(model, X_test, y_test, model_config["name"], technique)

                        # Логируем в MLflow
                        self.log_results_to_mlflow(model, evaluation, training_time, model_config)

                        # Сохраняем результаты
                        self.results.append(
                            {
                                "model_name": model_config["name"],
                                "technique": technique,
                                "model": model,
                                "grid_search": grid_search,
                                "training_time": training_time,
                                "evaluation": evaluation,
                            }
                        )

                    except Exception as e:
                        logger.error(f"Ошибка при обучении {model_config['name']} с {technique}: {e}")
                        continue

            # Выбираем лучшую модель
            best_result = self.select_best_model_overall()

            if best_result:
                # Сохраняем лучшую модель
                model_path = self.save_best_model(best_result)

                # Логируем информацию о лучшей модели
                mlflow.log_param("best_model", best_result["model_name"])
                mlflow.log_param("best_technique", best_result["technique"])
                mlflow.log_metric(
                    "best_roc_auc",
                    best_result["evaluation"]["metrics_optimal"]["roc_auc"],
                )
                mlflow.log_artifact(model_path)

                logger.info("\n" + "=" * 60)
                logger.info("ОБУЧЕНИЕ ЗАВЕРШЕНО УСПЕШНО!")
                logger.info("=" * 60)
            else:
                logger.error("Не удалось выбрать лучшую модель!")


def main():
    """Точка входа"""
    trainer = FraudDetectionTrainer()
    trainer.run()


if __name__ == "__main__":
    main()
