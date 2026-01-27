"""
Оценка модели fraud detection с бизнес-метриками
"""
import json
import logging
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudDetectionEvaluator:
    """Оценщик модели fraud detection"""

    def __init__(self, config_path="config.yaml"):
        self.config = self._load_config(config_path)
        self.setup_directories()

    def _load_config(self, path):
        with open(path, "r") as f:
            return yaml.safe_load(f)

    def setup_directories(self):
        Path("evaluation").mkdir(exist_ok=True)
        Path("reports").mkdir(exist_ok=True)

    def load_model_and_data(self):
        """Загрузка модели и данных"""

        # Загрузка модели
        model_path = self.config["production"]["model_path"]
        model = joblib.load(model_path)

        # Загрузка threshold
        with open(f"{self.config['model']['model_path']}threshold.json", "r") as f:
            threshold_info = json.load(f)

        # Загрузка данных
        X_test = np.load(f"{self.config['data']['processed_path']}X_test.npy")
        y_test = np.load(f"{self.config['data']['processed_path']}y_test.npy")

        # Загрузка feature names
        with open(f"{self.config['model']['model_path']}selected_features.json", "r") as f:
            feature_names = json.load(f)

        logger.info(f"Загружена модель: {model_path}")
        logger.info(f"Оптимальный порог: {threshold_info['optimal_threshold']}")
        logger.info(f"Test data: {X_test.shape}")

        return model, threshold_info, X_test, y_test, feature_names

    def calculate_cost_based_metrics(self, y_true, y_pred, y_prob=None):
        """Расчет бизнес-метрик"""

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        metrics = {
            "confusion_matrix": {
                "true_negatives": int(tn),
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "true_positives": int(tp),
            },
            "rates": {
                "true_positive_rate": tp / (tp + fn) if (tp + fn) > 0 else 0,
                "false_positive_rate": fp / (fp + tn) if (fp + tn) > 0 else 0,
                "precision": tp / (tp + fp) if (tp + fp) > 0 else 0,
                "recall": tp / (tp + fn) if (tp + fn) > 0 else 0,
                "specificity": tn / (tn + fp) if (tn + fp) > 0 else 0,
            },
            "business_impact": {
                "frauds_caught": int(tp),
                "frauds_missed": int(fn),
                "false_alarms": int(fp),
                "fraud_capture_rate": tp / (tp + fn) if (tp + fn) > 0 else 0,
                "false_alarm_rate": fp / (fp + tn) if (fp + tn) > 0 else 0,
            },
            "cost_analysis": {
                "fn_cost_per_case": self.config["evaluation"]["cost_matrix"]["fn_cost"],
                "fp_cost_per_case": self.config["evaluation"]["cost_matrix"]["fp_cost"],
                "total_fn_cost": fn * self.config["evaluation"]["cost_matrix"]["fn_cost"],
                "total_fp_cost": fp * self.config["evaluation"]["cost_matrix"]["fp_cost"],
                "total_cost": (
                    fn * self.config["evaluation"]["cost_matrix"]["fn_cost"] + fp * self.config["evaluation"]["cost_matrix"]["fp_cost"]
                ),
                "cost_per_transaction": 0,
            },
        }

        metrics["cost_analysis"]["cost_per_transaction"] = metrics["cost_analysis"]["total_cost"] / len(y_true)

        # ROC-AUC если есть вероятности
        if y_prob is not None:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            metrics["roc_auc"] = auc(fpr, tpr)

            # Precision-Recall AUC
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            metrics["pr_auc"] = auc(recall, precision)
            metrics["average_precision"] = average_precision_score(y_true, y_prob)

        return metrics

    def find_cost_optimal_threshold(self, y_true, y_prob):
        """Поиск порога, минимизирующего бизнес-стоимость"""

        thresholds = np.linspace(0.01, 0.99, 50)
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

        return optimal_threshold, min_cost, thresholds, costs

    def create_visualizations(self, y_true, y_pred, y_prob, metrics, threshold):
        """Создание визуализаций"""

        # 1. Confusion Matrix Heatmap
        plt.figure(figsize=(10, 8))
        cm = np.array(
            [
                [
                    metrics["confusion_matrix"]["true_negatives"],
                    metrics["confusion_matrix"]["false_positives"],
                ],
                [
                    metrics["confusion_matrix"]["false_negatives"],
                    metrics["confusion_matrix"]["true_positives"],
                ],
            ]
        )

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Legit (0)", "Fraud (1)"],
            yticklabels=["Legit (0)", "Fraud (1)"],
        )
        plt.title(f"Confusion Matrix (Threshold = {threshold:.3f})")
        plt.ylabel("Actual")
        plt.xlabel("Predicted")
        plt.tight_layout()
        plt.savefig("evaluation/confusion_matrix.png", dpi=150, bbox_inches="tight")
        plt.close()

        # 2. ROC Curve
        if "roc_auc" in metrics:
            fpr, tpr, _ = roc_curve(y_true, y_prob)

            plt.figure(figsize=(10, 8))
            plt.plot(
                fpr,
                tpr,
                color="darkorange",
                lw=2,
                label=f'ROC curve (AUC = {metrics["roc_auc"]:.3f})',
            )
            plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title("Receiver Operating Characteristic (ROC) Curve")
            plt.legend(loc="lower right")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig("evaluation/roc_curve.png", dpi=150, bbox_inches="tight")
            plt.close()

        # 3. Precision-Recall Curve
        if "pr_auc" in metrics:
            precision, recall, _ = precision_recall_curve(y_true, y_prob)

            plt.figure(figsize=(10, 8))
            plt.plot(
                recall,
                precision,
                color="green",
                lw=2,
                label=f'PR curve (AP = {metrics["average_precision"]:.3f})',
            )
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title("Precision-Recall Curve")
            plt.legend(loc="upper right")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig("evaluation/pr_curve.png", dpi=150, bbox_inches="tight")
            plt.close()

        # 4. Cost vs Threshold
        (
            optimal_threshold,
            min_cost,
            thresholds,
            costs,
        ) = self.find_cost_optimal_threshold(y_true, y_prob)

        plt.figure(figsize=(10, 8))
        plt.plot(thresholds, costs, "b-", label="Total Cost")
        plt.axvline(
            x=threshold,
            color="r",
            linestyle="--",
            label=f"Current threshold ({threshold:.3f})",
        )
        plt.axvline(
            x=optimal_threshold,
            color="g",
            linestyle="--",
            label=f"Optimal threshold ({optimal_threshold:.3f})",
        )
        plt.xlabel("Threshold")
        plt.ylabel("Total Cost")
        plt.title("Cost vs Classification Threshold")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("evaluation/cost_vs_threshold.png", dpi=150, bbox_inches="tight")
        plt.close()

        # 5. Feature Importance (если модель поддерживает)
        try:
            model = joblib.load(self.config["production"]["model_path"])
            if hasattr(model, "feature_importances_"):
                with open(f"{self.config['model']['model_path']}selected_features.json", "r") as f:
                    feature_names = json.load(f)

                importances = model.feature_importances_
                indices = np.argsort(importances)[::-1][:20]  # Топ-20

                plt.figure(figsize=(12, 8))
                plt.bar(range(len(indices)), importances[indices])
                plt.xticks(
                    range(len(indices)),
                    [feature_names[i] for i in indices],
                    rotation=45,
                    ha="right",
                )
                plt.xlabel("Features")
                plt.ylabel("Importance")
                plt.title("Top 20 Feature Importances")
                plt.tight_layout()
                plt.savefig("evaluation/feature_importance.png", dpi=150, bbox_inches="tight")
                plt.close()
        except Exception:
            pass

    def generate_business_report(self, metrics, threshold, model_info, y_true=None, y_prob=None):
        """Генерация бизнес-отчета"""

        report = {
            "executive_summary": {
                "model_name": model_info["model_name"],
                "deployment_status": "READY" if metrics["roc_auc"] > 0.95 else "REVIEW_NEEDED",
                "key_metric": metrics["roc_auc"],
                "business_impact": f"${metrics['cost_analysis']['total_cost']:,.2f}",
                "recommendation": self._get_recommendation(metrics),
            },
            "performance_metrics": {
                "roc_auc": metrics.get("roc_auc", 0),
                "average_precision": metrics.get("average_precision", 0),
                "precision": metrics["rates"]["precision"],
                "recall": metrics["rates"]["recall"],
                "f1_score": 2
                * (metrics["rates"]["precision"] * metrics["rates"]["recall"])
                / (metrics["rates"]["precision"] + metrics["rates"]["recall"])
                if (metrics["rates"]["precision"] + metrics["rates"]["recall"]) > 0
                else 0,
            },
            "business_metrics": {
                "fraud_capture_rate": metrics["business_impact"]["fraud_capture_rate"],
                "false_alarm_rate": metrics["business_impact"]["false_alarm_rate"],
                "frauds_caught": metrics["business_impact"]["frauds_caught"],
                "frauds_missed": metrics["business_impact"]["frauds_missed"],
                "false_alarms": metrics["business_impact"]["false_alarms"],
                "total_transactions": len(y_true) if "y_true" in locals() else "N/A",
            },
            "cost_analysis": metrics["cost_analysis"],
            "threshold_analysis": {
                "current_threshold": threshold,
                "cost_optimal_threshold": self.find_cost_optimal_threshold(y_true, y_prob)[0] if "y_prob" in locals() else "N/A",
                "suggested_action": self._get_threshold_action(metrics, threshold),
            },
            "model_configuration": model_info,
        }

        # Сохраняем JSON отчет
        with open("evaluation/business_report.json", "w") as f:
            json.dump(report, f, indent=2)

        # Генерируем Markdown отчет
        self._generate_markdown_report(report)

        return report

    def _get_recommendation(self, metrics):
        """Получение рекомендации на основе метрик"""

        if metrics["roc_auc"] >= 0.98:
            return "Модель отличного качества. Рекомендуется к немедленному внедрению."
        elif metrics["roc_auc"] >= 0.95:
            return "Модель хорошего качества. Рекомендуется к внедрению с мониторингом."
        elif metrics["roc_auc"] >= 0.90:
            return "Модель приемлемого качества. Требуется доработка и тестирование."
        else:
            return "Модель требует значительного улучшения. Не рекомендуется к внедрению."

    def _get_threshold_action(self, metrics, current_threshold):
        """Рекомендация по настройке порога"""

        precision = metrics["rates"]["precision"]
        recall = metrics["rates"]["recall"]

        if precision < 0.8 and recall > 0.8:
            return f"Увеличить порог с {current_threshold:.3f} для уменьшения ложных срабатываний"
        elif precision > 0.9 and recall < 0.7:
            return f"Уменьшить порог с {current_threshold:.3f} для обнаружения большего числа мошенничеств"
        else:
            return f"Порог {current_threshold:.3f} сбалансирован. Рекомендуется оставить как есть."

    def _generate_markdown_report(self, report):
        """Генерация Markdown отчета"""

        md_report = f"""# Business Report: Fraud Detection Model

## Executive Summary
- **Model**: {report['model_configuration']['model_name']}
- **Status**: {report['executive_summary']['deployment_status']}
- **ROC-AUC**: {report['performance_metrics']['roc_auc']:.4f}
- **Business Impact**: {report['executive_summary']['business_impact']}
- **Recommendation**: {report['executive_summary']['recommendation']}

## Performance Metrics
| Metric | Value |
|--------|-------|
| ROC-AUC | {report['performance_metrics']['roc_auc']:.4f} |
| Average Precision | {report['performance_metrics']['average_precision']:.4f} |
| Precision | {report['performance_metrics']['precision']:.4f} |
| Recall | {report['performance_metrics']['recall']:.4f} |
| F1-Score | {report['performance_metrics']['f1_score']:.4f} |

## Business Impact
| Metric | Value |
|--------|-------|
| Fraud Capture Rate | {report['business_metrics']['fraud_capture_rate']:.2%} |
| False Alarm Rate | {report['business_metrics']['false_alarm_rate']:.2%} |
| Frauds Caught | {report['business_metrics']['frauds_caught']} |
| Frauds Missed | {report['business_metrics']['frauds_missed']} |
| False Alarms | {report['business_metrics']['false_alarms']} |

## Cost Analysis
| Cost Type | Amount |
|-----------|--------|
| False Positive Cost (per case) | ${report['cost_analysis']['fp_cost_per_case']} |
| False Negative Cost (per case) | ${report['cost_analysis']['fn_cost_per_case']} |
| Total FP Cost | ${report['cost_analysis']['total_fp_cost']:,.2f} |
| Total FN Cost | ${report['cost_analysis']['total_fn_cost']:,.2f} |
| **Total Cost** | **${report['cost_analysis']['total_cost']:,.2f}** |
| Cost per Transaction | ${report['cost_analysis']['cost_per_transaction']:.4f} |

## Threshold Analysis
- **Current Threshold**: {report['threshold_analysis']['current_threshold']:.3f}
- **Suggested Action**: {report['threshold_analysis']['suggested_action']}

---

*Report generated on: {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")}*
"""

        with open("evaluation/business_report.md", "w") as f:
            f.write(md_report)

    def run(self):
        """Основной метод запуска оценки"""

        logger.info("=" * 60)
        logger.info("БИЗНЕС-ОЦЕНКА МОДЕЛИ FRAUD DETECTION")
        logger.info("=" * 60)

        # Загрузка модели и данных
        (
            model,
            threshold_info,
            X_test,
            y_test,
            feature_names,
        ) = self.load_model_and_data()

        # Предсказания
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= threshold_info["optimal_threshold"]).astype(int)

        # Расчет метрик
        logger.info("Расчет бизнес-метрик...")
        metrics = self.calculate_cost_based_metrics(y_test, y_pred, y_prob)

        # Создание визуализаций
        logger.info("Создание визуализаций...")
        self.create_visualizations(y_test, y_pred, y_prob, metrics, threshold_info["optimal_threshold"])

        # Генерация отчета
        logger.info("Генерация бизнес-отчета...")
        model_info = {
            "model_name": threshold_info["model_name"],
            "technique": threshold_info.get("technique", "unknown"),
            "optimal_threshold": threshold_info["optimal_threshold"],
        }

        # ИСПРАВЛЕНИЕ: убрали переменную 'report', оставили только вызов функции
        self.generate_business_report(metrics, threshold_info["optimal_threshold"], model_info, y_true=y_test, y_prob=y_prob)

        # Вывод сводки
        logger.info("\n" + "=" * 60)
        logger.info("СВОДКА ОЦЕНКИ")
        logger.info("=" * 60)
        logger.info(f"ROC-AUC: {metrics.get('roc_auc', 0):.4f}")
        logger.info(f"Precision: {metrics['rates']['precision']:.4f}")
        logger.info(f"Recall: {metrics['rates']['recall']:.4f}")
        logger.info(f"Frauds Caught: {metrics['business_impact']['frauds_caught']}")
        logger.info(f"Frauds Missed: {metrics['business_impact']['frauds_missed']}")
        logger.info(f"Total Cost: ${metrics['cost_analysis']['total_cost']:,.2f}")
        logger.info(f"Cost per Transaction: ${metrics['cost_analysis']['cost_per_transaction']:.4f}")

        logger.info("\n✅ Отчеты сохранены в папке 'evaluation/'")

        # Проверка готовности к продакшену
        if metrics.get("roc_auc", 0) >= self.config["production"]["deploy_threshold_roc_auc"]:
            logger.info("\n✅ МОДЕЛЬ ГОТОВА К ПРОДАКШЕНУ!")
            logger.info(f"   ROC-AUC ({metrics.get('roc_auc', 0):.4f}) >= {self.config['production']['deploy_threshold_roc_auc']}")
        else:
            logger.info("\n⚠️  МОДЕЛЬ ТРЕБУЕТ ДОРАБОТКИ")
            logger.info(f"   ROC-AUC ({metrics.get('roc_auc', 0):.4f}) < {self.config['production']['deploy_threshold_roc_auc']}")


def main():
    evaluator = FraudDetectionEvaluator()
    evaluator.run()


if __name__ == "__main__":
    main()
