"""
Загрузка и подготовка данных fraud detection
"""
import json
import logging
import warnings
from pathlib import Path

import numpy as np  # noqa: F401
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    return config


def create_directories():
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("models").mkdir(parents=True, exist_ok=True)


def load_data(filepath):
    """Загрузка данных fraud detection"""
    df = pd.read_csv(filepath)

    # Логирование информации о данных
    logger.info(f"Загружен датасет: {df.shape}")
    logger.info(f"Колонки: {list(df.columns)}")

    # Анализ дисбаланса
    class_counts = df["Class"].value_counts()
    logger.info("\nРаспределение классов:")
    logger.info(f"  Class 0 (не мошенничество): {class_counts[0]} ({class_counts[0]/len(df)*100:.2f}%)")
    logger.info(f"  Class 1 (мошенничество): {class_counts[1]} ({class_counts[1]/len(df)*100:.2f}%)")
    logger.info(f"  Дисбаланс: {class_counts[0]/class_counts[1]:.0f}:1")

    return df, class_counts


def explore_data(df, class_counts=None):
    """Исследовательский анализ данных"""

    if class_counts is None:
        # Если class_counts не передан, вычисляем его
        class_counts = df["Class"].value_counts()

    # 1. Проверка на пропуски
    missing = df.isnull().sum()
    if missing.any():
        logger.warning(f"Пропуски в данных:\n{missing[missing > 0]}")
    else:
        logger.info("Пропусков нет")

    # 2. Проверка на дубликаты
    duplicates = df.duplicated().sum()
    logger.info(f"Дубликатов: {duplicates}")
    if duplicates > 0:
        df = df.drop_duplicates()
        logger.info(f"Новый размер датасета: {len(df)}")

    # 3. Анализ Amount и Time
    logger.info("\nСтатистика Amount:")
    logger.info(f"  Min: {df['Amount'].min():.2f}")
    logger.info(f"  Max: {df['Amount'].max():.2f}")
    logger.info(f"  Mean: {df['Amount'].mean():.2f}")
    logger.info(f"  Std: {df['Amount'].std():.2f}")

    # 4. Проверка V-признаков
    v_columns = [f"V{i}" for i in range(1, 29)]
    logger.info(f"\nКоличество V-признаков: {len(v_columns)}")

    # 5. Корреляция с целевой переменной
    correlations = df[v_columns + ["Amount"]].corrwith(df["Class"]).abs().sort_values(ascending=False)
    top_correlated = correlations.head(10)
    logger.info("\nТоп-10 признаков по корреляции с Class:")
    for feat, corr in top_correlated.items():
        logger.info(f"  {feat}: {corr:.4f}")

    return {
        "class_ratio": class_counts[0] / class_counts[1],
        "class_counts": class_counts.to_dict(),
        "top_features": top_correlated.index.tolist(),
        "missing_values": int(missing.sum()),
    }


def handle_imbalance_split(df, config, params):
    """Разделение данных с учетом дисбаланса"""

    # Сначала отделяем тестовую выборку (сохраняем распределение)
    stratify = df["Class"] if params.get("stratify", True) else None

    # Train+Val / Test split
    train_val_df, test_df = train_test_split(
        df,
        test_size=config["model"]["test_size"],
        random_state=config["model"]["random_state"],
        stratify=stratify,
        shuffle=True,
    )

    # Train / Val split
    val_size = config["model"]["validation_size"]
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size / (1 - config["model"]["test_size"]),  # Относительный размер
        random_state=config["model"]["random_state"],
        stratify=train_val_df["Class"] if params.get("stratify", True) else None,
        shuffle=True,
    )

    # Логирование размеров
    logger.info("\nРазмеры выборок:")
    logger.info(f"  Train: {train_df.shape} ({len(train_df)/len(df)*100:.1f}%)")
    logger.info(f"  Validation: {val_df.shape} ({len(val_df)/len(df)*100:.1f}%)")
    logger.info(f"  Test: {test_df.shape} ({len(test_df)/len(df)*100:.1f}%)")

    # Логирование распределения классов
    for name, dataset in [
        ("Train", train_df),
        ("Validation", val_df),
        ("Test", test_df),
    ]:
        counts = dataset["Class"].value_counts()
        logger.info(f"\n{name} set class distribution:")
        logger.info(f"  Class 0: {counts[0]} ({counts[0]/len(dataset)*100:.2f}%)")
        logger.info(f"  Class 1: {counts[1]} ({counts[1]/len(dataset)*100:.2f}%)")

    return train_df, val_df, test_df


def save_datasets(train_df, val_df, test_df, config):
    """Сохранение разделенных данных"""

    # Сохраняем сырые split'ы
    train_df.to_csv(f"{config['data']['processed_path']}train_raw.csv", index=False)
    val_df.to_csv(f"{config['data']['processed_path']}val_raw.csv", index=False)
    test_df.to_csv(f"{config['data']['processed_path']}test_raw.csv", index=False)

    # Сохраняем объединенный train+val для некоторых методов
    train_val_df = pd.concat([train_df, val_df])
    train_val_df.to_csv(f"{config['data']['processed_path']}train_val_raw.csv", index=False)

    logger.info(f"\nДанные сохранены в {config['data']['processed_path']}")

    return train_val_df


def main():
    """Основная функция подготовки данных"""
    config = load_config()
    params = yaml.safe_load(open("params.yaml"))

    create_directories()

    logger.info("=" * 60)
    logger.info("ПОДГОТОВКА ДАННЫХ FRAUD DETECTION")
    logger.info("=" * 60)

    # Загрузка данных
    logger.info(f"\nЗагрузка данных из {config['data']['raw_path']}")
    df, class_counts = load_data(config["data"]["raw_path"])

    # Исследовательский анализ
    data_info = explore_data(df, class_counts)

    # Сохраняем информацию о данных
    with open(f"{config['data']['processed_path']}data_info.json", "w") as f:
        json.dump(data_info, f, indent=2)

    # Разделение данных
    logger.info("\nРазделение данных...")
    train_df, val_df, test_df = handle_imbalance_split(df, config, params["prepare"])

    # Сохранение
    save_datasets(train_df, val_df, test_df, config)

    logger.info("\n✅ Подготовка данных завершена!")

    return train_df, val_df, test_df, data_info


if __name__ == "__main__":
    train_df, val_df, test_df, data_info = main()
