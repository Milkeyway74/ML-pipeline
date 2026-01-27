"""
Feature engineering для fraud detection
"""
import json
import logging

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.preprocessing import RobustScaler, StandardScaler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    return config


def load_datasets(config):
    """Загрузка разделенных данных"""
    train_df = pd.read_csv(f"{config['data']['processed_path']}train_raw.csv")
    val_df = pd.read_csv(f"{config['data']['processed_path']}val_raw.csv")
    test_df = pd.read_csv(f"{config['data']['processed_path']}test_raw.csv")

    logger.info(f"Загружены данные: Train={train_df.shape}, Val={val_df.shape}, Test={test_df.shape}")
    return train_df, val_df, test_df


def handle_time_feature(df):
    """Обработка временного признака"""
    # Time обычно представляет секунды с первой транзакции
    df = df.copy()

    # Нормализуем Time
    df["Time_norm"] = df["Time"] / 3600  # Переводим в часы

    # Создаем циклические фичи
    df["Time_sin"] = np.sin(2 * np.pi * df["Time_norm"] / 24)  # Суточные циклы
    df["Time_cos"] = np.cos(2 * np.pi * df["Time_norm"] / 24)

    # Разбиваем на интервалы
    df["Time_of_day"] = df["Time_norm"] % 24
    df["Hour_of_day"] = (df["Time_of_day"]).astype(int)

    return df


def handle_amount_feature(df):
    """Обработка суммы транзакции"""
    df = df.copy()

    # Логарифмическое преобразование (Amount часто имеет skewed distribution)
    df["Amount_log"] = np.log1p(df["Amount"])

    # Стандартизация
    df["Amount_scaled"] = (df["Amount"] - df["Amount"].mean()) / df["Amount"].std()

    # Бинаризация больших сумм
    df["Amount_large"] = (df["Amount"] > df["Amount"].quantile(0.95)).astype(int)

    return df


def create_interaction_features(df, config):
    """Создание фич взаимодействия"""
    df = df.copy()

    # Взаимодействие Amount с наиболее коррелированными V-фичами
    # (определяем из data_info.json)
    try:
        with open(f"{config['data']['processed_path']}data_info.json", "r") as f:
            data_info = json.load(f)
        top_features = data_info.get("top_features", [f"V{i}" for i in range(1, 10)])
    except Exception:
        top_features = [f"V{i}" for i in range(1, 10)]

    # Взаимодействие с Amount
    for feature in top_features[:5]:  # Берем топ-5
        if feature in df.columns:
            df[f"{feature}_amount"] = df[feature] * df["Amount_log"]

    # Квадраты наиболее важных признаков
    for feature in top_features[:3]:
        if feature in df.columns:
            df[f"{feature}_squared"] = df[feature] ** 2

    return df


def scale_features(train_df, val_df, test_df, config):
    """Масштабирование признаков"""

    # Разделяем признаки и таргет
    # feature_cols = config["features"]["numerical"] + ["Time", "Amount"]

    # RobustScaler лучше для данных с выбросами
    scaler_time = RobustScaler()
    scaler_amount = RobustScaler()

    # Масштабирование Time и Amount отдельно
    train_df["Time_scaled"] = scaler_time.fit_transform(train_df[["Time"]])
    val_df["Time_scaled"] = scaler_time.transform(val_df[["Time"]])
    test_df["Time_scaled"] = scaler_time.transform(test_df[["Time"]])

    train_df["Amount_scaled_robust"] = scaler_amount.fit_transform(train_df[["Amount"]])
    val_df["Amount_scaled_robust"] = scaler_amount.transform(val_df[["Amount"]])
    test_df["Amount_scaled_robust"] = scaler_amount.transform(test_df[["Amount"]])

    # Для V-признаков используем StandardScaler (они уже PCA-преобразованы)
    v_columns = [f"V{i}" for i in range(1, 29)]
    scaler_v = StandardScaler()

    train_df[v_columns] = scaler_v.fit_transform(train_df[v_columns])
    val_df[v_columns] = scaler_v.transform(val_df[v_columns])
    test_df[v_columns] = scaler_v.transform(test_df[v_columns])

    # Сохраняем скейлеры
    joblib.dump(scaler_time, f"{config['model']['model_path']}scaler_time.pkl")
    joblib.dump(scaler_amount, f"{config['model']['model_path']}scaler_amount.pkl")
    joblib.dump(scaler_v, f"{config['model']['model_path']}scaler_v.pkl")

    return train_df, val_df, test_df


def select_features(train_df, val_df, test_df, config):
    """Отбор признаков"""

    # Разделяем X и y
    X_train = train_df.drop(["Class", "Time", "Amount"], axis=1, errors="ignore")
    y_train = train_df["Class"]

    X_val = val_df.drop(["Class", "Time", "Amount"], axis=1, errors="ignore")
    y_val = val_df["Class"]

    X_test = test_df.drop(["Class", "Time", "Amount"], axis=1, errors="ignore")
    y_test = test_df["Class"]

    # Используем взаимную информацию для бинарной классификации
    selector = SelectKBest(score_func=mutual_info_classif, k=30)  # Выбираем 30 лучших фич

    X_train_selected = selector.fit_transform(X_train, y_train)
    X_val_selected = selector.transform(X_val)
    X_test_selected = selector.transform(X_test)

    # Получаем имена выбранных фич
    selected_features = X_train.columns[selector.get_support()].tolist()

    logger.info(f"Выбрано {len(selected_features)} признаков:")
    for i, feat in enumerate(selected_features[:10], 1):
        logger.info(f"  {i}. {feat}")

    if len(selected_features) > 10:
        logger.info(f"  ... и еще {len(selected_features) - 10} признаков")

    # Сохраняем селектор
    joblib.dump(selector, f"{config['model']['model_path']}feature_selector.pkl")

    # Сохраняем имена выбранных фич
    with open(f"{config['model']['model_path']}selected_features.json", "w") as f:
        json.dump(selected_features, f)

    return (
        X_train_selected,
        y_train,
        X_val_selected,
        y_val,
        X_test_selected,
        y_test,
        selected_features,
    )


def save_features(X_train, y_train, X_val, y_val, X_test, y_test, selected_features, config):
    """Сохранение признаков"""

    # Сохраняем как numpy arrays
    np.save(f"{config['data']['processed_path']}X_train.npy", X_train)
    np.save(f"{config['data']['processed_path']}y_train.npy", y_train)
    np.save(f"{config['data']['processed_path']}X_val.npy", X_val)
    np.save(f"{config['data']['processed_path']}y_val.npy", y_val)
    np.save(f"{config['data']['processed_path']}X_test.npy", X_test)
    np.save(f"{config['data']['processed_path']}y_test.npy", y_test)

    # Сохраняем информацию о фичах
    feature_info = {
        "selected_features": selected_features,
        "n_features": len(selected_features),
        "train_shape": X_train.shape,
        "val_shape": X_val.shape,
        "test_shape": X_test.shape,
    }

    with open(f"{config['data']['processed_path']}feature_info.json", "w") as f:
        json.dump(feature_info, f, indent=2)

    logger.info("\nСохранены признаки:")
    logger.info(f"  Train: {X_train.shape}")
    logger.info(f"  Validation: {X_val.shape}")
    logger.info(f"  Test: {X_test.shape}")

    return feature_info


def main():
    """Основная функция feature engineering"""
    config = load_config()

    logger.info("=" * 60)
    logger.info("FEATURE ENGINEERING ДЛЯ FRAUD DETECTION")
    logger.info("=" * 60)

    # Загрузка данных
    train_df, val_df, test_df = load_datasets(config)

    # Обработка Time
    logger.info("\nОбработка Time фичи...")
    train_df = handle_time_feature(train_df)
    val_df = handle_time_feature(val_df)
    test_df = handle_time_feature(test_df)

    # Обработка Amount
    logger.info("Обработка Amount фичи...")
    train_df = handle_amount_feature(train_df)
    val_df = handle_amount_feature(val_df)
    test_df = handle_amount_feature(test_df)

    # Создание фич взаимодействия
    logger.info("Создание interaction фич...")
    train_df = create_interaction_features(train_df, config)
    val_df = create_interaction_features(val_df, config)
    test_df = create_interaction_features(test_df, config)

    # Масштабирование
    logger.info("Масштабирование признаков...")
    train_df, val_df, test_df = scale_features(train_df, val_df, test_df, config)

    # Отбор признаков
    logger.info("Отбор признаков...")
    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        selected_features,
    ) = select_features(train_df, val_df, test_df, config)

    # Сохранение
    logger.info("Сохранение признаков...")
    feature_info = save_features(X_train, y_train, X_val, y_val, X_test, y_test, selected_features, config)

    logger.info("\n✅ Feature engineering завершен!")

    return feature_info


if __name__ == "__main__":
    feature_info = main()
