import json
import os
from datetime import datetime

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow import keras
from tensorflow.keras import layers, regularizers

# Hỗ trợ cả cách chạy như mô-đun và chạy trực tiếp từ thư mục predictor.
try:
    from .neural_features import (
        BASE_FEATURE_COUNT,
        SEQUENCE_FEATURE_COUNT,
        TIMELINE_STEPS,
        build_lifecycle_sequences,
        scale_lifecycle_sequences,
    )
except ImportError:
    from neural_features import (
        BASE_FEATURE_COUNT,
        SEQUENCE_FEATURE_COUNT,
        TIMELINE_STEPS,
        build_lifecycle_sequences,
        scale_lifecycle_sequences,
    )


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "cars_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "car_cnn_lstm.keras")
ENCODERS_PATH = os.path.join(BASE_DIR, "encoders.pkl")
PREPROCESSOR_PATH = os.path.join(BASE_DIR, "neural_preprocessor.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "neural_model_metrics.json")

CURRENT_YEAR = datetime.now().year
RANDOM_STATE = 42

CATEGORICAL_COLUMNS = [
    "hang_xe",
    "ten_xe",
    "nhien_lieu",
    "hop_so",
    "tinh_trang",
    "xuat_xu",
    "mau_xe",
]

NUMERIC_COLUMNS = [
    "nam_san_xuat",
    "km_da_di",
    "so_chu_so_huu",
    "gia_goc_trieu_vnd",
    "gia_ban_trieu_vnd",
]

FEATURE_COLUMNS = [
    "hang_xe_ma",
    "ten_xe_ma",
    "nam_san_xuat",
    "km_da_di",
    "nhien_lieu_ma",
    "hop_so_ma",
    "tinh_trang_ma",
    "so_chu_so_huu",
    "xuat_xu_ma",
    "mau_xe_ma",
    "gia_goc_trieu_vnd",
    "tuoi_xe",
    "km_per_year",
]

TARGET_COLUMN = "gia_ban_trieu_vnd"


# Đọc dữ liệu nguồn và loại các bản ghi thiếu, trùng hoặc sai miền giá trị.
def load_and_validate_data():
    print(f"Reading dataset: {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")

    required_columns = set(CATEGORICAL_COLUMNS + NUMERIC_COLUMNS)
    missing_columns = sorted(required_columns.difference(df.columns))
    # Dừng sớm khi tập dữ liệu thiếu bất kỳ cột bắt buộc nào.
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )

    df = df[CATEGORICAL_COLUMNS + NUMERIC_COLUMNS].copy()
    # Chuẩn hóa chuỗi phân loại và ép kiểu các trường số.
    for column in CATEGORICAL_COLUMNS:
        df[column] = df[column].astype("string").str.strip()
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    invalid_rows = df.isna().any(axis=1)
    # Loại các dòng có giá trị không thể chuyển đổi hoặc bị thiếu.
    if invalid_rows.any():
        print(f"Dropping {int(invalid_rows.sum())} rows with invalid values")
        df = df.loc[~invalid_rows].copy()

    duplicate_count = int(df.duplicated().sum())
    # Xóa mẫu trùng hoàn toàn để tránh làm lệch tập huấn luyện.
    if duplicate_count:
        print(f"Dropping {duplicate_count} duplicated rows")
        df = df.drop_duplicates().copy()

    # Kiểm tra các điều kiện tối thiểu trước khi tạo đặc trưng.
    if df.empty:
        raise ValueError("Dataset has no valid rows after validation")
    if (df["gia_ban_trieu_vnd"] <= 0).any():
        raise ValueError("gia_ban_trieu_vnd must be greater than zero")
    if (df["gia_goc_trieu_vnd"] <= 0).any():
        raise ValueError("gia_goc_trieu_vnd must be greater than zero")
    if (df["km_da_di"] < 0).any():
        raise ValueError("km_da_di cannot be negative")

    print(f"Validated {len(df):,} rows and {len(df.columns)} source columns")
    return df


# Mã hóa đặc trưng phân loại và bổ sung tuổi xe cùng kilomet mỗi năm.
def prepare_base_features(df):
    encoders = {}
    # Huấn luyện riêng một LabelEncoder cho từng cột phân loại.
    for column in CATEGORICAL_COLUMNS:
        encoder = LabelEncoder()
        df[f"{column}_ma"] = encoder.fit_transform(df[column])
        encoders[column] = encoder

    df["tuoi_xe"] = (CURRENT_YEAR - df["nam_san_xuat"]).clip(lower=0)
    df["km_per_year"] = df["km_da_di"] / (df["tuoi_xe"] + 1)
    return (
        df[FEATURE_COLUMNS].to_numpy(dtype=np.float32),
        df[TARGET_COLUMN].to_numpy(dtype=np.float32),
        encoders,
    )


# Chia dữ liệu, dựng chuỗi vòng đời và chuẩn hóa chỉ từ tập huấn luyện.
def split_and_scale(base_features, targets):
    indices = np.arange(len(base_features))
    # Tách tám mươi phần trăm train và chia đều phần còn lại cho validation cùng test.
    train_indices, remaining_indices = train_test_split(
        indices, test_size=0.2, random_state=RANDOM_STATE
    )
    validation_indices, test_indices = train_test_split(
        remaining_indices, test_size=0.5, random_state=RANDOM_STATE
    )

    # Biến mỗi bản ghi của từng tập thành chuỗi trạng thái vòng đời.
    train_sequences = build_lifecycle_sequences(base_features[train_indices])
    validation_sequences = build_lifecycle_sequences(
        base_features[validation_indices]
    )
    test_sequences = build_lifecycle_sequences(base_features[test_indices])

    # Fit bộ chuẩn hóa đặc trưng trên riêng dữ liệu train để tránh rò rỉ.
    feature_scaler = StandardScaler()
    feature_scaler.fit(
        train_sequences.reshape(-1, SEQUENCE_FEATURE_COUNT)
    )

    # Chuyển mục tiêu giá bán thành tỷ lệ giá còn lại so với giá gốc.
    depreciation_ratios = targets / base_features[:, 10]
    target_scaler = StandardScaler()
    target_scaler.fit(depreciation_ratios[train_indices].reshape(-1, 1))

    datasets = {
        "X_train": scale_lifecycle_sequences(train_sequences, feature_scaler),
        "X_validation": scale_lifecycle_sequences(
            validation_sequences, feature_scaler
        ),
        "X_test": scale_lifecycle_sequences(test_sequences, feature_scaler),
        "y_train": target_scaler.transform(
            depreciation_ratios[train_indices].reshape(-1, 1)
        ).astype(np.float32),
        "y_validation": target_scaler.transform(
            depreciation_ratios[validation_indices].reshape(-1, 1)
        ).astype(np.float32),
        "y_test": targets[test_indices],
        "test_original_price": base_features[test_indices, 10],
    }
    return datasets, feature_scaler, target_scaler


# Xây dựng mạng kết hợp CNN, LSTM và trạng thái xe mới nhất để dự đoán giá.
def build_model():
    inputs = keras.Input(
        shape=(TIMELINE_STEPS, SEQUENCE_FEATURE_COUNT),
        name="vehicle_lifecycle",
    )
    # Thêm nhiễu nhỏ khi huấn luyện để tăng khả năng khái quát.
    augmented = layers.GaussianNoise(0.02, name="training_data_augmentation")(
        inputs
    )

    # Nhánh CNN rút trích các mẫu cục bộ giữa những mốc vòng đời liền kề.
    cnn = layers.Conv1D(
        64, kernel_size=2, padding="same", activation="relu", name="cnn_conv_1"
    )(augmented)
    cnn = layers.BatchNormalization(name="cnn_batch_norm")(cnn)
    cnn = layers.Conv1D(
        32, kernel_size=2, padding="same", activation="relu", name="cnn_conv_2"
    )(cnn)
    cnn = layers.GlobalAveragePooling1D(name="cnn_pattern_summary")(cnn)

    # Nhánh LSTM học quan hệ khấu hao theo trình tự thời gian.
    sequence = layers.LSTM(
        48, dropout=0.1, name="lstm_depreciation_history"
    )(augmented)
    # Nhánh trực tiếp giữ toàn bộ đặc trưng của trạng thái hiện tại.
    latest_state = layers.Cropping1D(
        cropping=(TIMELINE_STEPS - 1, 0), name="latest_vehicle_state"
    )(inputs)
    latest_state = layers.Flatten()(latest_state)

    # Hợp nhất ba nhánh và suy luận tỷ lệ giá còn lại qua các lớp Dense.
    combined = layers.Concatenate(name="combined_ai_features")(
        [cnn, sequence, latest_state]
    )
    combined = layers.Dense(
        64,
        activation="relu",
        kernel_regularizer=regularizers.l2(1e-5),
        name="price_reasoning",
    )(combined)
    combined = layers.Dropout(0.15, name="uncertainty_dropout")(combined)
    combined = layers.Dense(32, activation="relu")(combined)
    output = layers.Dense(1, name="predicted_price")(combined)

    # Biên dịch mô hình với Adam và Huber để giảm ảnh hưởng của ngoại lệ giá.
    model = keras.Model(inputs=inputs, outputs=output, name="cnn_lstm_car_price")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.Huber(),
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model


# Chuyển đầu ra chuẩn hóa về giá thực và tính các thước đo trên tập kiểm tra.
def evaluate_model(model, datasets, target_scaler, history, n_samples):
    predicted_scaled = model.predict(datasets["X_test"], verbose=0)
    predicted_ratios = target_scaler.inverse_transform(predicted_scaled).ravel()
    # Giới hạn tỷ lệ dự đoán rồi nhân với giá gốc để khôi phục đơn vị triệu đồng.
    predicted_ratios = np.clip(predicted_ratios, 0.05, 1.2)
    predictions = predicted_ratios * datasets["test_original_price"]
    targets = datasets["y_test"]

    r2 = r2_score(targets, predictions)
    mae = mean_absolute_error(targets, predictions)
    mape = mean_absolute_percentage_error(targets, predictions) * 100
    epochs_trained = len(history.history["loss"])

    # Gom chỉ số chất lượng, kích thước tập và thông tin cấu trúc mô hình.
    metrics = {
        "r2": round(float(r2 * 100), 2),
        "mae": round(float(mae), 2),
        "mape": round(float(mape), 2),
        "n_samples": int(n_samples),
        "n_train": int(len(datasets["X_train"])),
        "n_validation": int(len(datasets["X_validation"])),
        "n_test": int(len(datasets["X_test"])),
        "model": "CNN1D + LSTM",
        "prediction_target": "gia_ban / gia_goc",
        "timeline_steps": TIMELINE_STEPS,
        "feature_count": SEQUENCE_FEATURE_COUNT,
        "epochs_trained": epochs_trained,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }

    print("Evaluation results:")
    print(f"  MAE : {metrics['mae']:.2f} million VND")
    print(f"  MAPE: {metrics['mape']:.2f}%")
    print(f"  R2  : {metrics['r2']:.2f}%")
    print(f"  Epochs: {epochs_trained}")
    return metrics


# Điều phối toàn bộ quá trình chuẩn bị dữ liệu, huấn luyện, đánh giá và lưu mô hình.
def train():
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    df = load_and_validate_data()
    base_features, targets, encoders = prepare_base_features(df)
    # Bảo đảm schema đặc trưng đồng bộ với hàm tạo chuỗi vòng đời.
    if base_features.shape[1] != BASE_FEATURE_COUNT:
        raise ValueError("Base feature definition is out of sync")

    datasets, feature_scaler, target_scaler = split_and_scale(
        base_features, targets
    )
    print(
        "Rows - train: "
        f"{len(datasets['X_train']):,}, validation: "
        f"{len(datasets['X_validation']):,}, test: "
        f"{len(datasets['X_test']):,}"
    )

    model = build_model()
    model.summary()
    # Dừng sớm và giảm tốc độ học khi validation loss không còn cải thiện.
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", patience=4, factor=0.5, min_lr=1e-5
        ),
    ]
    # Huấn luyện tối đa tám mươi epoch với dữ liệu validation riêng.
    history = model.fit(
        datasets["X_train"],
        datasets["y_train"],
        validation_data=(
            datasets["X_validation"],
            datasets["y_validation"],
        ),
        epochs=80,
        batch_size=128,
        callbacks=callbacks,
        verbose=2,
    )

    # Đánh giá và lưu đầy đủ mô hình, encoder, scaler cùng báo cáo chỉ số.
    metrics = evaluate_model(
        model, datasets, target_scaler, history, len(df)
    )
    model.save(MODEL_PATH)
    joblib.dump(encoders, ENCODERS_PATH, compress=3)
    joblib.dump(
        {
            "feature_scaler": feature_scaler,
            "target_scaler": target_scaler,
            "base_feature_count": BASE_FEATURE_COUNT,
            "sequence_feature_count": SEQUENCE_FEATURE_COUNT,
            "timeline_steps": TIMELINE_STEPS,
        },
        PREPROCESSOR_PATH,
        compress=3,
    )
    with open(METRICS_PATH, "w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, ensure_ascii=False, indent=2)

    print(f"Saved neural model: {MODEL_PATH}")
    print(f"Saved preprocessor: {PREPROCESSOR_PATH}")
    print(f"Saved encoders: {ENCODERS_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")
    return model, encoders, metrics


# Chỉ chạy huấn luyện khi tệp được gọi trực tiếp.
if __name__ == "__main__":
    train()
