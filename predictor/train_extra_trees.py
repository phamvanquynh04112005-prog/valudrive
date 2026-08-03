import inspect
import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupShuffleSplit, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "cars_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "car_extra_trees.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "model_metrics.json")

CURRENT_YEAR = datetime.now().year
RANDOM_STATE = 42
PRICE_SOURCE_COLUMN = "nguon_gia"
PRICE_SOURCE_REAL = "gia_giao_dich_thuc"
PRICE_SOURCE_ESTIMATED = "gia_uoc_luong"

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
    "tuoi_xe",
    "km_per_year",
]

FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS
TARGET_COLUMN = "gia_ban_trieu_vnd"
N_ESTIMATORS = 150
MIN_SAMPLES_LEAF = 3


# Khởi tạo TargetEncoder tương thích với nhiều phiên bản scikit-learn.
def _make_target_encoder():
    """Support both scikit-learn 1.3 and its newer CV API."""
    shuffle_default = inspect.signature(TargetEncoder).parameters[
        "shuffle"
    ].default
    # Dùng KFold tùy biến cho API cũ không nhận tham số shuffle trực tiếp.
    if shuffle_default == "deprecated":
        return TargetEncoder(
            smooth="auto",
            cv=KFold(
                n_splits=5,
                shuffle=True,
                random_state=RANDOM_STATE,
            ),
        )
    return TargetEncoder(
        smooth="auto",
        cv=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


# Ghép bước mã hóa cột với bộ hồi quy Extra Trees thành pipeline dự đoán.
def build_model():
    # Target-encode cột phân loại và giữ nguyên các đặc trưng số.
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", _make_target_encoder(), CATEGORICAL_COLUMNS),
            ("numeric", "passthrough", NUMERIC_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    # Cấu hình rừng cây ngẫu nhiên có lá tối thiểu để hạn chế quá khớp.
    regressor = ExtraTreesRegressor(
        n_estimators=N_ESTIMATORS,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        max_features=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


# Đọc, kiểm toán và tạo đặc trưng dẫn xuất cho dữ liệu huấn luyện Extra Trees.
def load_and_validate_data(path=DATASET_PATH, current_year=CURRENT_YEAR):
    dataframe = pd.read_csv(path, encoding="utf-8-sig")
    source_columns = (
        CATEGORICAL_COLUMNS
        + [
            "nam_san_xuat",
            "km_da_di",
            "so_chu_so_huu",
            "gia_goc_trieu_vnd",
            TARGET_COLUMN,
        ]
    )
    missing_columns = sorted(set(source_columns).difference(dataframe.columns))
    # Dừng xử lý khi thiếu cột nguồn bắt buộc.
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )

    dataframe = dataframe.copy()
    # Gắn nhãn ước lượng cho bộ dữ liệu cũ chưa lưu nguồn giá.
    if PRICE_SOURCE_COLUMN not in dataframe.columns:
        dataframe[PRICE_SOURCE_COLUMN] = PRICE_SOURCE_ESTIMATED

    # Chuẩn hóa cột phân loại và ép kiểu tất cả trường số.
    for column in CATEGORICAL_COLUMNS:
        dataframe[column] = dataframe[column].astype("string").str.strip()
    for column in (
        "nam_san_xuat",
        "km_da_di",
        "so_chu_so_huu",
        "gia_goc_trieu_vnd",
        TARGET_COLUMN,
    ):
        dataframe[column] = pd.to_numeric(dataframe[column], errors="coerce")

    # Đánh dấu riêng dòng thiếu, sai miền, nằm trong tương lai và bị trùng.
    invalid_rows = dataframe[source_columns].isna().any(axis=1)
    invalid_value = (
        (dataframe["gia_goc_trieu_vnd"] <= 0)
        | (dataframe[TARGET_COLUMN] <= 0)
        | (dataframe["km_da_di"] < 0)
        | (dataframe["so_chu_so_huu"] < 1)
    )
    future_rows = dataframe["nam_san_xuat"] > current_year
    duplicate_rows = dataframe.duplicated(subset=source_columns).astype(bool)

    # Ghi số lượng lỗi theo từng loại để đưa vào báo cáo huấn luyện.
    audit = {
        "rows_read": int(len(dataframe)),
        "invalid_rows_removed": int((invalid_rows | invalid_value).sum()),
        "future_rows_removed": int(future_rows.sum()),
        "duplicate_rows_removed": int(duplicate_rows.sum()),
        "current_year": int(current_year),
    }

    keep_rows = ~invalid_rows & ~invalid_value & ~future_rows & ~duplicate_rows
    dataframe = dataframe.loc[keep_rows].copy()
    # Không cho phép tiếp tục nếu mọi bản ghi đều bị loại.
    if dataframe.empty:
        raise ValueError("Dataset has no valid rows after validation")

    # Chuẩn hóa nguồn giá về đúng hai nhãn được hệ thống hỗ trợ.
    allowed_sources = {PRICE_SOURCE_REAL, PRICE_SOURCE_ESTIMATED}
    dataframe[PRICE_SOURCE_COLUMN] = (
        dataframe[PRICE_SOURCE_COLUMN].astype("string").str.strip()
    )
    unknown_source = ~dataframe[PRICE_SOURCE_COLUMN].isin(allowed_sources)
    dataframe.loc[unknown_source, PRICE_SOURCE_COLUMN] = PRICE_SOURCE_ESTIMATED

    dataframe["nam_san_xuat"] = dataframe["nam_san_xuat"].astype(int)
    # Tạo tuổi xe, kilomet mỗi năm, nhóm xe và tỷ lệ giá mục tiêu.
    dataframe["tuoi_xe"] = (
        current_year - dataframe["nam_san_xuat"]
    ).clip(lower=0)
    dataframe["km_per_year"] = dataframe["km_da_di"] / (
        dataframe["tuoi_xe"] + 1
    )
    dataframe["vehicle_group"] = (
        dataframe["hang_xe"].astype(str)
        + "|"
        + dataframe["ten_xe"].astype(str)
    )
    dataframe["target_ratio"] = (
        dataframe[TARGET_COLUMN] / dataframe["gia_goc_trieu_vnd"]
    ).clip(0.05, 1.2)

    audit["rows_valid"] = int(len(dataframe))
    audit["price_source_counts"] = {
        str(key): int(value)
        for key, value in dataframe[PRICE_SOURCE_COLUMN].value_counts().items()
    }
    return dataframe.reset_index(drop=True), audit


# Chia ngẫu nhiên dữ liệu theo tỷ lệ tám mươi, mười và mười phần trăm.
def build_random_split(dataframe):
    indices = np.arange(len(dataframe))
    train_indices, remaining_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )
    validation_indices, test_indices = train_test_split(
        remaining_indices,
        test_size=0.5,
        random_state=RANDOM_STATE,
    )
    return train_indices, validation_indices, test_indices


# Dùng hai năm mới nhất lần lượt làm tập test và validation theo thời gian.
def build_temporal_split(dataframe, current_year=CURRENT_YEAR):
    available_years = sorted(dataframe["nam_san_xuat"].unique())
    test_candidates = [year for year in available_years if year <= current_year]
    # Yêu cầu ít nhất ba năm để mỗi phần dữ liệu có phạm vi thời gian riêng.
    if len(test_candidates) < 3:
        raise ValueError("Temporal split requires at least three manufacturing years")

    test_year = test_candidates[-1]
    validation_year = test_candidates[-2]
    train_indices = dataframe.index[
        dataframe["nam_san_xuat"] < validation_year
    ].to_numpy()
    validation_indices = dataframe.index[
        dataframe["nam_san_xuat"] == validation_year
    ].to_numpy()
    test_indices = dataframe.index[
        dataframe["nam_san_xuat"] == test_year
    ].to_numpy()
    # Chặn trường hợp một trong ba phần dữ liệu không có mẫu.
    if not len(train_indices) or not len(validation_indices) or not len(test_indices):
        raise ValueError("Temporal split produced an empty partition")
    return train_indices, validation_indices, test_indices


# Tách toàn bộ nhóm hãng và dòng xe khỏi train để kiểm tra khả năng gặp xe mới.
def build_group_split(dataframe):
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )
    train_indices, test_indices = next(
        splitter.split(
            dataframe[FEATURE_COLUMNS],
            dataframe["target_ratio"],
            groups=dataframe["vehicle_group"],
        )
    )
    return train_indices, np.array([], dtype=int), test_indices


# Tính MAE, MAPE, RMSE và R2 cho hai dãy giá thực cùng giá dự đoán.
def calculate_metrics(actual_prices, predicted_prices):
    actual_prices = np.asarray(actual_prices, dtype=float)
    predicted_prices = np.asarray(predicted_prices, dtype=float)
    r2 = None
    # Chỉ tính R2 khi có đủ mẫu và giá thực không phải hằng số.
    if len(actual_prices) >= 2 and not np.allclose(
        actual_prices, actual_prices[0]
    ):
        r2 = round(float(r2_score(actual_prices, predicted_prices) * 100), 2)
    return {
        "samples": int(len(actual_prices)),
        "mae": round(float(mean_absolute_error(actual_prices, predicted_prices)), 2),
        "mape": round(
            float(mean_absolute_percentage_error(actual_prices, predicted_prices) * 100),
            2,
        ),
        "rmse": round(
            float(mean_squared_error(actual_prices, predicted_prices) ** 0.5),
            2,
        ),
        "r2": r2,
    }


# Nhóm mẫu theo nhãn và tính bộ chỉ số độc lập cho từng nhóm.
def _metrics_by_group(actual, predicted, labels):
    result = {}
    labels = pd.Series(labels, dtype="string").fillna("khong_xac_dinh")
    # Áp mặt nạ từng nhãn để tái sử dụng hàm tính chỉ số chung.
    for label in sorted(labels.unique()):
        mask = labels.to_numpy() == label
        result[str(label)] = calculate_metrics(actual[mask], predicted[mask])
    return result


# Lập báo cáo chất lượng theo phân khúc giá, hãng, độ mới và nguồn giá.
def build_segment_report(train_frame, test_frame, actual, predicted):
    price_segments = pd.cut(
        actual,
        bins=[-np.inf, 300, 700, 1500, np.inf],
        labels=[
            "duoi_300_trieu",
            "tu_300_den_duoi_700_trieu",
            "tu_700_den_duoi_1500_trieu",
            "tu_1500_trieu_tro_len",
        ],
        right=False,
    )
    # Phân biệt nhóm xe đã gặp và chưa từng xuất hiện trong tập train.
    known_groups = set(train_frame["vehicle_group"])
    novelty = np.where(
        test_frame["vehicle_group"].isin(known_groups),
        "da_gap_khi_train",
        "chua_tung_gap",
    )
    return {
        "by_price_segment": _metrics_by_group(actual, predicted, price_segments),
        "by_brand": _metrics_by_group(actual, predicted, test_frame["hang_xe"]),
        "by_vehicle_novelty": _metrics_by_group(actual, predicted, novelty),
        "by_price_source": _metrics_by_group(
            actual,
            predicted,
            test_frame[PRICE_SOURCE_COLUMN],
        ),
    }


# Chuyển tỷ lệ giá dự đoán đã chặn ngưỡng thành giá bán theo giá gốc.
def predict_prices(model, feature_frame, original_prices):
    predicted_ratios = np.clip(model.predict(feature_frame), 0.05, 1.2)
    return predicted_ratios * np.asarray(original_prices, dtype=float)


# Huấn luyện và đánh giá một cách chia dữ liệu với cùng cấu hình mô hình.
def evaluate_split(dataframe, split_name, split_indices):
    train_indices, validation_indices, test_indices = split_indices
    train_frame = dataframe.iloc[train_indices]
    test_frame = dataframe.iloc[test_indices]
    model = build_model()
    # Fit mô hình trên phần train rồi dự đoán giá cho phần test.
    model.fit(
        train_frame[FEATURE_COLUMNS],
        train_frame["target_ratio"],
    )
    predicted = predict_prices(
        model,
        test_frame[FEATURE_COLUMNS],
        test_frame["gia_goc_trieu_vnd"],
    )
    actual = test_frame[TARGET_COLUMN].to_numpy(dtype=float)
    train_groups = set(train_frame["vehicle_group"])
    test_groups = set(test_frame["vehicle_group"])
    # Gom thông tin phân vùng và chỉ số tổng thể trước khi thêm báo cáo phân khúc.
    report = {
        "split": split_name,
        "train_samples": int(len(train_indices)),
        "validation_samples": int(len(validation_indices)),
        "test_samples": int(len(test_indices)),
        "train_year_min": int(train_frame["nam_san_xuat"].min()),
        "train_year_max": int(train_frame["nam_san_xuat"].max()),
        "test_years": sorted(int(year) for year in test_frame["nam_san_xuat"].unique()),
        "unseen_vehicle_groups": int(len(test_groups.difference(train_groups))),
        "overall": calculate_metrics(actual, predicted),
    }
    report.update(
        build_segment_report(train_frame, test_frame, actual, predicted)
    )
    return report


# Đánh giá nhiều chiến lược chia rồi huấn luyện mô hình triển khai trên toàn bộ dữ liệu.
def train():
    dataframe, data_audit = load_and_validate_data()
    print(
        f"Validated {len(dataframe):,} rows; removed "
        f"{data_audit['future_rows_removed']} future rows"
    )

    # Chuẩn bị ba kịch bản kiểm tra ngẫu nhiên, theo thời gian và theo nhóm xe mới.
    split_builders = {
        "random": build_random_split(dataframe),
        "temporal": build_temporal_split(dataframe),
        "unseen_make_model": build_group_split(dataframe),
    }
    evaluations = {}
    # Chạy cùng quy trình đánh giá cho từng kịch bản chia dữ liệu.
    for split_name, split_indices in split_builders.items():
        print(f"Evaluating Extra Trees with {split_name} split...")
        evaluations[split_name] = evaluate_split(
            dataframe,
            split_name,
            split_indices,
        )
        overall = evaluations[split_name]["overall"]
        print(
            f"  MAE={overall['mae']:.2f} million VND, "
            f"MAPE={overall['mape']:.2f}%, R2={overall['r2']}%"
        )

    print("Training deployable Extra Trees model on all valid rows...")
    # Fit lại mô hình dùng khi triển khai bằng toàn bộ bản ghi hợp lệ.
    model = build_model()
    model.fit(dataframe[FEATURE_COLUMNS], dataframe["target_ratio"])
    joblib.dump(model, MODEL_PATH, compress=3)

    primary_evaluation = evaluations["temporal"]["overall"]
    random_indices = split_builders["random"]
    # Dùng đánh giá theo thời gian làm chỉ số chính và lưu toàn bộ báo cáo phụ.
    metrics = {
        "model": "Extra Trees Regressor + TargetEncoder",
        "prediction_target": "gia_ban / gia_goc",
        "evaluation_basis": "temporal",
        "r2": primary_evaluation["r2"],
        "mae": primary_evaluation["mae"],
        "mape": primary_evaluation["mape"],
        "rmse": primary_evaluation["rmse"],
        "n_samples": int(len(dataframe)),
        "n_train": int(len(random_indices[0])),
        "n_validation": int(len(random_indices[1])),
        "n_test": int(len(random_indices[2])),
        "n_estimators": N_ESTIMATORS,
        "min_samples_leaf": MIN_SAMPLES_LEAF,
        "feature_count": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "timeline_steps": 6,
        "data_audit": data_audit,
        "evaluations": evaluations,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, ensure_ascii=False, indent=2)

    print(f"Saved Extra Trees model: {MODEL_PATH}")
    print(f"Saved evaluation report: {METRICS_PATH}")
    return model, metrics


# Chỉ bắt đầu huấn luyện khi tệp được chạy trực tiếp.
if __name__ == "__main__":
    train()
