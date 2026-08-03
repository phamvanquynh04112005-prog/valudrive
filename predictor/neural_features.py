import numpy as np


TIMELINE_STEPS = 6
BASE_FEATURE_COUNT = 13
SEQUENCE_FEATURE_COUNT = 14

# Các vị trí đặc trưng gốc được dùng thống nhất giữa lúc huấn luyện và dự đoán.
YEAR_INDEX = 2
MILEAGE_INDEX = 3
OWNER_INDEX = 7
AGE_INDEX = 11
KM_PER_YEAR_INDEX = 12


# Chuyển mỗi ảnh chụp xe thành chuỗi sáu trạng thái theo vòng đời sử dụng.
def build_lifecycle_sequences(features):
    """Convert car snapshots into six ordered states over each car's lifetime."""
    features = np.asarray(features, dtype=np.float32)
    # Bổ sung chiều batch khi hàm nhận đúng một xe.
    if features.ndim == 1:
        features = features.reshape(1, -1)
    # Dừng sớm nếu cấu trúc đặc trưng không khớp định nghĩa của mô hình.
    if features.shape[1] != BASE_FEATURE_COUNT:
        raise ValueError(
            f"Expected {BASE_FEATURE_COUNT} base features, got {features.shape[1]}"
        )

    # Sao chép đặc trưng gốc cho các mốc tiến trình từ lúc mới đến hiện tại.
    progress = np.linspace(0.0, 1.0, TIMELINE_STEPS, dtype=np.float32)
    sequences = np.repeat(features[:, None, :], TIMELINE_STEPS, axis=1)

    current_mileage = features[:, MILEAGE_INDEX][:, None]
    current_age = features[:, AGE_INDEX][:, None]
    current_owners = features[:, OWNER_INDEX][:, None]

    # Nội suy quãng đường, tuổi xe và số chủ theo tiến trình sử dụng.
    sequences[:, :, MILEAGE_INDEX] = current_mileage * progress
    sequences[:, :, AGE_INDEX] = current_age * progress
    sequences[:, :, OWNER_INDEX] = 1.0 + np.maximum(
        current_owners - 1.0, 0.0
    ) * progress
    # Tính lại cường độ sử dụng trung bình tại từng trạng thái vòng đời.
    sequences[:, :, KM_PER_YEAR_INDEX] = (
        sequences[:, :, MILEAGE_INDEX] / (sequences[:, :, AGE_INDEX] + 1.0)
    )

    # Ghép tỷ lệ tiến trình thành đặc trưng thứ mười bốn của mỗi bước thời gian.
    progress_feature = np.broadcast_to(
        progress[None, :, None], (len(features), TIMELINE_STEPS, 1)
    )
    return np.concatenate([sequences, progress_feature], axis=2)


# Chuẩn hóa toàn bộ bước thời gian rồi khôi phục lại hình dạng chuỗi ban đầu.
def scale_lifecycle_sequences(sequences, scaler):
    sequences = np.asarray(sequences, dtype=np.float32)
    original_shape = sequences.shape
    scaled = scaler.transform(sequences.reshape(-1, original_shape[-1]))
    return scaled.reshape(original_shape).astype(np.float32)
