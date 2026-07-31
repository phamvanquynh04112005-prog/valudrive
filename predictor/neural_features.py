import numpy as np


TIMELINE_STEPS = 6
BASE_FEATURE_COUNT = 13
SEQUENCE_FEATURE_COUNT = 14

# Base feature positions shared by train_model.py and views.py.
YEAR_INDEX = 2
MILEAGE_INDEX = 3
OWNER_INDEX = 7
AGE_INDEX = 11
KM_PER_YEAR_INDEX = 12


def build_lifecycle_sequences(features):
    """Convert car snapshots into six ordered states over each car's lifetime."""
    features = np.asarray(features, dtype=np.float32)
    if features.ndim == 1:
        features = features.reshape(1, -1)
    if features.shape[1] != BASE_FEATURE_COUNT:
        raise ValueError(
            f"Expected {BASE_FEATURE_COUNT} base features, got {features.shape[1]}"
        )

    progress = np.linspace(0.0, 1.0, TIMELINE_STEPS, dtype=np.float32)
    sequences = np.repeat(features[:, None, :], TIMELINE_STEPS, axis=1)

    current_mileage = features[:, MILEAGE_INDEX][:, None]
    current_age = features[:, AGE_INDEX][:, None]
    current_owners = features[:, OWNER_INDEX][:, None]

    sequences[:, :, MILEAGE_INDEX] = current_mileage * progress
    sequences[:, :, AGE_INDEX] = current_age * progress
    sequences[:, :, OWNER_INDEX] = 1.0 + np.maximum(
        current_owners - 1.0, 0.0
    ) * progress
    sequences[:, :, KM_PER_YEAR_INDEX] = (
        sequences[:, :, MILEAGE_INDEX] / (sequences[:, :, AGE_INDEX] + 1.0)
    )

    progress_feature = np.broadcast_to(
        progress[None, :, None], (len(features), TIMELINE_STEPS, 1)
    )
    return np.concatenate([sequences, progress_feature], axis=2)


def scale_lifecycle_sequences(sequences, scaler):
    sequences = np.asarray(sequences, dtype=np.float32)
    original_shape = sequences.shape
    scaled = scaler.transform(sequences.reshape(-1, original_shape[-1]))
    return scaled.reshape(original_shape).astype(np.float32)
