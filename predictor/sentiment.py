import json
import os

import joblib


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'sentiment_model.pkl')
METRICS_PATH = os.path.join(BASE_DIR, 'sentiment_metrics.json')

# Nạp mô hình cảm xúc nếu tệp huấn luyện đã tồn tại.
try:
    sentiment_model = joblib.load(MODEL_PATH)
except (FileNotFoundError, OSError, ValueError):
    sentiment_model = None

# Nạp chỉ số đánh giá hoặc dùng thông tin mặc định khi chưa huấn luyện.
try:
    with open(METRICS_PATH, encoding='utf-8') as source:
        SENTIMENT_METRICS = json.load(source)
except (FileNotFoundError, OSError, ValueError):
    SENTIMENT_METRICS = {'model': 'Chưa huấn luyện', 'samples': 0}


# Phân loại nội dung thành tích cực hoặc tiêu cực kèm xác suất tích cực.
def analyze_sentiment(text):
    # Trả về kết quả trung lập an toàn khi mô hình chưa sẵn sàng.
    if sentiment_model is None:
        return 'tich_cuc', 0.5
    probabilities = sentiment_model.predict_proba([text])[0]
    classes = sentiment_model.classes_.tolist()
    positive_probability = float(probabilities[classes.index('tich_cuc')])
    label = 'tich_cuc' if positive_probability >= 0.5 else 'tieu_cuc'
    return label, round(positive_probability, 4)
