import csv
import json
import os

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, 'sentiment_dataset.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'sentiment_model.pkl')
METRICS_PATH = os.path.join(BASE_DIR, 'sentiment_metrics.json')


# Đọc tập câu gán nhãn và bỏ các mẫu có nội dung rỗng.
def load_dataset():
    with open(DATASET_PATH, encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    texts = [row['noi_dung'].strip() for row in rows if row['noi_dung'].strip()]
    labels = [row['nhan'].strip() for row in rows if row['noi_dung'].strip()]
    return texts, labels


# Huấn luyện bộ phân loại cảm xúc rồi lưu mô hình cùng chỉ số đánh giá.
def train():
    texts, labels = load_dataset()
    # Chia dữ liệu phân tầng để giữ tỷ lệ nhãn giữa tập huấn luyện và kiểm tra.
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )
    # Kết hợp TF-IDF ký tự với hồi quy logistic trong một pipeline duy nhất.
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=1, sublinear_tf=True)),
        ('classifier', LogisticRegression(C=4, max_iter=1000, random_state=42)),
    ])
    # Đo độ chính xác trên phần dữ liệu giữ lại chưa dùng để huấn luyện.
    pipeline.fit(train_texts, train_labels)
    test_predictions = pipeline.predict(test_texts)
    holdout_accuracy = accuracy_score(test_labels, test_predictions)

    # Huấn luyện lại trên toàn bộ mẫu đã duyệt sau khi đo holdout.
    pipeline.fit(texts, labels)
    joblib.dump(pipeline, MODEL_PATH, compress=3)
    # Ghi lại quy mô dữ liệu, độ chính xác và phạm vi giới hạn của mô hình demo.
    metrics = {
        'model': 'TF-IDF character n-grams + Logistic Regression',
        'samples': len(texts),
        'holdout_samples': len(test_texts),
        'holdout_accuracy': round(float(holdout_accuracy * 100), 2),
        'scope': 'Mô hình demo trên tập câu tiếng Việt nhỏ; không đại diện mọi cách diễn đạt.',
    }
    with open(METRICS_PATH, 'w', encoding='utf-8') as target:
        json.dump(metrics, target, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=True, indent=2))


# Chỉ bắt đầu huấn luyện khi tệp được chạy trực tiếp.
if __name__ == '__main__':
    train()
