import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def train():
    print("📂 Đang đọc dữ liệu...")
    df = pd.read_csv(os.path.join(BASE_DIR, 'car_price_vietnam.csv'))
    print(f"   → {len(df)} dòng, {len(df.columns)} cột")

    # ── Mã hóa các cột chữ thành số ──────────────────────────────────
    encoders = {}
    cat_cols = ['hang_xe', 'ten_xe', 'nhien_lieu', 'hop_so',
                'tinh_trang', 'xuat_xu', 'mau_xe']

    for col in cat_cols:
        le = LabelEncoder()
        df[col + '_ma'] = le.fit_transform(df[col])
        encoders[col] = le

    # ── Chọn features và target ───────────────────────────────────────
    feature_cols = [
        'hang_xe_ma', 'ten_xe_ma', 'nam_san_xuat', 'km_da_di',
        'nhien_lieu_ma', 'hop_so_ma', 'tinh_trang_ma',
        'so_chu_so_huu', 'xuat_xu_ma', 'mau_xe_ma', 'gia_goc_trieu_vnd'
    ]
    X = df[feature_cols]
    y = df['gia_ban_trieu_vnd']

    # ── Chia tập train / test ─────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"   → Train: {len(X_train)} mẫu | Test: {len(X_test)} mẫu")

    # ── Train model ───────────────────────────────────────────────────
    print("\n🤖 Đang train model Random Forest...")
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # ── Đánh giá model ────────────────────────────────────────────────
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)
    print(f"\n📊 Kết quả đánh giá:")
    print(f"   MAE (sai số trung bình): {mae:.1f} triệu VNĐ")
    print(f"   R² Score (độ chính xác): {r2:.4f} ({r2*100:.1f}%)")

    # ── Lưu model và encoders ─────────────────────────────────────────
    model_path    = os.path.join(BASE_DIR, 'car_model.pkl')
    encoders_path = os.path.join(BASE_DIR, 'encoders.pkl')
    joblib.dump(model,    model_path)
    joblib.dump(encoders, encoders_path)
    print(f"\n✅ Đã lưu model   → {model_path}")
    print(f"✅ Đã lưu encoders → {encoders_path}")
    return model, encoders

if __name__ == '__main__':
    train()
