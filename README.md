# ValuDrive AI – Dự đoán giá xe ô tô cũ Việt Nam

## Cài đặt và chạy

```bash
# 1. Cài thư viện
pip install -r requirements.txt

# 2. Migrate database
python manage.py migrate

# 3. (Tuỳ chọn) Train lại model với dataset 5000 mẫu
cd predictor
python generate_dataset.py    # tạo dataset mới
python train_model.py          # train lại model

# 4. Tạo tài khoản admin
python manage.py createsuperuser

# 5. Chạy server
python manage.py runserver
```

Truy cập: http://127.0.0.1:8000

## Trang chính
- `/`            → Trang dự đoán giá
- `/compare/`    → So sánh 2 xe
- `/statistics/` → Thống kê
- `/history/`    → Lịch sử dự đoán
- `/about/`      → Giới thiệu
- `/admin/`      → Admin panel

## Tính năng
- Dự đoán giá xe với độ tin cậy rõ ràng
- So sánh 2 xe cùng lúc
- Thống kê hãng xe tra nhiều nhất
- Form validation đầy đủ
- Loading animation đẹp
- Dataset 5,000 mẫu, R² = 97%
- Admin panel tuỳ chỉnh
