"""
Tạo dataset 5000 mẫu xe ô tô cũ thị trường Việt Nam
"""
import pandas as pd
import numpy as np
import os

# Cố định hạt giống để mỗi lần sinh dữ liệu cho kết quả có thể tái lập.
np.random.seed(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Khai báo danh mục dòng xe và giá gốc tham chiếu theo từng hãng.
HANG_XE_DATA = {
    "Toyota":        {"models": ["Camry","Corolla","Vios","Fortuner","Innova","Yaris","Rush","Hilux"],
                      "gia_goc": [900,550,450,1050,750,450,650,750]},
    "Honda":         {"models": ["City","Civic","CR-V","HR-V","Accord","Jazz","BR-V"],
                      "gia_goc": [500,700,900,650,1200,450,550]},
    "Hyundai":       {"models": ["Accent","Elantra","Tucson","Santa Fe","i10","Creta","Kona","Grand i10"],
                      "gia_goc": [400,550,750,1050,350,550,600,320]},
    "Kia":           {"models": ["Morning","Soluto","Cerato","Seltos","Sportage","Carnival","K3"],
                      "gia_goc": [350,400,550,650,800,1100,520]},
    "Mazda":         {"models": ["Mazda2","Mazda3","Mazda6","CX-5","CX-8","CX-3","BT-50"],
                      "gia_goc": [500,650,850,850,1100,550,650]},
    "Ford":          {"models": ["EcoSport","Escape","Explorer","Ranger","Everest","Transit","Focus"],
                      "gia_goc": [500,700,1600,650,1100,800,550]},
    "Mitsubishi":    {"models": ["Xpander","Outlander","Pajero Sport","Attrage","Eclipse Cross","Triton"],
                      "gia_goc": [600,850,1000,375,750,600]},
    "VinFast":       {"models": ["Fadil","Lux A2.0","Lux SA2.0","VF5","VF6","VF7","VF8"],
                      "gia_goc": [299,900,1100,458,675,850,1056]},
    "Mercedes-Benz": {"models": ["C200","C300","E200","E300","GLC 200","GLC 300","A200"],
                      "gia_goc": [1500,1900,2100,2500,1900,2200,1400]},
    "BMW":           {"models": ["320i","330i","520i","530i","X3","X5","118i"],
                      "gia_goc": [1800,2100,2300,2700,2150,3200,1400]},
}

NHIEN_LIEU = ["Xăng", "Dầu", "Điện", "Hybrid"]
HOP_SO = ["Tự động", "Số sàn", "CVT"]
TINH_TRANG = ["Như mới", "Rất tốt", "Tốt", "Khá tốt", "Cần sửa chữa"]
XUAT_XU = ["Nhập khẩu", "Lắp ráp trong nước"]
MAU_XE = ["Trắng","Đen","Bạc","Xám","Đỏ","Xanh","Nâu","Vàng","Cam","Xanh lá"]

# Khởi tạo danh sách chứa năm nghìn mẫu xe tổng hợp.
records = []
n = 5000

# Sinh ngẫu nhiên hãng, dòng xe và các thuộc tính theo phân phối định trước.
for _ in range(n):
    hang = np.random.choice(list(HANG_XE_DATA.keys()),
                             p=[0.18,0.15,0.12,0.10,0.10,0.08,0.07,0.08,0.06,0.06])
    idx_m = np.random.randint(0, len(HANG_XE_DATA[hang]["models"]))
    ten_xe = HANG_XE_DATA[hang]["models"][idx_m]
    gia_goc = HANG_XE_DATA[hang]["gia_goc"][idx_m]

    # Tính tuổi xe từ năm sản xuất được chọn ngẫu nhiên.
    nam = np.random.randint(2010, 2025)
    tuoi_xe = 2024 - nam

    # Sinh số kilomet theo phân phối log-normal và giới hạn ngoại lệ.
    km = int(np.random.lognormal(np.log(60000 + tuoi_xe * 12000), 0.4))
    km = min(max(km, 5000), 350000)

    # Chọn thông số sử dụng theo tỷ lệ gần với dữ liệu xe phổ biến.
    nhien_lieu = np.random.choice(NHIEN_LIEU, p=[0.65,0.22,0.05,0.08])
    hop_so_val = np.random.choice(HOP_SO, p=[0.65,0.20,0.15])
    tinh_trang = np.random.choice(TINH_TRANG, p=[0.08,0.22,0.35,0.25,0.10])
    so_chu = np.random.choice([1,2,3,4], p=[0.45,0.30,0.15,0.10])
    xuat_xu = np.random.choice(XUAT_XU, p=[0.35,0.65])
    mau_xe = np.random.choice(MAU_XE, p=[0.25,0.20,0.18,0.12,0.07,0.06,0.04,0.03,0.03,0.02])

    # Khởi tạo hệ số còn lại của giá xe trước khi áp dụng khấu hao.
    depreciation = 1.0
    # Giảm giá theo từng giai đoạn tuổi xe với một mức sàn.
    if tuoi_xe <= 1: depreciation *= 0.85
    elif tuoi_xe <= 3: depreciation *= max(0.65, 0.85 - tuoi_xe * 0.04)
    elif tuoi_xe <= 7: depreciation *= max(0.45, 0.65 - (tuoi_xe-3) * 0.04)
    else: depreciation *= max(0.25, 0.45 - (tuoi_xe-7) * 0.02)

    # Giảm thêm giá trị theo tổng quãng đường đã sử dụng.
    depreciation *= max(0.5, 1 - km / 500000)

    # Điều chỉnh hệ số theo chất lượng hiện tại của xe.
    tinh_trang_mult = {"Như mới":1.05,"Rất tốt":1.0,"Tốt":0.93,"Khá tốt":0.85,"Cần sửa chữa":0.72}
    depreciation *= tinh_trang_mult[tinh_trang]

    # Giảm giá theo số lần xe đã đổi chủ.
    depreciation *= max(0.75, 1 - (so_chu - 1) * 0.05)

    # Cộng hệ số giữ giá cho xe điện và xe hybrid.
    if nhien_lieu == "Điện": depreciation *= 1.05
    elif nhien_lieu == "Hybrid": depreciation *= 1.03

    # Thêm dao động thị trường và chặn giá bán thấp hơn mười lăm phần trăm giá gốc.
    gia_ban = round(gia_goc * depreciation * np.random.uniform(0.92, 1.08), 2)
    gia_ban = max(gia_ban, gia_goc * 0.15)

    # Ghi mẫu đã sinh theo đúng cấu trúc dữ liệu huấn luyện.
    records.append({
        "hang_xe": hang, "ten_xe": ten_xe,
        "nam_san_xuat": nam, "km_da_di": km,
        "nhien_lieu": nhien_lieu, "hop_so": hop_so_val,
        "tinh_trang": tinh_trang, "so_chu_so_huu": so_chu,
        "xuat_xu": xuat_xu, "mau_xe": mau_xe,
        "gia_goc_trieu_vnd": gia_goc,
        "gia_ban_trieu_vnd": gia_ban,
        "nguon_gia": "gia_uoc_luong",
    })

# Chuyển danh sách mẫu thành bảng và xuất tệp CSV mã hóa UTF-8.
df = pd.DataFrame(records)
out = os.path.join(BASE_DIR, "car_price_vietnam.csv")
df.to_csv(out, index=False, encoding="utf-8-sig")
print(f"✅ Đã tạo {len(df)} mẫu → {out}")
print(df.head(3))
