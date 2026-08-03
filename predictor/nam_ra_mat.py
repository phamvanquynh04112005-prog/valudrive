"""
Bảng năm ra mắt (thế hệ đang lưu hành / năm xuất hiện tại thị trường Việt Nam)
cho từng dòng xe — dùng làm năm bắt đầu hợp lệ trong selectbox "Năm sản xuất".

Năm kết thúc luôn lấy là NAM_HIEN_TAI (đặt trong views.py).
"""

# Ánh xạ từng hãng và dòng xe đến năm bắt đầu xuất hiện trên thị trường.
NAM_RA_MAT = {
    "Toyota": {
        "Camry":   2010,
        "Corolla": 2010,
        "Vios":    2010,
        "Fortuner":2010,
        "Innova":  2010,
        "Yaris":   2011,
        "Rush":    2018,
        "Hilux":   2010,
    },
    "Honda": {
        "City":   2010,
        "Civic":  2010,
        "CR-V":   2010,
        "HR-V":   2010,
        "Accord": 2010,
        "Jazz":   2010,
        "BR-V":   2010,
    },
    "Hyundai": {
        "Accent":    2010,
        "Elantra":   2010,
        "Tucson":    2010,
        "Santa Fe":  2010,
        "i10":       2010,
        "Creta":     2010,
        "Kona":      2010,
        "Grand i10": 2010,
    },
    "Kia": {
        "Morning":  2010,
        "Soluto":   2010,
        "Cerato":   2010,
        "Seltos":   2010,
        "Sportage": 2010,
        "Carnival": 2010,
        "K3":       2010,
    },
    "Mazda": {
        "Mazda2": 2010,
        "Mazda3": 2010,
        "Mazda6": 2010,
        "CX-5":   2010,
        "CX-8":   2017,
        "CX-3":   2010,
        "BT-50":  2010,
    },
    "Ford": {
        "EcoSport": 2010,
        "Escape":   2010,
        "Explorer": 2010,
        "Ranger":   2010,
        "Everest":  2010,
        "Transit":  2010,
        "Focus":    2010,
    },
    "Mitsubishi": {
        "Xpander":       2018,
        "Outlander":     2010,
        "Pajero Sport":  2010,
        "Attrage":       2010,
        "Eclipse Cross": 2010,
        "Triton":        2010,
    },
    "VinFast": {
        "Fadil":     2019,
        "Lux A2.0":  2019,
        "Lux SA2.0": 2019,
        "VF5":       2022,
        "VF6":       2023,
        "VF7":       2023,
        "VF8":       2022,
    },
    "Mercedes-Benz": {
        "C200":    2010,
        "C300":    2010,
        "E200":    2010,
        "E300":    2010,
        "GLC 200": 2016,
        "GLC 300": 2016,
        "A200":    2010,
    },
    "BMW": {
        "320i": 2010,
        "330i": 2010,
        "520i": 2010,
        "530i": 2010,
        "X3":   2011,
        "X5":   2010,
        "118i": 2010,
    },
}


# Tạo danh sách năm sản xuất hợp lệ theo thứ tự từ mới đến cũ.
def get_nam_options(hang_xe, ten_xe, nam_hien_tai=2025):
    """Trả về list năm hợp lệ [nam_hien_tai, ..., nam_bat_dau] (mới -> cũ)."""
    nam_bat_dau = NAM_RA_MAT.get(hang_xe, {}).get(ten_xe, 2010)
    nam_bat_dau = max(nam_bat_dau, 1990)
    # Thu hẹp năm bắt đầu nếu dữ liệu ra mắt nằm sau năm tham chiếu.
    if nam_bat_dau > nam_hien_tai:
        nam_bat_dau = nam_hien_tai
    return list(range(nam_hien_tai, nam_bat_dau - 1, -1))
