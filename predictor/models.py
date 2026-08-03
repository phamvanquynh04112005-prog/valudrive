from django.conf import settings
from django.db import models

# Lưu đầu vào, kết quả và thông tin truy vết của mỗi lần dự đoán giá.
class LichSuDuDoan(models.Model):
    user           = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True, related_name='lich_su_du_doan')
    hang_xe        = models.CharField(max_length=50, verbose_name="Hãng xe")
    ten_xe         = models.CharField(max_length=50, verbose_name="Dòng xe")
    nam_san_xuat   = models.IntegerField(verbose_name="Năm SX")
    km_da_di       = models.IntegerField(verbose_name="Km đã đi")
    nhien_lieu     = models.CharField(max_length=20, verbose_name="Nhiên liệu")
    hop_so         = models.CharField(max_length=20, verbose_name="Hộp số")
    tinh_trang     = models.CharField(max_length=30, verbose_name="Tình trạng")
    so_chu_so_huu  = models.IntegerField(verbose_name="Số chủ sở hữu")
    xuat_xu        = models.CharField(max_length=30, verbose_name="Xuất xứ")
    mau_xe         = models.CharField(max_length=20, verbose_name="Màu xe")
    gia_goc        = models.FloatField(verbose_name="Giá gốc (triệu)")
    gia_du_doan    = models.FloatField(verbose_name="Giá dự đoán (triệu)")
    do_tin_cay     = models.FloatField(default=0, verbose_name="Độ tin cậy (%)")
    thoi_gian      = models.DateTimeField(auto_now_add=True, verbose_name="Thời gian")
    ip_address     = models.GenericIPAddressField(null=True, blank=True)

    # Sắp xếp lịch sử mới nhất trước và đặt tên hiển thị trong trang quản trị.
    class Meta:
        ordering = ['-thoi_gian']
        verbose_name = 'Lịch sử dự đoán'
        verbose_name_plural = 'Lịch sử dự đoán'

    # Trả về mô tả ngắn gồm xe, năm sản xuất và giá dự đoán.
    def __str__(self):
        return f"{self.hang_xe} {self.ten_xe} ({self.nam_san_xuat}) → {self.gia_du_doan:.0f} triệu"

    # Tính tỷ lệ khấu hao so với giá gốc và tránh phép chia cho không.
    @property
    def ty_le_khau_hao(self):
        if self.gia_goc > 0:
            return round((self.gia_goc - self.gia_du_doan) / self.gia_goc * 100, 1)
        return 0


# Lưu thông tin xe do người dùng đăng bán cùng mức giá AI gợi ý.
class TinDangXe(models.Model):
    TRANG_THAI = [
        ('dang_ban', 'Đang bán'),
        ('da_ban', 'Đã bán'),
        ('tam_an', 'Tạm ẩn'),
    ]

    nguoi_ban = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name='tin_dang_xe')
    tieu_de = models.CharField(max_length=140)
    hang_xe = models.CharField(max_length=50)
    ten_xe = models.CharField(max_length=80)
    nam_san_xuat = models.PositiveIntegerField()
    km_da_di = models.PositiveIntegerField()
    nhien_lieu = models.CharField(max_length=20)
    hop_so = models.CharField(max_length=20)
    tinh_trang = models.CharField(max_length=30)
    so_chu_so_huu = models.PositiveSmallIntegerField(default=1)
    xuat_xu = models.CharField(max_length=30)
    mau_xe = models.CharField(max_length=20)
    gia_rao = models.FloatField(help_text='Đơn vị: triệu VNĐ')
    gia_ai_goi_y = models.FloatField(help_text='Đơn vị: triệu VNĐ')
    do_tin_cay_ai = models.FloatField(default=0)
    khu_vuc = models.CharField(max_length=100)
    so_dien_thoai = models.CharField(max_length=20)
    mo_ta = models.TextField(blank=True)
    hinh_anh = models.ImageField(upload_to='tin_dang/%Y/%m/', blank=True)
    trang_thai = models.CharField(max_length=20, choices=TRANG_THAI, default='dang_ban')
    thoi_gian_tao = models.DateTimeField(auto_now_add=True)
    thoi_gian_cap_nhat = models.DateTimeField(auto_now=True)

    # Sắp xếp lịch sử mới nhất trước và đặt tên hiển thị trong trang quản trị.
    # Sắp xếp tin mới trước và tạo chỉ mục phục vụ truy vấn marketplace.
    # Sắp xếp lịch sử mới nhất trước và đặt tên hiển thị trong trang quản trị.
    class Meta:
        ordering = ['-thoi_gian_tao']
        verbose_name = 'Tin đăng xe'
        verbose_name_plural = 'Tin đăng xe'
        indexes = [models.Index(fields=['hang_xe', 'ten_xe', 'trang_thai'])]

    # Trả về mô tả ngắn gồm xe, năm sản xuất và giá dự đoán.
    # Trả về nhãn ngắn gồm xe và giá rao của tin đăng.
    # Trả về mô tả ngắn gồm xe, năm sản xuất và giá dự đoán.
    def __str__(self):
        return f'{self.hang_xe} {self.ten_xe} - {self.gia_rao:.0f} triệu'

    # Tính chênh lệch tuyệt đối giữa giá rao và giá AI gợi ý.
    @property
    def chenh_lech_ai(self):
        return round(self.gia_rao - self.gia_ai_goi_y, 1)


# Lưu đánh giá sao, nội dung và kết quả phân tích cảm xúc của người dùng.
class DanhGiaXe(models.Model):
    CAM_XUC = [('tich_cuc', 'Tích cực'), ('tieu_cuc', 'Tiêu cực')]

    nguoi_dung = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name='danh_gia_xe')
    tin_dang = models.ForeignKey(TinDangXe, on_delete=models.CASCADE, related_name='danh_gia')
    hang_xe = models.CharField(max_length=50)
    ten_xe = models.CharField(max_length=80)
    so_sao = models.PositiveSmallIntegerField()
    noi_dung = models.TextField(max_length=1000)
    cam_xuc = models.CharField(max_length=20, choices=CAM_XUC)
    diem_cam_xuc = models.FloatField(default=0.5)
    thoi_gian = models.DateTimeField(auto_now_add=True)

    # Ràng buộc mỗi người chỉ đánh giá một tin và số sao nằm từ một đến năm.
    class Meta:
        ordering = ['-thoi_gian']
        constraints = [
            models.UniqueConstraint(fields=['nguoi_dung', 'tin_dang'], name='unique_user_listing_review'),
            models.CheckConstraint(condition=models.Q(so_sao__gte=1, so_sao__lte=5), name='review_rating_between_1_and_5'),
        ]
        verbose_name = 'Đánh giá xe'
        verbose_name_plural = 'Đánh giá xe'

    # Trả về nhãn xe kèm số sao của đánh giá.
    def __str__(self):
        return f'{self.hang_xe} {self.ten_xe} - {self.so_sao}/5'


# Lưu ảnh chụp giá xe từ các nguồn công khai để đối chiếu thị trường.
class GiaThiTruong(models.Model):
    NGUON = [('chotot', 'Chợ Tốt'), ('bonbanh', 'Bonbanh'), ('khac', 'Nguồn khác')]

    nguon = models.CharField(max_length=20, choices=NGUON)
    ma_nguon = models.CharField(max_length=120)
    url_nguon = models.URLField(max_length=500)
    hang_xe = models.CharField(max_length=50)
    ten_xe = models.CharField(max_length=80)
    nam_san_xuat = models.PositiveIntegerField(null=True, blank=True)
    gia_trieu = models.FloatField()
    tieu_de = models.CharField(max_length=250, blank=True)
    thoi_gian_dang = models.DateTimeField(null=True, blank=True)
    thoi_gian_thu_thap = models.DateTimeField(auto_now=True)
    dang_hoat_dong = models.BooleanField(default=True)

    # Chống trùng tin theo nguồn và tối ưu truy vấn giá đang hoạt động.
    class Meta:
        ordering = ['-thoi_gian_thu_thap']
        constraints = [
            models.UniqueConstraint(fields=['nguon', 'ma_nguon'], name='unique_market_source_listing'),
        ]
        indexes = [models.Index(fields=['hang_xe', 'ten_xe', 'dang_hoat_dong'])]
        verbose_name = 'Giá thị trường'
        verbose_name_plural = 'Giá thị trường'

    # Trả về nguồn thu thập cùng hãng và dòng xe.
    def __str__(self):
        return f'{self.get_nguon_display()}: {self.hang_xe} {self.ten_xe}'
