from django.conf import settings
from django.db import models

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

    class Meta:
        ordering = ['-thoi_gian']
        verbose_name = 'Lịch sử dự đoán'
        verbose_name_plural = 'Lịch sử dự đoán'

    def __str__(self):
        return f"{self.hang_xe} {self.ten_xe} ({self.nam_san_xuat}) → {self.gia_du_doan:.0f} triệu"

    @property
    def ty_le_khau_hao(self):
        if self.gia_goc > 0:
            return round((self.gia_goc - self.gia_du_doan) / self.gia_goc * 100, 1)
        return 0
