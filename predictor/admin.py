from django.contrib import admin
from django.utils.html import format_html
from .models import DanhGiaXe, GiaThiTruong, LichSuDuDoan, TinDangXe

@admin.register(LichSuDuDoan)
class LichSuDuDoanAdmin(admin.ModelAdmin):
    list_display = ['user', 'hang_xe', 'ten_xe', 'nam_san_xuat', 'km_hien_thi',
                    'tinh_trang', 'gia_goc_hien_thi', 'gia_du_doan_hien_thi',
                    'do_tin_cay_hien_thi', 'thoi_gian']
    list_filter  = ['user', 'hang_xe', 'nhien_lieu', 'hop_so', 'tinh_trang', 'xuat_xu']
    search_fields = ['user__username', 'hang_xe', 'ten_xe']
    readonly_fields = ['thoi_gian', 'ip_address']
    ordering = ['-thoi_gian']
    list_per_page = 25
    date_hierarchy = 'thoi_gian'

    def km_hien_thi(self, obj):
        return f"{obj.km_da_di:,} km"
    km_hien_thi.short_description = "Km đã đi"

    def gia_goc_hien_thi(self, obj):
        return format_html('<span style="color:#6b7280">{:.0f} tr</span>', obj.gia_goc)
    gia_goc_hien_thi.short_description = "Giá gốc"

    def gia_du_doan_hien_thi(self, obj):
        return format_html('<strong style="color:#2563eb">{:.0f} triệu</strong>', obj.gia_du_doan)
    gia_du_doan_hien_thi.short_description = "Giá dự đoán"

    def do_tin_cay_hien_thi(self, obj):
        c = obj.do_tin_cay
        color = '#16a34a' if c >= 80 else '#d97706' if c >= 60 else '#dc2626'
        return format_html('<span style="color:{};font-weight:600">{:.0f}%</span>', color, c)
    do_tin_cay_hien_thi.short_description = "Độ tin cậy"


@admin.register(TinDangXe)
class TinDangXeAdmin(admin.ModelAdmin):
    list_display = ['tieu_de', 'nguoi_ban', 'hang_xe', 'ten_xe', 'nam_san_xuat', 'gia_rao', 'gia_ai_goi_y', 'trang_thai', 'thoi_gian_tao']
    list_filter = ['trang_thai', 'hang_xe', 'nhien_lieu', 'hop_so']
    search_fields = ['tieu_de', 'nguoi_ban__username', 'hang_xe', 'ten_xe', 'khu_vuc']
    readonly_fields = ['gia_ai_goi_y', 'do_tin_cay_ai', 'thoi_gian_tao', 'thoi_gian_cap_nhat']


@admin.register(DanhGiaXe)
class DanhGiaXeAdmin(admin.ModelAdmin):
    list_display = ['nguoi_dung', 'hang_xe', 'ten_xe', 'so_sao', 'cam_xuc', 'diem_cam_xuc', 'thoi_gian']
    list_filter = ['cam_xuc', 'so_sao', 'hang_xe']
    search_fields = ['nguoi_dung__username', 'noi_dung', 'hang_xe', 'ten_xe']
    readonly_fields = ['cam_xuc', 'diem_cam_xuc', 'thoi_gian']


@admin.register(GiaThiTruong)
class GiaThiTruongAdmin(admin.ModelAdmin):
    list_display = ['nguon', 'hang_xe', 'ten_xe', 'nam_san_xuat', 'gia_trieu', 'dang_hoat_dong', 'thoi_gian_thu_thap']
    list_filter = ['nguon', 'dang_hoat_dong', 'hang_xe']
    search_fields = ['ma_nguon', 'tieu_de', 'hang_xe', 'ten_xe', 'url_nguon']
    readonly_fields = ['thoi_gian_thu_thap']
