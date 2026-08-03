from django.db import migrations


LISTING_LOOKUP = {
    'tieu_de': 'VF5 Cần Chuyển Nhượng',
    'hang_xe': 'VinFast',
    'ten_xe': 'VF5',
    'nam_san_xuat': 2024,
    'so_dien_thoai': '0853158494',
}


def seed_demo_listing(apps, schema_editor):
    user_model = apps.get_model('auth', 'User')
    listing_model = apps.get_model('predictor', 'TinDangXe')
    admin_user = user_model.objects.get(username='admin')

    listing = listing_model.objects.filter(**LISTING_LOOKUP).first()
    if listing is None:
        listing = listing_model(nguoi_ban=admin_user, **LISTING_LOOKUP)

    listing.km_da_di = 10_000
    listing.nhien_lieu = 'Điện'
    listing.hop_so = 'Tự động'
    listing.tinh_trang = 'Như mới'
    listing.so_chu_so_huu = 1
    listing.xuat_xu = 'Lắp ráp trong nước'
    listing.mau_xe = 'Trắng'
    listing.gia_rao = 315.0
    listing.gia_ai_goi_y = 331.07
    listing.do_tin_cay_ai = 79.5
    listing.khu_vuc = 'Bình Thuận'
    listing.mo_ta = ''
    listing.hinh_anh = 'demo/vf5-marketplace.jpg'
    listing.trang_thai = 'dang_ban'
    listing.save()


def keep_demo_listing(apps, schema_editor):
    # Reversing must not delete a listing that may have been edited by a user.
    pass


class Migration(migrations.Migration):
    dependencies = [
        ('predictor', '0005_create_demo_admin'),
    ]

    operations = [
        migrations.RunPython(seed_demo_listing, keep_demo_listing),
    ]
