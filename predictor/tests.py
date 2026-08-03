import numpy as np
import pandas as pd
from django.contrib.auth.models import User
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from .neural_features import build_lifecycle_sequences


class DemoAdminMigrationTests(TestCase):
    def test_demo_admin_is_created_by_migration(self):
        admin_user = User.objects.get(username='admin')

        self.assertTrue(admin_user.check_password('admin'))
        self.assertTrue(admin_user.is_active)
        self.assertTrue(admin_user.is_staff)
        self.assertTrue(admin_user.is_superuser)

    def test_demo_marketplace_listing_is_created_by_migration(self):
        from .models import TinDangXe

        listing = TinDangXe.objects.get(
            tieu_de='VF5 Cần Chuyển Nhượng',
            hang_xe='VinFast',
            ten_xe='VF5',
            nam_san_xuat=2024,
        )

        self.assertEqual(listing.nguoi_ban.username, 'admin')
        self.assertEqual(listing.hinh_anh.name, 'demo/vf5-marketplace.jpg')
        self.assertEqual(listing.gia_rao, 315.0)
        self.assertEqual(listing.trang_thai, 'dang_ban')
from .prepare_cars_dataset import (
    PRICE_SOURCE_COLUMN,
    PRICE_SOURCE_ESTIMATED,
    mark_price_source,
    remove_future_vehicles,
)
from .train_extra_trees import build_group_split, build_temporal_split


# Kiểm tra quy tắc kiểm toán nguồn giá và cách chia dữ liệu không rò rỉ.
class PriceDataAuditTests(SimpleTestCase):
    # Xác nhận dữ liệu cũ được gắn nguồn ước lượng và xe tương lai bị loại.
    def test_marks_legacy_estimated_prices_and_removes_future_years(self):
        dataframe = pd.DataFrame(
            {
                'nam_san_xuat': [2025, 2026, 2027],
                'gia_ban_trieu_vnd': [300, 400, 500],
            }
        )

        marked = mark_price_source(dataframe)
        filtered = remove_future_vehicles(marked, current_year=2026)

        self.assertEqual(
            set(filtered[PRICE_SOURCE_COLUMN]),
            {PRICE_SOURCE_ESTIMATED},
        )
        self.assertEqual(filtered['nam_san_xuat'].tolist(), [2025, 2026])

    # Xác nhận tập thời gian và tập nhóm xe không dùng chung phạm vi kiểm thử.
    def test_temporal_and_make_model_splits_do_not_leak(self):
        # Tạo dữ liệu giả gồm ba năm và mười nhóm dòng xe khác nhau.
        rows = []
        for year in (2024, 2025, 2026):
            for model_index in range(10):
                rows.append(
                    {
                        'nam_san_xuat': year,
                        'hang_xe': f'Hang {model_index % 3}',
                        'ten_xe': f'Dong {model_index}',
                        'vehicle_group': f'Hang {model_index % 3}|Dong {model_index}',
                        'target_ratio': 0.5,
                    }
                )
        dataframe = pd.DataFrame(rows)
        # Bổ sung các cột phân loại bắt buộc cho hàm chia nhóm.
        for column in (
            'nhien_lieu', 'hop_so', 'tinh_trang', 'xuat_xu', 'mau_xe'
        ):
            dataframe[column] = 'mau'
        # Bổ sung các cột số bắt buộc bằng giá trị hợp lệ cố định.
        for column in (
            'km_da_di', 'so_chu_so_huu', 'gia_goc_trieu_vnd',
            'tuoi_xe', 'km_per_year'
        ):
            dataframe[column] = 1

        train_index, validation_index, test_index = build_temporal_split(
            dataframe,
            current_year=2026,
        )
        self.assertLess(
            dataframe.iloc[train_index]['nam_san_xuat'].max(),
            dataframe.iloc[validation_index]['nam_san_xuat'].min(),
        )
        self.assertLess(
            dataframe.iloc[validation_index]['nam_san_xuat'].max(),
            dataframe.iloc[test_index]['nam_san_xuat'].min(),
        )

        train_index, _, test_index = build_group_split(dataframe)
        train_groups = set(dataframe.iloc[train_index]['vehicle_group'])
        test_groups = set(dataframe.iloc[test_index]['vehicle_group'])
        self.assertTrue(train_groups.isdisjoint(test_groups))


# Kiểm tra cấu trúc và giá trị biên của chuỗi vòng đời mạng nơ-ron.
class LifecycleSequenceTests(SimpleTestCase):
    # Chuẩn bị một vector xe mười ba đặc trưng dùng chung cho các ca kiểm thử.
    def setUp(self):
        self.features = np.array(
            [
                1,
                2,
                2020,
                60_000,
                0,
                1,
                2,
                3,
                0,
                4,
                700,
                6,
                60_000 / 7,
            ],
            dtype=np.float32,
        )

    # Xác nhận chuỗi có sáu bước và đi từ trạng thái mới đến trạng thái hiện tại.
    def test_builds_six_ordered_lifecycle_states(self):
        sequence = build_lifecycle_sequences(self.features)

        self.assertEqual(sequence.shape, (1, 6, 14))
        self.assertEqual(sequence[0, 0, 3], 0)
        self.assertEqual(sequence[0, 0, 7], 1)
        self.assertEqual(sequence[0, 0, 11], 0)
        self.assertEqual(sequence[0, 0, 13], 0)

        self.assertEqual(sequence[0, -1, 3], 60_000)
        self.assertEqual(sequence[0, -1, 7], 3)
        self.assertEqual(sequence[0, -1, 11], 6)
        self.assertEqual(sequence[0, -1, 13], 1)

    # Xác nhận hàm từ chối vector có sai số lượng đặc trưng gốc.
    def test_rejects_incorrect_base_feature_count(self):
        with self.assertRaises(ValueError):
            build_lifecycle_sequences(np.zeros(12, dtype=np.float32))


# Kiểm tra endpoint dự đoán tích hợp đúng mô hình Extra Trees.
class ExtraTreesPredictionIntegrationTests(TestCase):
    # Xác nhận API vẫn trả schema cũ và các giá trị hợp lệ khi dùng Extra Trees.
    def test_prediction_endpoint_uses_extra_trees_without_changing_payload(self):
        from . import views

        self.assertTrue(views.PRICE_MODEL_LOADED)

        brand = next(iter(views.HANG_XE_DATA))
        car = views.HANG_XE_DATA[brand][0]
        specs = views.CAR_SPECS_DATA[brand][car]
        response = self.client.post(
            reverse("predict"),
            {
                "hang_xe": brand,
                "ten_xe": car,
                "nam_san_xuat": views.NAM_HIEN_TAI,
                "km_da_di": 50_000,
                "nhien_lieu": specs["nhien_lieu"][0],
                "hop_so": specs["hop_so"][0],
                "tinh_trang": views.encoders["tinh_trang"].classes_[0],
                "so_chu_so_huu": 1,
                "xuat_xu": views.encoders["xuat_xu"].classes_[0],
                "mau_xe": views.encoders["mau_xe"].classes_[0],
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["success"])
        self.assertGreater(payload["gia_du_doan"], 0)
        self.assertGreaterEqual(payload["do_tin_cay"], 0)
        self.assertLessEqual(payload["do_tin_cay"], 99)


# Kiểm tra quyền truy cập và dữ liệu trả về của phòng mô hình AI.
class ModelVisualizationPermissionTests(TestCase):
    # Tạo một tài khoản thường và một tài khoản nhân viên để đối chiếu quyền.
    def setUp(self):
        self.regular_user = User.objects.create_user(
            username="regular_viewer",
            password="test-password",
        )
        self.admin_user = User.objects.create_user(
            username="model_presenter",
            password="test-password",
            is_staff=True,
        )

    # Dựng bộ tham số xe hợp lệ cho API trực quan hóa activation.
    def visualization_params(self):
        from . import views

        brand = next(iter(views.HANG_XE_DATA))
        car = views.HANG_XE_DATA[brand][0]
        specs = views.CAR_SPECS_DATA[brand][car]
        return {
            "hang_xe": brand,
            "ten_xe": car,
            "nam_san_xuat": views.NAM_HIEN_TAI,
            "km_da_di": 50_000,
            "nhien_lieu": specs["nhien_lieu"][0],
            "hop_so": specs["hop_so"][0],
            "tinh_trang": views.encoders["tinh_trang"].classes_[0],
            "so_chu_so_huu": 1,
            "xuat_xu": views.encoders["xuat_xu"].classes_[0],
            "mau_xe": views.encoders["mau_xe"].classes_[0],
        }

    # Xác nhận khách chưa đăng nhập bị chuyển đến trang đăng nhập.
    def test_anonymous_user_is_redirected_to_login(self):
        response = self.client.get(reverse("model_visualization"))

        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse("login"), response.url)

    # Xác nhận tài khoản thường không được mở phòng mô hình.
    def test_regular_user_cannot_view_model_lab(self):
        self.client.force_login(self.regular_user)
        response = self.client.get(reverse("model_visualization"))

        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse("login"), response.url)

    # Xác nhận tài khoản nhân viên xem được trang trực quan hóa.
    def test_staff_user_can_view_model_lab(self):
        self.client.force_login(self.admin_user)
        response = self.client.get(reverse("model_visualization"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Phòng mô hình AI")

    # Xác nhận API trả đủ ma trận CNN và LSTM cho sáu bước vòng đời.
    def test_staff_activation_api_returns_both_model_branches(self):
        self.client.force_login(self.admin_user)
        response = self.client.get(
            reverse("model_visualization_data"),
            self.visualization_params(),
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(len(payload["timeline"]), 6)
        self.assertEqual(np.asarray(payload["cnn"]["matrix"]).shape, (6, 16))
        self.assertEqual(np.asarray(payload["lstm"]["matrix"]).shape, (6, 16))


# Kiểm tra marketplace, quyền sở hữu, đánh giá cảm xúc và chi phí TCO.
class MarketplaceAndOwnershipTests(TestCase):
    # Tạo tài khoản người bán dùng chung cho các ca kiểm thử marketplace.
    def setUp(self):
        self.user = User.objects.create_user(
            username='seller',
            password='test-password',
            email='seller@example.com',
        )

    # Dựng dữ liệu tin đăng hợp lệ từ danh mục xe đang được nạp.
    def vehicle_data(self):
        from . import views

        brand = next(iter(views.HANG_XE_DATA))
        model = views.HANG_XE_DATA[brand][0]
        specs = views.CAR_SPECS_DATA[brand][model]
        return {
            'tieu_de': f'{brand} {model} chính chủ',
            'hang_xe': brand,
            'ten_xe': model,
            'nam_san_xuat': views.NAM_HIEN_TAI,
            'km_da_di': 25_000,
            'nhien_lieu': specs['nhien_lieu'][0],
            'hop_so': specs['hop_so'][0],
            'tinh_trang': views.encoders['tinh_trang'].classes_[0],
            'so_chu_so_huu': 1,
            'xuat_xu': views.encoders['xuat_xu'].classes_[0],
            'mau_xe': views.encoders['mau_xe'].classes_[0],
            'gia_rao': 600,
            'khu_vuc': 'TP. Hồ Chí Minh',
            'so_dien_thoai': '0900000000',
            'mo_ta': 'Xe gia đình sử dụng, thông tin minh bạch.',
            'trang_thai': 'dang_ban',
        }

    # Đăng nhập, tạo tin và trả lại bản ghi vừa lưu để tái sử dụng.
    def create_listing(self):
        from .models import TinDangXe

        self.client.force_login(self.user)
        response = self.client.post(reverse('listing_create'), self.vehicle_data())
        self.assertEqual(response.status_code, 302)
        return TinDangXe.objects.get(nguoi_ban=self.user)

    # Xác nhận trang tài khoản cần đăng nhập còn marketplace là công khai.
    def test_account_requires_login_and_marketplace_is_public(self):
        account_response = self.client.get(reverse('account'))
        marketplace_response = self.client.get(reverse('marketplace'))

        self.assertEqual(account_response.status_code, 302)
        self.assertEqual(marketplace_response.status_code, 200)

    # Xác nhận tin mới nhận được giá cùng độ tin cậy từ AI.
    def test_user_can_publish_listing_with_ai_suggested_price(self):
        listing = self.create_listing()

        self.assertGreater(listing.gia_ai_goi_y, 0)
        self.assertGreaterEqual(listing.do_tin_cay_ai, 0)
        self.assertEqual(listing.trang_thai, 'dang_ban')

    # Xác nhận giá tin đang bán được đưa vào thống kê thị trường.
    def test_market_summary_uses_active_marketplace_listing(self):
        from .views import market_price_summary

        listing = self.create_listing()
        summary = market_price_summary(
            listing.hang_xe,
            listing.ten_xe,
            listing.nam_san_xuat,
        )

        self.assertTrue(summary['available'])
        self.assertEqual(summary['count'], 1)
        self.assertEqual(summary['average'], listing.gia_rao)

    # Xác nhận nội dung tích cực được mô hình NLP phân loại đúng.
    def test_review_is_classified_by_sentiment_model(self):
        from .models import DanhGiaXe

        listing = self.create_listing()
        response = self.client.post(
            reverse('review_create', args=[listing.id]),
            {
                'so_sao': 5,
                'noi_dung': 'Xe chạy rất tốt, êm ái và tôi hoàn toàn hài lòng.',
            },
        )

        self.assertEqual(response.status_code, 302)
        review = DanhGiaXe.objects.get(tin_dang=listing, nguoi_dung=self.user)
        self.assertEqual(review.cam_xuc, 'tich_cuc')
        self.assertGreaterEqual(review.diem_cam_xuc, 0.5)

    # Xác nhận API TCO trả đủ khấu hao, năng lượng và bảo dưỡng.
    def test_tco_endpoint_returns_three_cost_components(self):
        data = self.vehicle_data()
        data.update({'horizon': 3, 'annual_km': 15_000, 'energy_price': 25_000})
        response = self.client.post(reverse('tco_estimate'), data)

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload['success'])
        self.assertGreaterEqual(payload['depreciation_cost'], 0)
        self.assertGreater(payload['fuel_cost'], 0)
        self.assertGreater(payload['maintenance_cost'], 0)
