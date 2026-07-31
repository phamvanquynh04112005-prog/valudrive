import numpy as np
from django.contrib.auth.models import User
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from .neural_features import build_lifecycle_sequences


class LifecycleSequenceTests(SimpleTestCase):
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

    def test_rejects_incorrect_base_feature_count(self):
        with self.assertRaises(ValueError):
            build_lifecycle_sequences(np.zeros(12, dtype=np.float32))


class NeuralPredictionIntegrationTests(TestCase):
    def test_prediction_endpoint_uses_neural_model(self):
        from . import views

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


class ModelVisualizationPermissionTests(TestCase):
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

    def test_anonymous_user_is_redirected_to_login(self):
        response = self.client.get(reverse("model_visualization"))

        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse("login"), response.url)

    def test_regular_user_cannot_view_model_lab(self):
        self.client.force_login(self.regular_user)
        response = self.client.get(reverse("model_visualization"))

        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse("login"), response.url)

    def test_staff_user_can_view_model_lab(self):
        self.client.force_login(self.admin_user)
        response = self.client.get(reverse("model_visualization"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Phòng mô hình AI")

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
