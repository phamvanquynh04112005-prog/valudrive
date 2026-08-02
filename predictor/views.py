import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import csv
import json
import math
import statistics
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from datetime import datetime, timedelta
from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required, user_passes_test
from django.contrib.auth.models import User
from django.shortcuts import get_object_or_404, redirect, render
from django.http import Http404, JsonResponse
from django.views.decorators.http import require_POST
from django.db.models import Count, Avg, Min, Max, Q
from django.utils import timezone
from .forms import DanhGiaXeForm, TinDangXeForm
from .models import DanhGiaXe, GiaThiTruong, LichSuDuDoan, TinDangXe
from .nam_ra_mat import NAM_RA_MAT, get_nam_options
from .neural_features import build_lifecycle_sequences, scale_lifecycle_sequences
from .sentiment import SENTIMENT_METRICS, analyze_sentiment

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NAM_HIEN_TAI = datetime.now().year

try:
    encoders = joblib.load(os.path.join(BASE_DIR, 'encoders.pkl'))
except (FileNotFoundError, OSError, ValueError):
    encoders = {}

try:
    with open(os.path.join(BASE_DIR, 'model_metrics.json'), encoding='utf-8') as f:
        MODEL_METRICS = json.load(f)
except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
    MODEL_METRICS = {'r2': 0, 'mae': 0, 'mape': 0, 'n_samples': 0}

try:
    with open(
        os.path.join(BASE_DIR, 'neural_model_metrics.json'),
        encoding='utf-8',
    ) as metrics_file:
        NEURAL_MODEL_METRICS = json.load(metrics_file)
except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
    NEURAL_MODEL_METRICS = {
        'r2': 0,
        'mae': 0,
        'mape': 0,
        'n_samples': 0,
        'timeline_steps': 6,
    }

try:
    model = keras.models.load_model(
        os.path.join(BASE_DIR, 'car_cnn_lstm.keras'),
        compile=False,
    )
    neural_preprocessor = joblib.load(
        os.path.join(BASE_DIR, 'neural_preprocessor.pkl')
    )
    feature_scaler = neural_preprocessor['feature_scaler']
    target_scaler = neural_preprocessor['target_scaler']
    NEURAL_MODEL_LOADED = True
    cnn_activation_model = keras.Model(
        inputs=model.input,
        outputs=[
            model.get_layer('cnn_conv_1').output,
            model.get_layer('cnn_conv_2').output,
        ],
    )
    source_lstm_layer = model.get_layer('lstm_depreciation_history')
    lstm_probe_config = source_lstm_layer.get_config()
    lstm_probe_config['return_sequences'] = True
    lstm_probe_config['name'] = 'lstm_visualization_probe'
    lstm_sequence_probe = keras.layers.LSTM.from_config(lstm_probe_config)
    lstm_sequence_probe(
        tf.zeros(
            (
                1,
                neural_preprocessor['timeline_steps'],
                neural_preprocessor['sequence_feature_count'],
            )
        )
    )
    lstm_sequence_probe.set_weights(source_lstm_layer.get_weights())
except (FileNotFoundError, OSError, ValueError, KeyError):
    NEURAL_MODEL_LOADED = False
    neural_preprocessor = {}
    cnn_activation_model = None
    lstm_sequence_probe = None

try:
    price_model = joblib.load(os.path.join(BASE_DIR, 'car_extra_trees.pkl'))
    PRICE_MODEL_LOADED = True
except (FileNotFoundError, OSError, ValueError, KeyError):
    price_model = None
    PRICE_MODEL_LOADED = False

MODEL_LOADED = PRICE_MODEL_LOADED or NEURAL_MODEL_LOADED
if not PRICE_MODEL_LOADED and NEURAL_MODEL_LOADED:
    MODEL_METRICS = NEURAL_MODEL_METRICS
MODEL_N_FEATURES = (
    neural_preprocessor.get('base_feature_count', 13)
    if NEURAL_MODEL_LOADED
    else 13
)
MODEL_HAS_EXTRA_FEATURES = MODEL_N_FEATURES >= 13

EXTRA_TREES_FEATURE_COLUMNS = [
    'hang_xe',
    'ten_xe',
    'nhien_lieu',
    'hop_so',
    'tinh_trang',
    'xuat_xu',
    'mau_xe',
    'nam_san_xuat',
    'km_da_di',
    'so_chu_so_huu',
    'gia_goc_trieu_vnd',
    'tuoi_xe',
    'km_per_year',
]

EV_MODEL_KEYWORDS = [
    'e-tron', ' ev', 'ev ', 'ioniq', 'mach-e', 'lightning', 'bolt',
    'lyriq', 'optiq', 'vistiq', 'hummer ev', 'sierra ev', 'prologue',
    'leaf', 'ariya', 'taycan', 'eqb', 'eqc', 'eqe', 'eqs',
    'model 3', 'model s', 'model x', 'model y', 'vf ',
]


def is_electric_model(ten_xe):
    name = f' {ten_xe} '.lower()
    return any(keyword in name for keyword in EV_MODEL_KEYWORDS)


def load_car_options():
    groups = {}
    dataset_paths = [
        os.path.join(BASE_DIR, 'cars_dataset.csv'),
        os.path.join(BASE_DIR, 'car_price_vietnam.csv'),
    ]

    for dataset_path in dataset_paths:
        if not os.path.exists(dataset_path):
            continue
        with open(dataset_path, newline='', encoding='utf-8-sig') as csv_file:
            for row in csv.DictReader(csv_file):
                hang = (row.get('hang_xe') or '').strip()
                ten = (row.get('ten_xe') or '').strip()
                try:
                    nam = float(row.get('nam_san_xuat', ''))
                    gia = float(row.get('gia_goc_trieu_vnd', ''))
                except (TypeError, ValueError):
                    continue
                if not hang or not ten or not math.isfinite(nam) or not math.isfinite(gia):
                    continue

                group = groups.setdefault(
                    (hang, ten),
                    {
                        'years': [],
                        'prices': [],
                        'nhien_lieu': {},
                        'hop_so': {},
                    },
                )
                group['years'].append(nam)
                group['prices'].append(gia)
                for column in ('nhien_lieu', 'hop_so'):
                    value = (row.get(column) or '').strip()
                    if value:
                        group[column][value] = group[column].get(value, 0) + 1

    hang_xe_data = {}
    gia_goc = {}
    car_specs_data = {}
    nam_sx_data = {}

    for (hang, ten), group in sorted(groups.items()):
        hang_xe_data.setdefault(hang, []).append(ten)
        gia_goc.setdefault(hang, {})[ten] = float(
            round(statistics.median(group['prices']), 2)
        )

        spec = {
            column: sorted(
                group[column],
                key=lambda value: -group[column][value],
            )
            for column in ('nhien_lieu', 'hop_so')
        }
        if is_electric_model(ten):
            spec['nhien_lieu'] = ['Điện']
            if 'Tự động' in spec['hop_so']:
                spec['hop_so'] = ['Tự động']
        car_specs_data.setdefault(hang, {})[ten] = spec

        nam_min = min(group['years'])
        nam_bat_dau = int(NAM_RA_MAT.get(hang, {}).get(ten, nam_min))
        # Prefer the dataset year when it is newer than the static release map.
        nam_bat_dau = max(nam_bat_dau, int(nam_min))
        nam_sx_data.setdefault(hang, {})[ten] = max(min(nam_bat_dau, NAM_HIEN_TAI), 1990)

    return hang_xe_data, gia_goc, nam_sx_data, car_specs_data


HANG_XE_DATA, GIA_GOC, NAM_SX_DATA, CAR_SPECS_DATA = load_car_options()
def encode(col, val):
    le = encoders[col]
    if val in le.classes_:
        return int(le.transform([val])[0])
    return 0


def do_predict(hang_xe, ten_xe, nam_san_xuat, km_da_di, nhien_lieu,
               hop_so, tinh_trang, so_chu, xuat_xu, mau_xe,
               reference_year=None, compute_confidence=True):
    if hang_xe not in HANG_XE_DATA or ten_xe not in HANG_XE_DATA[hang_xe]:
        raise ValueError('Hãng xe hoặc dòng xe không tồn tại trong dữ liệu.')
    minimum_year = NAM_SX_DATA.get(hang_xe, {}).get(ten_xe, 1990)
    if nam_san_xuat < minimum_year or nam_san_xuat > NAM_HIEN_TAI:
        raise ValueError(
            f'Năm sản xuất phải từ {minimum_year} đến {NAM_HIEN_TAI}.'
        )
    if km_da_di < 0 or km_da_di > 1_000_000:
        raise ValueError('Số kilomet không hợp lệ.')
    gia_goc = float(GIA_GOC.get(hang_xe, {}).get(ten_xe, 500))

    reference_year = reference_year or NAM_HIEN_TAI
    tuoi_xe = max(reference_year - nam_san_xuat, 0)
    km_per_year = km_da_di / (tuoi_xe + 1)

    if PRICE_MODEL_LOADED:
        extra_trees_input = pd.DataFrame(
            [{
                'hang_xe': hang_xe,
                'ten_xe': ten_xe,
                'nhien_lieu': nhien_lieu,
                'hop_so': hop_so,
                'tinh_trang': tinh_trang,
                'xuat_xu': xuat_xu,
                'mau_xe': mau_xe,
                'nam_san_xuat': nam_san_xuat,
                'km_da_di': km_da_di,
                'so_chu_so_huu': so_chu,
                'gia_goc_trieu_vnd': gia_goc,
                'tuoi_xe': tuoi_xe,
                'km_per_year': km_per_year,
            }],
            columns=EXTRA_TREES_FEATURE_COLUMNS,
        )
        depreciation_ratio = float(
            np.clip(price_model.predict(extra_trees_input)[0], 0.05, 1.2)
        )
        gia_du_doan = round(depreciation_ratio * gia_goc, 2)

        do_tin_cay = 0.0
        if compute_confidence:
            preprocessor = price_model.named_steps['preprocessor']
            regressor = price_model.named_steps['regressor']
            transformed = preprocessor.transform(extra_trees_input)
            tree_ratios = np.asarray(
                [tree.predict(transformed)[0] for tree in regressor.estimators_],
                dtype=float,
            )
            tree_prices = np.clip(tree_ratios, 0.05, 1.2) * gia_goc
            model_std = float(np.std(tree_prices))
            test_mae = float(MODEL_METRICS.get('mae', 0))
            uncertainty = np.sqrt(model_std ** 2 + test_mae ** 2)
            relative_uncertainty = uncertainty / (gia_du_doan + 1e-6)
            do_tin_cay = float(
                round(max(0, min(99, (1 - relative_uncertainty) * 100)), 1)
            )
        return gia_du_doan, gia_goc, do_tin_cay

    base_features = [
        encode('hang_xe', hang_xe), encode('ten_xe', ten_xe),
        nam_san_xuat, km_da_di,
        encode('nhien_lieu', nhien_lieu), encode('hop_so', hop_so),
        encode('tinh_trang', tinh_trang), so_chu,
        encode('xuat_xu', xuat_xu), encode('mau_xe', mau_xe), gia_goc,
    ]

    if MODEL_HAS_EXTRA_FEATURES:
        base_features += [tuoi_xe, km_per_year]

    lifecycle = build_lifecycle_sequences(np.array([base_features]))
    features = scale_lifecycle_sequences(lifecycle, feature_scaler)

    predicted_scaled = model(features, training=False).numpy()
    depreciation_ratio = float(
        target_scaler.inverse_transform(predicted_scaled)[0, 0]
    )
    depreciation_ratio = float(np.clip(depreciation_ratio, 0.05, 1.2))
    gia_du_doan = round(depreciation_ratio * gia_goc, 2)

    do_tin_cay = 0.0
    if compute_confidence:
        # Monte Carlo Dropout estimates model uncertainty from repeated forward passes.
        mc_features = np.repeat(features, 20, axis=0)
        mc_scaled = model(mc_features, training=True).numpy()
        mc_ratios = target_scaler.inverse_transform(mc_scaled).ravel()
        mc_prices = np.clip(mc_ratios, 0.05, 1.2) * gia_goc
        model_std = float(np.std(mc_prices))
        test_mae = float(MODEL_METRICS.get('mae', 0))
        uncertainty = np.sqrt(model_std ** 2 + test_mae ** 2)
        relative_uncertainty = uncertainty / (gia_du_doan + 1e-6)
        do_tin_cay = float(
            round(max(0, min(99, (1 - relative_uncertainty) * 100)), 1)
        )

    return gia_du_doan, gia_goc, do_tin_cay


def is_admin_user(user):
    return user.is_authenticated and user.is_staff


def normalize_activation_matrix(matrix, unit_count=16):
    matrix = np.asarray(matrix, dtype=np.float32)
    scores = np.mean(np.abs(matrix), axis=0)
    selected = np.argsort(scores)[-unit_count:]
    selected = selected[np.argsort(scores[selected])[::-1]]
    return matrix[:, selected], selected


def normalize_car_specs(hang_xe, ten_xe, nhien_lieu, hop_so):
    spec = CAR_SPECS_DATA.get(hang_xe, {}).get(ten_xe, {})
    fuel_options = spec.get('nhien_lieu') or []
    transmission_options = spec.get('hop_so') or []

    if fuel_options and nhien_lieu not in fuel_options:
        nhien_lieu = fuel_options[0]
    if transmission_options and hop_so not in transmission_options:
        hop_so = transmission_options[0]

    return nhien_lieu, hop_so


def market_price_summary(hang_xe, ten_xe, nam_san_xuat=None):
    listing_query = TinDangXe.objects.filter(
        hang_xe=hang_xe,
        ten_xe=ten_xe,
        trang_thai='dang_ban',
    )
    snapshot_query = GiaThiTruong.objects.filter(
        hang_xe=hang_xe,
        ten_xe=ten_xe,
        dang_hoat_dong=True,
        thoi_gian_thu_thap__gte=timezone.now() - timedelta(days=30),
    )
    if nam_san_xuat:
        listing_query = listing_query.filter(
            nam_san_xuat__gte=max(nam_san_xuat - 2, 1900),
            nam_san_xuat__lte=nam_san_xuat + 2,
        )
        snapshot_query = snapshot_query.filter(
            Q(nam_san_xuat__isnull=True)
            | Q(
                nam_san_xuat__gte=max(nam_san_xuat - 2, 1900),
                nam_san_xuat__lte=nam_san_xuat + 2,
            )
        )

    marketplace_prices = list(listing_query.values_list('gia_rao', flat=True))
    external_prices = list(snapshot_query.values_list('gia_trieu', flat=True))
    prices = marketplace_prices + external_prices
    if not prices:
        return {
            'available': False,
            'count': 0,
            'average': None,
            'minimum': None,
            'maximum': None,
            'source': 'Chưa có tin phù hợp',
            'updated_at': None,
        }

    latest_snapshot = snapshot_query.order_by('-thoi_gian_thu_thap').first()
    latest_listing = listing_query.order_by('-thoi_gian_cap_nhat').first()
    updated_candidates = [
        value for value in [
            latest_snapshot.thoi_gian_thu_thap if latest_snapshot else None,
            latest_listing.thoi_gian_cap_nhat if latest_listing else None,
        ] if value
    ]
    sources = []
    if marketplace_prices:
        sources.append('ValuDrive Marketplace')
    if external_prices:
        source_names = snapshot_query.values_list('nguon', flat=True).distinct()
        labels = dict(GiaThiTruong.NGUON)
        sources.extend(labels.get(source, source) for source in source_names)
    return {
        'available': True,
        'count': len(prices),
        'average': round(statistics.mean(prices), 1),
        'minimum': round(min(prices), 1),
        'maximum': round(max(prices), 1),
        'source': ', '.join(sources),
        'updated_at': max(updated_candidates).isoformat() if updated_candidates else None,
    }

# ─── Views ────────────────────────────────────────────────────────────────────

def index(request):
    lich_su = get_history_queryset(request)[:6]
    tong_du_doan = LichSuDuDoan.objects.count()
    context = {
        'hang_xe_list': list(HANG_XE_DATA.keys()),
        'hang_xe_data': json.dumps(HANG_XE_DATA),
        'gia_goc_data': json.dumps(GIA_GOC),
        'nam_sx_data': json.dumps(NAM_SX_DATA),
        'car_specs_data': json.dumps(CAR_SPECS_DATA),
        'nam_hien_tai': NAM_HIEN_TAI,
        'model_loaded': MODEL_LOADED,
        'model_metrics': MODEL_METRICS,
        'lich_su': lich_su,
        'tong_du_doan': tong_du_doan,
    }
    return render(request, 'predictor/index.html', context)


def get_history_queryset(request):
    if request.user.is_authenticated:
        return LichSuDuDoan.objects.filter(user=request.user)
    return LichSuDuDoan.objects.none()


def login_view(request):
    if request.user.is_authenticated:
        return redirect('index')

    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        password = request.POST.get('password', '')
        next_url = request.POST.get('next') or request.GET.get('next') or 'index'

        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            return redirect(next_url)
        messages.error(request, 'Tên đăng nhập hoặc mật khẩu không đúng.')

    return render(request, 'predictor/login.html', {'next': request.GET.get('next', '')})


def register_view(request):
    if request.user.is_authenticated:
        return redirect('index')

    if request.method == 'POST':
        username = request.POST.get('username', '').strip()
        email = request.POST.get('email', '').strip()
        password = request.POST.get('password', '')
        password_confirm = request.POST.get('password_confirm', '')

        if not username or not password:
            messages.error(request, 'Vui lòng nhập tên đăng nhập và mật khẩu.')
        elif password != password_confirm:
            messages.error(request, 'Mật khẩu xác nhận không khớp.')
        elif User.objects.filter(username=username).exists():
            messages.error(request, 'Tên đăng nhập đã tồn tại.')
        else:
            user = User.objects.create_user(username=username, email=email, password=password)
            login(request, user)
            return redirect('index')

    return render(request, 'predictor/register.html')


def logout_view(request):
    logout(request)
    return redirect('index')


@login_required(login_url='login')
def account_view(request):
    if request.method == 'POST':
        request.user.first_name = request.POST.get('first_name', '').strip()[:150]
        request.user.last_name = request.POST.get('last_name', '').strip()[:150]
        request.user.email = request.POST.get('email', '').strip()[:254]
        request.user.save(update_fields=['first_name', 'last_name', 'email'])
        messages.success(request, 'Thông tin tài khoản đã được cập nhật.')
        return redirect('account')

    context = {
        'prediction_count': LichSuDuDoan.objects.filter(user=request.user).count(),
        'listing_count': TinDangXe.objects.filter(nguoi_ban=request.user).count(),
        'active_listing_count': TinDangXe.objects.filter(
            nguoi_ban=request.user,
            trang_thai='dang_ban',
        ).count(),
        'review_count': DanhGiaXe.objects.filter(nguoi_dung=request.user).count(),
        'recent_predictions': LichSuDuDoan.objects.filter(user=request.user)[:5],
        'user_listings': TinDangXe.objects.filter(nguoi_ban=request.user)[:8],
    }
    return render(request, 'predictor/account.html', context)


def marketplace_view(request):
    listings = TinDangXe.objects.filter(trang_thai='dang_ban').select_related('nguoi_ban')
    query = request.GET.get('q', '').strip()
    brand = request.GET.get('hang_xe', '').strip()
    if query:
        listings = listings.filter(
            Q(tieu_de__icontains=query)
            | Q(hang_xe__icontains=query)
            | Q(ten_xe__icontains=query)
            | Q(khu_vuc__icontains=query)
        )
    if brand:
        listings = listings.filter(hang_xe=brand)
    context = {
        'listings': listings,
        'hang_xe_list': list(HANG_XE_DATA.keys()),
        'query': query,
        'selected_brand': brand,
        'listing_count': listings.count(),
    }
    return render(request, 'predictor/marketplace.html', context)


def listing_detail_view(request, listing_id):
    listing = get_object_or_404(
        TinDangXe.objects.select_related('nguoi_ban'),
        pk=listing_id,
    )
    if listing.trang_thai != 'dang_ban' and request.user != listing.nguoi_ban:
        raise Http404('Tin đăng không còn công khai.')
    reviews = listing.danh_gia.select_related('nguoi_dung')
    model_reviews = DanhGiaXe.objects.filter(
        hang_xe=listing.hang_xe,
        ten_xe=listing.ten_xe,
    )
    review_stats = model_reviews.aggregate(
        average_rating=Avg('so_sao'),
        positive_count=Count('id', filter=Q(cam_xuc='tich_cuc')),
        total=Count('id'),
    )
    total = review_stats['total'] or 0
    review_stats['satisfaction'] = round(
        (review_stats['positive_count'] or 0) / total * 100,
        1,
    ) if total else None
    context = {
        'listing': listing,
        'reviews': reviews,
        'review_stats': review_stats,
        'review_form': DanhGiaXeForm(),
        'sentiment_metrics': SENTIMENT_METRICS,
        'market_summary': market_price_summary(
            listing.hang_xe,
            listing.ten_xe,
            listing.nam_san_xuat,
        ),
    }
    return render(request, 'predictor/listing_detail.html', context)


def listing_form_context(form, title):
    return {
        'form': form,
        'page_title': title,
        'hang_xe_list': list(HANG_XE_DATA.keys()),
        'hang_xe_data': json.dumps(HANG_XE_DATA),
        'nam_sx_data': json.dumps(NAM_SX_DATA),
        'car_specs_data': json.dumps(CAR_SPECS_DATA),
        'nam_hien_tai': NAM_HIEN_TAI,
        'tinh_trang_list': encoders['tinh_trang'].classes_.tolist(),
        'xuat_xu_list': encoders['xuat_xu'].classes_.tolist(),
        'mau_xe_list': encoders['mau_xe'].classes_.tolist(),
    }


@login_required(login_url='login')
def listing_create_view(request):
    form = TinDangXeForm(request.POST or None, request.FILES or None)
    if request.method == 'POST' and form.is_valid():
        listing = form.save(commit=False)
        listing.nguoi_ban = request.user
        listing.nhien_lieu, listing.hop_so = normalize_car_specs(
            listing.hang_xe,
            listing.ten_xe,
            listing.nhien_lieu,
            listing.hop_so,
        )
        try:
            ai_price, _, confidence = do_predict(
                listing.hang_xe, listing.ten_xe, listing.nam_san_xuat,
                listing.km_da_di, listing.nhien_lieu, listing.hop_so,
                listing.tinh_trang, listing.so_chu_so_huu,
                listing.xuat_xu, listing.mau_xe,
            )
        except Exception as error:
            form.add_error(None, f'Không thể tính giá AI: {error}')
        else:
            listing.gia_ai_goi_y = ai_price
            listing.do_tin_cay_ai = confidence
            listing.save()
            messages.success(request, 'Tin xe đã được đăng lên marketplace.')
            return redirect('listing_detail', listing_id=listing.id)
    return render(
        request,
        'predictor/listing_form.html',
        listing_form_context(form, 'Đăng bán xe'),
    )


@login_required(login_url='login')
def listing_edit_view(request, listing_id):
    listing = get_object_or_404(TinDangXe, pk=listing_id, nguoi_ban=request.user)
    form = TinDangXeForm(request.POST or None, request.FILES or None, instance=listing)
    if request.method == 'POST' and form.is_valid():
        updated = form.save(commit=False)
        updated.nhien_lieu, updated.hop_so = normalize_car_specs(
            updated.hang_xe, updated.ten_xe, updated.nhien_lieu, updated.hop_so
        )
        ai_price, _, confidence = do_predict(
            updated.hang_xe, updated.ten_xe, updated.nam_san_xuat,
            updated.km_da_di, updated.nhien_lieu, updated.hop_so,
            updated.tinh_trang, updated.so_chu_so_huu,
            updated.xuat_xu, updated.mau_xe,
        )
        updated.gia_ai_goi_y = ai_price
        updated.do_tin_cay_ai = confidence
        updated.save()
        messages.success(request, 'Tin đăng đã được cập nhật.')
        return redirect('listing_detail', listing_id=listing.id)
    return render(
        request,
        'predictor/listing_form.html',
        listing_form_context(form, 'Cập nhật tin đăng'),
    )


@login_required(login_url='login')
@require_POST
def listing_delete_view(request, listing_id):
    listing = get_object_or_404(TinDangXe, pk=listing_id, nguoi_ban=request.user)
    listing.delete()
    messages.success(request, 'Tin đăng đã được xóa.')
    return redirect('account')


@login_required(login_url='login')
@require_POST
def review_create_view(request, listing_id):
    listing = get_object_or_404(TinDangXe, pk=listing_id)
    form = DanhGiaXeForm(request.POST)
    if form.is_valid():
        review, _ = DanhGiaXe.objects.get_or_create(
            nguoi_dung=request.user,
            tin_dang=listing,
            defaults={
                'hang_xe': listing.hang_xe,
                'ten_xe': listing.ten_xe,
                'so_sao': form.cleaned_data['so_sao'],
                'noi_dung': form.cleaned_data['noi_dung'],
                'cam_xuc': 'tich_cuc',
            },
        )
        review.so_sao = form.cleaned_data['so_sao']
        review.noi_dung = form.cleaned_data['noi_dung']
        review.cam_xuc, review.diem_cam_xuc = analyze_sentiment(review.noi_dung)
        review.save()
        messages.success(request, 'Đánh giá đã được NLP phân tích và lưu lại.')
    else:
        messages.error(request, 'Đánh giá chưa hợp lệ.')
    return redirect('listing_detail', listing_id=listing.id)


@login_required(login_url='login')
@require_POST
def listing_ai_suggestion(request):
    try:
        hang = request.POST.get('hang_xe', '').strip()
        ten = request.POST.get('ten_xe', '').strip()
        year = int(request.POST.get('nam_san_xuat', 0))
        mileage = int(request.POST.get('km_da_di', 0))
        owners = int(request.POST.get('so_chu_so_huu', 1))
        fuel, transmission = normalize_car_specs(
            hang,
            ten,
            request.POST.get('nhien_lieu', 'Xăng'),
            request.POST.get('hop_so', 'Tự động'),
        )
        price, original, confidence = do_predict(
            hang, ten, year, mileage, fuel, transmission,
            request.POST.get('tinh_trang', 'Tốt'), owners,
            request.POST.get('xuat_xu', 'Nhập khẩu'),
            request.POST.get('mau_xe', 'Trắng'),
        )
        return JsonResponse({
            'success': True,
            'gia_ai_goi_y': price,
            'gia_goc': original,
            'do_tin_cay': confidence,
            'gia_rao_min': round(price * 0.95, 1),
            'gia_rao_max': round(price * 1.05, 1),
        })
    except (TypeError, ValueError) as error:
        return JsonResponse({'error': str(error)}, status=400)
    except Exception as error:
        return JsonResponse({'error': str(error)}, status=500)


@require_POST
def tco_estimate_view(request):
    try:
        horizon = int(request.POST.get('horizon', 3))
        if horizon not in (3, 5):
            raise ValueError('Thời gian TCO chỉ hỗ trợ 3 hoặc 5 năm.')
        annual_km = int(request.POST.get('annual_km', 15000))
        if annual_km < 0 or annual_km > 100000:
            raise ValueError('Quãng đường mỗi năm không hợp lệ.')

        hang = request.POST.get('hang_xe', '').strip()
        ten = request.POST.get('ten_xe', '').strip()
        year = int(request.POST.get('nam_san_xuat', 0))
        mileage = int(request.POST.get('km_da_di', 0))
        owners = int(request.POST.get('so_chu_so_huu', 1))
        fuel, transmission = normalize_car_specs(
            hang, ten,
            request.POST.get('nhien_lieu', 'Xăng'),
            request.POST.get('hop_so', 'Tự động'),
        )
        common = [
            hang, ten, year, mileage, fuel, transmission,
            request.POST.get('tinh_trang', 'Tốt'), owners,
            request.POST.get('xuat_xu', 'Nhập khẩu'),
            request.POST.get('mau_xe', 'Trắng'),
        ]
        current_price, _, _ = do_predict(*common, compute_confidence=False)
        future_common = common.copy()
        future_common[3] = mileage + annual_km * horizon
        future_price, _, _ = do_predict(
            *future_common,
            reference_year=NAM_HIEN_TAI + horizon,
            compute_confidence=False,
        )
        future_price = min(current_price, future_price)

        assumptions = {
            'Xăng': (8.0, 25000, 0.018, 'lít'),
            'Dầu': (7.0, 22000, 0.020, 'lít'),
            'Điện': (18.0, 3500, 0.012, 'kWh'),
            'Hybrid': (5.0, 25000, 0.016, 'lít'),
        }
        consumption, default_unit_price, maintenance_rate, unit = assumptions.get(
            fuel, assumptions['Xăng']
        )
        unit_price = float(request.POST.get('energy_price', default_unit_price))
        fuel_cost = annual_km * horizon / 100 * consumption * unit_price / 1_000_000
        maintenance_cost = current_price * maintenance_rate * horizon
        depreciation_cost = max(current_price - future_price, 0)
        total_cost = fuel_cost + maintenance_cost + depreciation_cost

        return JsonResponse({
            'success': True,
            'horizon': horizon,
            'annual_km': annual_km,
            'current_price': round(current_price, 1),
            'future_price': round(future_price, 1),
            'depreciation_cost': round(depreciation_cost, 1),
            'fuel_cost': round(fuel_cost, 1),
            'maintenance_cost': round(maintenance_cost, 1),
            'total_cost': round(total_cost, 1),
            'monthly_cost': round(total_cost / (horizon * 12), 2),
            'assumptions': {
                'consumption': consumption,
                'energy_price': unit_price,
                'energy_unit': unit,
                'maintenance_rate': round(maintenance_rate * 100, 1),
            },
        })
    except (TypeError, ValueError) as error:
        return JsonResponse({'error': str(error)}, status=400)
    except Exception as error:
        return JsonResponse({'error': str(error)}, status=500)


def predict_view(request):
    if request.method != 'POST':
        return JsonResponse({'error': 'POST only'}, status=405)
    if not MODEL_LOADED:
        return JsonResponse({'error': 'Model chưa sẵn sàng'}, status=500)
    try:
        hang_xe      = request.POST.get('hang_xe','').strip()
        ten_xe       = request.POST.get('ten_xe','').strip()
        nam_san_xuat = int(request.POST.get('nam_san_xuat', 0))
        km_da_di     = int(request.POST.get('km_da_di', 0))
        nhien_lieu   = request.POST.get('nhien_lieu','Xăng')
        hop_so       = request.POST.get('hop_so','Tự động')
        tinh_trang   = request.POST.get('tinh_trang','Tốt')
        so_chu       = int(request.POST.get('so_chu_so_huu', 1))
        xuat_xu      = request.POST.get('xuat_xu','Nhập khẩu')
        mau_xe       = request.POST.get('mau_xe','Trắng')

        # Validation
        if not hang_xe or not ten_xe:
            return JsonResponse({'error': 'Vui lòng chọn hãng xe và dòng xe'}, status=400)

        nam_bat_dau = NAM_RA_MAT.get(hang_xe, {}).get(ten_xe, 1990)
        if nam_san_xuat < nam_bat_dau or nam_san_xuat > NAM_HIEN_TAI:
            return JsonResponse({
                'error': f'Năm sản xuất không hợp lệ cho {hang_xe} {ten_xe} '
                         f'({nam_bat_dau}-{NAM_HIEN_TAI})'
            }, status=400)
        if km_da_di < 0 or km_da_di > 1000000:
            return JsonResponse({'error': 'Số km không hợp lệ'}, status=400)

        nhien_lieu, hop_so = normalize_car_specs(hang_xe, ten_xe, nhien_lieu, hop_so)

        gia_du_doan, gia_goc, do_tin_cay = do_predict(
            hang_xe, ten_xe, nam_san_xuat, km_da_di,
            nhien_lieu, hop_so, tinh_trang, so_chu, xuat_xu, mau_xe
        )
        ty_le_khau_hao = round((gia_goc - gia_du_doan) / gia_goc * 100, 1)

        # Khoảng giá ±5%
        gia_min = round(gia_du_doan * 0.95, 1)
        gia_max = round(gia_du_doan * 1.05, 1)

        ip = request.META.get('REMOTE_ADDR')
        LichSuDuDoan.objects.create(
            user=request.user if request.user.is_authenticated else None,
            hang_xe=hang_xe, ten_xe=ten_xe,
            nam_san_xuat=nam_san_xuat, km_da_di=km_da_di,
            nhien_lieu=nhien_lieu, hop_so=hop_so,
            tinh_trang=tinh_trang, so_chu_so_huu=so_chu,
            xuat_xu=xuat_xu, mau_xe=mau_xe,
            gia_goc=gia_goc, gia_du_doan=gia_du_doan,
            do_tin_cay=do_tin_cay, ip_address=ip,
        )

        return JsonResponse({
            'success': True,
            'gia_du_doan': gia_du_doan,
            'gia_goc': gia_goc,
            'gia_min': gia_min,
            'gia_max': gia_max,
            'ty_le_khau_hao': ty_le_khau_hao,
            'do_tin_cay': do_tin_cay,
            'hang_xe': hang_xe,
            'ten_xe': ten_xe,
            'nam_san_xuat': nam_san_xuat,
            'km_da_di': km_da_di,
        })
    except ValueError as e:
        return JsonResponse({'error': f'Dữ liệu không hợp lệ: {str(e)}'}, status=400)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def compare_view(request):
    context = {
        'hang_xe_list': list(HANG_XE_DATA.keys()),
        'hang_xe_data': json.dumps(HANG_XE_DATA),
        'gia_goc_data': json.dumps(GIA_GOC),
        'nam_sx_data': json.dumps(NAM_SX_DATA),
        'car_specs_data': json.dumps(CAR_SPECS_DATA),
        'nam_hien_tai': NAM_HIEN_TAI,
        'model_loaded': MODEL_LOADED,
    }
    return render(request, 'predictor/compare.html', context)


def compare_api(request):
    if request.method != 'POST':
        return JsonResponse({'error': 'POST only'}, status=405)
    if not MODEL_LOADED:
        return JsonResponse({'error': 'Model chưa sẵn sàng'}, status=500)

    results = []
    for prefix in ['xe1_', 'xe2_']:
        try:
            hang  = request.POST.get(prefix+'hang_xe','').strip()
            ten   = request.POST.get(prefix+'ten_xe','').strip()
            nam   = int(request.POST.get(prefix+'nam_san_xuat', 0))
            km    = int(request.POST.get(prefix+'km_da_di', -1))
            nl    = request.POST.get(prefix+'nhien_lieu','Xăng')
            hs    = request.POST.get(prefix+'hop_so','Tự động')
            tt    = request.POST.get(prefix+'tinh_trang','Tốt')
            chu   = int(request.POST.get(prefix+'so_chu_so_huu', 1))
            xx    = request.POST.get(prefix+'xuat_xu','Nhập khẩu')
            mau   = request.POST.get(prefix+'mau_xe','Trắng')

            if not hang or not ten:
                return JsonResponse({'error': f'{prefix} Vui lòng chọn hãng xe và dòng xe'}, status=400)

            nam_bat_dau = NAM_RA_MAT.get(hang, {}).get(ten, 1990)
            if nam < nam_bat_dau or nam > NAM_HIEN_TAI:
                return JsonResponse({'error': f'{prefix} Năm sản xuất không hợp lệ cho {hang} {ten} ({nam_bat_dau}-{NAM_HIEN_TAI})'}, status=400)
            if km < 0 or km > 1000000:
                return JsonResponse({'error': f'{prefix} Số km không hợp lệ'}, status=400)

            nl, hs = normalize_car_specs(hang, ten, nl, hs)

            gia, goc, tin_cay = do_predict(hang, ten, nam, km, nl, hs, tt, chu, xx, mau)
            market = market_price_summary(hang, ten, nam)
            results.append({
                'hang_xe': hang, 'ten_xe': ten,
                'nam_san_xuat': nam, 'km_da_di': km,
                'gia_du_doan': gia, 'gia_goc': goc,
                'do_tin_cay': tin_cay,
                'ty_le_khau_hao': round((goc-gia)/goc*100, 1),
                'gia_min': round(gia*0.95,1), 'gia_max': round(gia*1.05,1),
                'gia_xe_moi_tham_chieu': goc,
                'thi_truong': market,
            })
        except ValueError as e:
            return JsonResponse({'error': f'{prefix} Dữ liệu không hợp lệ: {str(e)}'}, status=400)
        except Exception as e:
            return JsonResponse({'error': f'{prefix} {str(e)}'}, status=400)

    return JsonResponse({'results': results})


def statistics_view(request):
    qs = LichSuDuDoan.objects.all()
    tong = qs.count()

    # Top hãng
    top_hang = list(qs.values('hang_xe').annotate(so_luong=Count('id')).order_by('-so_luong')[:10])
    # Top dòng
    top_dong = list(qs.values('hang_xe','ten_xe').annotate(so_luong=Count('id')).order_by('-so_luong')[:10])
    # Theo tình trạng
    theo_tt = list(qs.values('tinh_trang').annotate(so_luong=Count('id'), gia_tb=Avg('gia_du_doan')).order_by('-so_luong'))
    # Theo nhiên liệu
    theo_nl = list(qs.values('nhien_lieu').annotate(so_luong=Count('id')).order_by('-so_luong'))
    # Gia trung binh theo hang
    gia_tb_hang = list(qs.values('hang_xe').annotate(gia_tb=Avg('gia_du_doan'), so_luong=Count('id')).order_by('-gia_tb'))

    context = {
        'tong': tong,
        'top_hang': top_hang,
        'top_dong': top_dong,
        'theo_tt': theo_tt,
        'theo_nl': theo_nl,
        'gia_tb_hang': gia_tb_hang,
        'top_hang_json': json.dumps(top_hang),
        'theo_tt_json': json.dumps(theo_tt),
        'theo_nl_json': json.dumps(theo_nl),
        'gia_tb_hang_json': json.dumps(gia_tb_hang),
        'model_metrics': MODEL_METRICS,
    }
    return render(request, 'predictor/statistics.html', context)


@login_required(login_url='login')
def history_view(request):
    lich_su = LichSuDuDoan.objects.filter(user=request.user)[:50]
    return render(request, 'predictor/history.html', {'lich_su': lich_su})


@user_passes_test(is_admin_user, login_url='login')
def model_visualization_view(request):
    default_brand = (
        'Toyota' if 'Toyota' in HANG_XE_DATA else next(iter(HANG_XE_DATA), '')
    )
    default_model = (
        HANG_XE_DATA.get(default_brand, [''])[0] if default_brand else ''
    )
    context = {
        'hang_xe_list': list(HANG_XE_DATA.keys()),
        'hang_xe_data': HANG_XE_DATA,
        'nam_sx_data': NAM_SX_DATA,
        'car_specs_data': CAR_SPECS_DATA,
        'tinh_trang_list': encoders['tinh_trang'].classes_.tolist(),
        'xuat_xu_list': encoders['xuat_xu'].classes_.tolist(),
        'mau_xe_list': encoders['mau_xe'].classes_.tolist(),
        'default_brand': default_brand,
        'default_model': default_model,
        'nam_hien_tai': NAM_HIEN_TAI,
        'model_metrics': NEURAL_MODEL_METRICS,
    }
    return render(request, 'predictor/model_visualization.html', context)


@user_passes_test(is_admin_user, login_url='login')
def model_visualization_data(request):
    if not NEURAL_MODEL_LOADED:
        return JsonResponse({'error': 'Model chưa sẵn sàng'}, status=503)

    try:
        hang_xe = request.GET.get('hang_xe', '').strip()
        ten_xe = request.GET.get('ten_xe', '').strip()
        nam_san_xuat = int(request.GET.get('nam_san_xuat', NAM_HIEN_TAI))
        km_da_di = int(request.GET.get('km_da_di', 50_000))
        nhien_lieu = request.GET.get('nhien_lieu', '').strip()
        hop_so = request.GET.get('hop_so', '').strip()
        tinh_trang = request.GET.get('tinh_trang', '').strip()
        so_chu = int(request.GET.get('so_chu_so_huu', 1))
        xuat_xu = request.GET.get('xuat_xu', '').strip()
        mau_xe = request.GET.get('mau_xe', '').strip()

        if ten_xe not in HANG_XE_DATA.get(hang_xe, []):
            return JsonResponse({'error': 'Hãng xe hoặc dòng xe không hợp lệ'}, status=400)

        nam_bat_dau = NAM_SX_DATA.get(hang_xe, {}).get(ten_xe, 1990)
        if nam_san_xuat < nam_bat_dau or nam_san_xuat > NAM_HIEN_TAI:
            return JsonResponse(
                {'error': f'Năm sản xuất phải từ {nam_bat_dau} đến {NAM_HIEN_TAI}'},
                status=400,
            )
        if km_da_di < 0 or km_da_di > 1_000_000:
            return JsonResponse({'error': 'Số km không hợp lệ'}, status=400)
        if so_chu < 1 or so_chu > 10:
            return JsonResponse({'error': 'Số chủ sở hữu không hợp lệ'}, status=400)

        nhien_lieu, hop_so = normalize_car_specs(
            hang_xe, ten_xe, nhien_lieu, hop_so
        )
        for column, value in (
            ('tinh_trang', tinh_trang),
            ('xuat_xu', xuat_xu),
            ('mau_xe', mau_xe),
        ):
            if value not in encoders[column].classes_:
                return JsonResponse(
                    {'error': f'Giá trị {column} không hợp lệ'},
                    status=400,
                )

        gia_du_doan, gia_goc, do_tin_cay = do_predict(
            hang_xe,
            ten_xe,
            nam_san_xuat,
            km_da_di,
            nhien_lieu,
            hop_so,
            tinh_trang,
            so_chu,
            xuat_xu,
            mau_xe,
        )

        tuoi_xe = max(NAM_HIEN_TAI - nam_san_xuat, 0)
        base_features = np.array(
            [[
                encode('hang_xe', hang_xe),
                encode('ten_xe', ten_xe),
                nam_san_xuat,
                km_da_di,
                encode('nhien_lieu', nhien_lieu),
                encode('hop_so', hop_so),
                encode('tinh_trang', tinh_trang),
                so_chu,
                encode('xuat_xu', xuat_xu),
                encode('mau_xe', mau_xe),
                gia_goc,
                tuoi_xe,
                km_da_di / (tuoi_xe + 1),
            ]],
            dtype=np.float32,
        )
        lifecycle = build_lifecycle_sequences(base_features)
        scaled_lifecycle = scale_lifecycle_sequences(
            lifecycle, feature_scaler
        )

        _, cnn_output = cnn_activation_model(
            scaled_lifecycle, training=False
        )
        lstm_output = lstm_sequence_probe(
            scaled_lifecycle, training=False
        )
        cnn_matrix, cnn_filters = normalize_activation_matrix(
            cnn_output.numpy()[0]
        )
        lstm_matrix, lstm_units = normalize_activation_matrix(
            lstm_output.numpy()[0]
        )

        timeline = []
        for index, state in enumerate(lifecycle[0]):
            timeline.append({
                'step': index + 1,
                'progress': round(float(state[13]) * 100, 1),
                'age': round(float(state[11]), 1),
                'mileage': round(float(state[3])),
                'owners': round(float(state[7]), 1),
                'km_per_year': round(float(state[12])),
            })

        return JsonResponse({
            'vehicle': {
                'brand': hang_xe,
                'model': ten_xe,
                'year': nam_san_xuat,
                'mileage': km_da_di,
                'fuel': nhien_lieu,
                'transmission': hop_so,
            },
            'prediction': {
                'price': gia_du_doan,
                'original_price': gia_goc,
                'depreciation_ratio': round(gia_du_doan / gia_goc * 100, 1),
                'confidence': do_tin_cay,
            },
            'timeline': timeline,
            'cnn': {
                'matrix': np.round(cnn_matrix, 5).tolist(),
                'filters': [int(value) for value in cnn_filters],
            },
            'lstm': {
                'matrix': np.round(lstm_matrix, 5).tolist(),
                'units': [int(value) for value in lstm_units],
            },
            'metrics': NEURAL_MODEL_METRICS,
        })
    except (TypeError, ValueError) as error:
        return JsonResponse(
            {'error': f'Dữ liệu không hợp lệ: {error}'},
            status=400,
        )


def get_models(request):
    hang = request.GET.get('hang', '')
    models_list = HANG_XE_DATA.get(hang, [])
    gia_goc_map = GIA_GOC.get(hang, {})
    return JsonResponse({'models': models_list, 'gia_goc': gia_goc_map})


def get_nam_sx(request):
    """Trả về list năm SX hợp lệ (mới -> cũ) cho 1 dòng xe cụ thể."""
    hang = request.GET.get('hang', '')
    ten  = request.GET.get('ten', '')
    nam_options = get_nam_options(hang, ten, NAM_HIEN_TAI)
    return JsonResponse({'nam_options': nam_options})
