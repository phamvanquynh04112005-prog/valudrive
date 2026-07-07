import os, json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.shortcuts import redirect, render
from django.http import JsonResponse
from django.views.decorators.http import require_POST
from django.db.models import Count, Avg, Min, Max
from .models import LichSuDuDoan
from .nam_ra_mat import NAM_RA_MAT, get_nam_options

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NAM_HIEN_TAI = datetime.now().year

try:
    model    = joblib.load(os.path.join(BASE_DIR, 'car_model.pkl'))
    encoders = joblib.load(os.path.join(BASE_DIR, 'encoders.pkl'))
    MODEL_LOADED = True
    with open(os.path.join(BASE_DIR, 'model_metrics.json')) as f:
        MODEL_METRICS = json.load(f)
except:
    MODEL_LOADED = False
    MODEL_METRICS = {'r2': 0, 'mae': 0, 'mape': 0, 'n_samples': 0}

# Model mới (v2) có thêm 2 feature: tuoi_xe, km_per_year.
# Kiểm tra xem model hiện tại có cần 2 feature này không, để tương thích
# với cả model cũ (11 features) và model mới (13 features).
MODEL_N_FEATURES = getattr(model, 'n_features_in_', 11) if MODEL_LOADED else 11
MODEL_HAS_EXTRA_FEATURES = MODEL_N_FEATURES >= 13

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
    df = pd.read_csv(os.path.join(BASE_DIR, 'cars_dataset.csv'), encoding='utf-8-sig')
    try:
        vietnam_df = pd.read_csv(os.path.join(BASE_DIR, 'car_price_vietnam.csv'), encoding='utf-8-sig')
        df = pd.concat([df, vietnam_df], ignore_index=True, sort=False)
    except FileNotFoundError:
        vietnam_df = None

    df = df.dropna(subset=['hang_xe', 'ten_xe', 'nam_san_xuat', 'gia_goc_trieu_vnd'])
    df['hang_xe'] = df['hang_xe'].astype(str).str.strip()
    df['ten_xe'] = df['ten_xe'].astype(str).str.strip()
    df['nam_san_xuat'] = pd.to_numeric(df['nam_san_xuat'], errors='coerce')
    df['gia_goc_trieu_vnd'] = pd.to_numeric(df['gia_goc_trieu_vnd'], errors='coerce')
    df = df.dropna(subset=['nam_san_xuat', 'gia_goc_trieu_vnd'])

    hang_xe_data = {
        hang: sorted(group['ten_xe'].unique().tolist())
        for hang, group in df.groupby('hang_xe', sort=True)
    }

    gia_goc = {
        hang: {
            ten: float(round(value, 2))
            for ten, value in group.groupby('ten_xe')['gia_goc_trieu_vnd'].median().items()
        }
        for hang, group in df.groupby('hang_xe', sort=True)
    }

    car_specs_data = {}
    for (hang, ten), group in df.groupby(['hang_xe', 'ten_xe'], sort=True):
        spec = {}
        for col in ['nhien_lieu', 'hop_so']:
            values = group[col].dropna().astype(str).str.strip()
            spec[col] = values.value_counts().index.tolist()
        if is_electric_model(ten):
            spec['nhien_lieu'] = ['Điện']
            if 'Tự động' in spec.get('hop_so', []):
                spec['hop_so'] = ['Tự động']
        car_specs_data.setdefault(hang, {})[ten] = spec

    nam_sx_data = {}
    for (hang, ten), nam_min in df.groupby(['hang_xe', 'ten_xe'])['nam_san_xuat'].min().items():
        nam_bat_dau = int(NAM_RA_MAT.get(hang, {}).get(ten, nam_min))
        # Nếu dữ liệu thực tế cho thấy dòng xe chỉ xuất hiện muộn hơn so với năm khởi tạo cũ,
        # ưu tiên năm dữ liệu để không cho phép chọn các năm quá cũ.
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
               hop_so, tinh_trang, so_chu, xuat_xu, mau_xe):
    gia_goc = float(GIA_GOC.get(hang_xe, {}).get(ten_xe, 500))

    base_features = [
        encode('hang_xe', hang_xe), encode('ten_xe', ten_xe),
        nam_san_xuat, km_da_di,
        encode('nhien_lieu', nhien_lieu), encode('hop_so', hop_so),
        encode('tinh_trang', tinh_trang), so_chu,
        encode('xuat_xu', xuat_xu), encode('mau_xe', mau_xe), gia_goc,
    ]

    if MODEL_HAS_EXTRA_FEATURES:
        tuoi_xe = max(NAM_HIEN_TAI - nam_san_xuat, 0)
        km_per_year = km_da_di / (tuoi_xe + 1)
        base_features += [tuoi_xe, km_per_year]

    features = np.array([base_features])
    gia_du_doan = round(float(model.predict(features)[0]), 2)

    # Độ tin cậy: dùng std của cây trong forest
    tree_preds = np.array([t.predict(features)[0] for t in model.estimators_])
    std = np.std(tree_preds)
    cv = std / (gia_du_doan + 1e-6)
    do_tin_cay = round(max(0, min(100, (1 - cv * 2) * 100)), 1)

    return gia_du_doan, gia_goc, do_tin_cay


def normalize_car_specs(hang_xe, ten_xe, nhien_lieu, hop_so):
    spec = CAR_SPECS_DATA.get(hang_xe, {}).get(ten_xe, {})
    fuel_options = spec.get('nhien_lieu') or []
    transmission_options = spec.get('hop_so') or []

    if fuel_options and nhien_lieu not in fuel_options:
        nhien_lieu = fuel_options[0]
    if transmission_options and hop_so not in transmission_options:
        hop_so = transmission_options[0]

    return nhien_lieu, hop_so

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
            results.append({
                'hang_xe': hang, 'ten_xe': ten,
                'nam_san_xuat': nam, 'km_da_di': km,
                'gia_du_doan': gia, 'gia_goc': goc,
                'do_tin_cay': tin_cay,
                'ty_le_khau_hao': round((goc-gia)/goc*100, 1),
                'gia_min': round(gia*0.95,1), 'gia_max': round(gia*1.05,1),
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


def about_view(request):
    return render(request, 'predictor/about.html', {'model_metrics': MODEL_METRICS})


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
