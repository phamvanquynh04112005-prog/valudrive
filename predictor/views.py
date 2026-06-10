import os, json
import joblib
import numpy as np
import pandas as pd
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.http import require_POST
from django.db.models import Count, Avg, Min, Max
from .models import LichSuDuDoan

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    model    = joblib.load(os.path.join(BASE_DIR, 'car_model.pkl'))
    encoders = joblib.load(os.path.join(BASE_DIR, 'encoders.pkl'))
    MODEL_LOADED = True
    with open(os.path.join(BASE_DIR, 'model_metrics.json')) as f:
        MODEL_METRICS = json.load(f)
except:
    MODEL_LOADED = False
    MODEL_METRICS = {'r2': 0, 'mae': 0, 'mape': 0, 'n_samples': 0}

HANG_XE_DATA = {
    "Toyota":        ["Camry","Corolla","Vios","Fortuner","Innova","Yaris","Rush","Hilux"],
    "Honda":         ["City","Civic","CR-V","HR-V","Accord","Jazz","BR-V"],
    "Hyundai":       ["Accent","Elantra","Tucson","Santa Fe","i10","Creta","Kona","Grand i10"],
    "Kia":           ["Morning","Soluto","Cerato","Seltos","Sportage","Carnival","K3"],
    "Mazda":         ["Mazda2","Mazda3","Mazda6","CX-5","CX-8","CX-3","BT-50"],
    "Ford":          ["EcoSport","Escape","Explorer","Ranger","Everest","Transit","Focus"],
    "Mitsubishi":    ["Xpander","Outlander","Pajero Sport","Attrage","Eclipse Cross","Triton"],
    "VinFast":       ["Fadil","Lux A2.0","Lux SA2.0","VF5","VF6","VF7","VF8"],
    "Mercedes-Benz": ["C200","C300","E200","E300","GLC 200","GLC 300","A200"],
    "BMW":           ["320i","330i","520i","530i","X3","X5","118i"],
}

GIA_GOC = {
    "Toyota":        {"Camry":900,"Corolla":550,"Vios":450,"Fortuner":1050,"Innova":750,"Yaris":450,"Rush":650,"Hilux":750},
    "Honda":         {"City":500,"Civic":700,"CR-V":900,"HR-V":650,"Accord":1200,"Jazz":450,"BR-V":550},
    "Hyundai":       {"Accent":400,"Elantra":550,"Tucson":750,"Santa Fe":1050,"i10":350,"Creta":550,"Kona":600,"Grand i10":320},
    "Kia":           {"Morning":350,"Soluto":400,"Cerato":550,"Seltos":650,"Sportage":800,"Carnival":1100,"K3":520},
    "Mazda":         {"Mazda2":500,"Mazda3":650,"Mazda6":850,"CX-5":850,"CX-8":1100,"CX-3":550,"BT-50":650},
    "Ford":          {"EcoSport":500,"Escape":700,"Explorer":1600,"Ranger":650,"Everest":1100,"Transit":800,"Focus":550},
    "Mitsubishi":    {"Xpander":600,"Outlander":850,"Pajero Sport":1000,"Attrage":375,"Eclipse Cross":750,"Triton":600},
    "VinFast":       {"Fadil":299,"Lux A2.0":900,"Lux SA2.0":1100,"VF5":458,"VF6":675,"VF7":850,"VF8":1056},
    "Mercedes-Benz": {"C200":1500,"C300":1900,"E200":2100,"E300":2500,"GLC 200":1900,"GLC 300":2200,"A200":1400},
    "BMW":           {"320i":1800,"330i":2100,"520i":2300,"530i":2700,"X3":2150,"X5":3200,"118i":1400},
}

def encode(col, val):
    le = encoders[col]
    if val in le.classes_:
        return int(le.transform([val])[0])
    return 0

def do_predict(hang_xe, ten_xe, nam_san_xuat, km_da_di, nhien_lieu,
               hop_so, tinh_trang, so_chu, xuat_xu, mau_xe):
    gia_goc = float(GIA_GOC.get(hang_xe, {}).get(ten_xe, 500))
    features = np.array([[
        encode('hang_xe', hang_xe), encode('ten_xe', ten_xe),
        nam_san_xuat, km_da_di,
        encode('nhien_lieu', nhien_lieu), encode('hop_so', hop_so),
        encode('tinh_trang', tinh_trang), so_chu,
        encode('xuat_xu', xuat_xu), encode('mau_xe', mau_xe), gia_goc,
    ]])
    gia_du_doan = round(float(model.predict(features)[0]), 2)

    # Độ tin cậy: dùng std của cây trong forest
    tree_preds = np.array([t.predict(features)[0] for t in model.estimators_])
    std = np.std(tree_preds)
    cv = std / (gia_du_doan + 1e-6)
    do_tin_cay = round(max(0, min(100, (1 - cv * 2) * 100)), 1)

    return gia_du_doan, gia_goc, do_tin_cay

# ─── Views ────────────────────────────────────────────────────────────────────

def index(request):
    lich_su = LichSuDuDoan.objects.all()[:6]
    tong_du_doan = LichSuDuDoan.objects.count()
    context = {
        'hang_xe_list': list(HANG_XE_DATA.keys()),
        'hang_xe_data': json.dumps(HANG_XE_DATA),
        'gia_goc_data': json.dumps(GIA_GOC),
        'model_loaded': MODEL_LOADED,
        'model_metrics': MODEL_METRICS,
        'lich_su': lich_su,
        'tong_du_doan': tong_du_doan,
    }
    return render(request, 'predictor/index.html', context)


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
        if nam_san_xuat < 1990 or nam_san_xuat > 2025:
            return JsonResponse({'error': 'Năm sản xuất không hợp lệ (1990-2025)'}, status=400)
        if km_da_di < 0 or km_da_di > 1000000:
            return JsonResponse({'error': 'Số km không hợp lệ'}, status=400)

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
            hang  = request.POST.get(prefix+'hang_xe','')
            ten   = request.POST.get(prefix+'ten_xe','')
            nam   = int(request.POST.get(prefix+'nam_san_xuat', 2020))
            km    = int(request.POST.get(prefix+'km_da_di', 50000))
            nl    = request.POST.get(prefix+'nhien_lieu','Xăng')
            hs    = request.POST.get(prefix+'hop_so','Tự động')
            tt    = request.POST.get(prefix+'tinh_trang','Tốt')
            chu   = int(request.POST.get(prefix+'so_chu_so_huu', 1))
            xx    = request.POST.get(prefix+'xuat_xu','Nhập khẩu')
            mau   = request.POST.get(prefix+'mau_xe','Trắng')

            gia, goc, tin_cay = do_predict(hang, ten, nam, km, nl, hs, tt, chu, xx, mau)
            results.append({
                'hang_xe': hang, 'ten_xe': ten,
                'nam_san_xuat': nam, 'km_da_di': km,
                'gia_du_doan': gia, 'gia_goc': goc,
                'do_tin_cay': tin_cay,
                'ty_le_khau_hao': round((goc-gia)/goc*100, 1),
                'gia_min': round(gia*0.95,1), 'gia_max': round(gia*1.05,1),
            })
        except Exception as e:
            return JsonResponse({'error': f'{prefix}: {str(e)}'}, status=400)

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


def history_view(request):
    lich_su = LichSuDuDoan.objects.all()[:50]
    return render(request, 'predictor/history.html', {'lich_su': lich_su})


def about_view(request):
    return render(request, 'predictor/about.html', {'model_metrics': MODEL_METRICS})


def get_models(request):
    hang = request.GET.get('hang', '')
    models_list = HANG_XE_DATA.get(hang, [])
    gia_goc_map = GIA_GOC.get(hang, {})
    return JsonResponse({'models': models_list, 'gia_goc': gia_goc_map})
