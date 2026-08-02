from django import forms

from .models import DanhGiaXe, TinDangXe


class TinDangXeForm(forms.ModelForm):
    class Meta:
        model = TinDangXe
        fields = [
            'tieu_de', 'hang_xe', 'ten_xe', 'nam_san_xuat', 'km_da_di',
            'nhien_lieu', 'hop_so', 'tinh_trang', 'so_chu_so_huu',
            'xuat_xu', 'mau_xe', 'gia_rao', 'khu_vuc', 'so_dien_thoai',
            'mo_ta', 'hinh_anh', 'trang_thai',
        ]
        widgets = {
            'mo_ta': forms.Textarea(attrs={'rows': 5}),
            'hinh_anh': forms.ClearableFileInput(attrs={'accept': 'image/*'}),
        }

    def clean_gia_rao(self):
        value = self.cleaned_data['gia_rao']
        if value <= 0 or value > 100000:
            raise forms.ValidationError('Giá rao phải lớn hơn 0 và tính bằng triệu VNĐ.')
        return value

    def clean_km_da_di(self):
        value = self.cleaned_data['km_da_di']
        if value > 1_000_000:
            raise forms.ValidationError('Số kilomet không được vượt quá 1.000.000 km.')
        return value


class DanhGiaXeForm(forms.ModelForm):
    class Meta:
        model = DanhGiaXe
        fields = ['so_sao', 'noi_dung']
        widgets = {
            'so_sao': forms.Select(choices=[(value, f'{value} sao') for value in range(5, 0, -1)]),
            'noi_dung': forms.Textarea(attrs={'rows': 4, 'placeholder': 'Chia sẻ trải nghiệm của bạn về dòng xe này...'}),
        }

    def clean_noi_dung(self):
        value = self.cleaned_data['noi_dung'].strip()
        if len(value) < 10:
            raise forms.ValidationError('Đánh giá cần ít nhất 10 ký tự.')
        return value
