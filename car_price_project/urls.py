from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static

# Tùy biến nhãn hiển thị của trang quản trị ValuDrive.
admin.site.site_header = "ValuDrive AI - Quản trị"
admin.site.site_title = "ValuDrive Admin"
admin.site.index_title = "Bảng điều khiển"

# Ánh xạ trang quản trị và toàn bộ URL nghiệp vụ của ứng dụng predictor.
urlpatterns = [
    path('admin/', admin.site.urls),
    path('', include('predictor.urls')),
]

# Phục vụ tệp media trực tiếp khi dự án chạy ở chế độ phát triển.
if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
