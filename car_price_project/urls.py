from django.contrib import admin
from django.urls import path, include

admin.site.site_header = "ValuDrive AI - Quản trị"
admin.site.site_title = "ValuDrive Admin"
admin.site.index_title = "Bảng điều khiển"

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', include('predictor.urls')),
]
