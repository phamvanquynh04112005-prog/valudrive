"""
ASGI config for car_price_project project.

It exposes the ASGI callable as a module-level variable named ``application``.

For more information on this file, see
https://docs.djangoproject.com/en/6.0/howto/deployment/asgi/
"""

import os

from django.core.asgi import get_asgi_application

# Chỉ định mô-đun cấu hình trước khi tạo ứng dụng ASGI.
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'car_price_project.settings')

# Tạo callable ASGI để máy chủ bất đồng bộ phục vụ dự án.
application = get_asgi_application()
