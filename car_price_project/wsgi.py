"""
WSGI config for car_price_project project.

It exposes the WSGI callable as a module-level variable named ``application``.

For more information on this file, see
https://docs.djangoproject.com/en/6.0/howto/deployment/wsgi/
"""

import os

from django.core.wsgi import get_wsgi_application

# Chỉ định mô-đun cấu hình trước khi tạo ứng dụng WSGI.
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'car_price_project.settings')

# Tạo callable WSGI để máy chủ web phục vụ dự án.
application = get_wsgi_application()
