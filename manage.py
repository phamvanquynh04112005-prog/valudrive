#!/usr/bin/env python
"""Django's command-line utility for administrative tasks."""
import os
import sys


# Khởi chạy tiện ích dòng lệnh của Django với cấu hình dự án hiện tại.
def main():
    """Run administrative tasks."""
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'car_price_project.settings')
    # Nạp bộ thực thi lệnh và báo lỗi rõ ràng khi môi trường thiếu Django.
    try:
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        raise ImportError(
            "Couldn't import Django. Are you sure it's installed and "
            "available on your PYTHONPATH environment variable? Did you "
            "forget to activate a virtual environment?"
        ) from exc
    execute_from_command_line(sys.argv)


# Chỉ gọi hàm chính khi tệp được chạy trực tiếp.
if __name__ == '__main__':
    main()
