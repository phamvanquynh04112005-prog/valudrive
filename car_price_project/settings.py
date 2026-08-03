from pathlib import Path

# Xác định thư mục gốc để ghép các đường dẫn tài nguyên của dự án.
BASE_DIR = Path(__file__).resolve().parent.parent

# Thiết lập khóa bảo mật, chế độ chạy và danh sách máy chủ được chấp nhận.
SECRET_KEY = 'django-insecure-valudrive-2024-key-x9_^x-ap(%z2i^z%4yl'
DEBUG = True
ALLOWED_HOSTS = ['*']

# Đăng ký các ứng dụng Django mặc định và ứng dụng dự đoán giá xe.
INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'predictor',
]

# Khai báo chuỗi middleware xử lý bảo mật, phiên, xác thực và thông báo.
MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

# Chỉ định mô-đun URL gốc cho toàn dự án.
ROOT_URLCONF = 'car_price_project.urls'

# Cấu hình Django Templates và các biến ngữ cảnh dùng chung.
TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [BASE_DIR / 'templates'],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]

# Trỏ máy chủ WSGI đến callable triển khai của dự án.
WSGI_APPLICATION = 'car_price_project.wsgi.application'

# Lưu dữ liệu ứng dụng trong cơ sở dữ liệu SQLite tại thư mục gốc.
DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'db.sqlite3',
    }
}

# Áp dụng các bộ kiểm tra mật khẩu tiêu chuẩn của Django.
AUTH_PASSWORD_VALIDATORS = [
    {'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator'},
    {'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator'},
    {'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator'},
    {'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator'},
]

# Thiết lập ngôn ngữ tiếng Việt và múi giờ Việt Nam.
LANGUAGE_CODE = 'vi'
TIME_ZONE = 'Asia/Ho_Chi_Minh'
USE_I18N = True
USE_TZ = True

# Khai báo vị trí URL và thư mục chứa tài nguyên tĩnh cùng tệp người dùng tải lên.
STATIC_URL = '/static/'
STATICFILES_DIRS = [BASE_DIR / 'static']
MEDIA_URL = '/media/'
MEDIA_ROOT = BASE_DIR / 'media'
DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# Cấu hình các đích chuyển hướng cho quy trình đăng nhập và đăng xuất.
LOGIN_URL = 'login'
LOGIN_REDIRECT_URL = 'index'
LOGOUT_REDIRECT_URL = 'index'
