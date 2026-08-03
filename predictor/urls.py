from django.urls import path
from . import views

# Ánh xạ trang giao diện và các API của ứng dụng đến hàm xử lý tương ứng.
urlpatterns = [
    path('',              views.index,         name='index'),
    path('login/',        views.login_view,    name='login'),
    path('register/',     views.register_view, name='register'),
    path('logout/',       views.logout_view,   name='logout'),
    path('account/',      views.account_view,  name='account'),
    path('marketplace/',  views.marketplace_view, name='marketplace'),
    path('marketplace/dang-ban/', views.listing_create_view, name='listing_create'),
    path('marketplace/goi-y-gia/', views.listing_ai_suggestion, name='listing_ai_suggestion'),
    path('marketplace/<int:listing_id>/', views.listing_detail_view, name='listing_detail'),
    path('marketplace/<int:listing_id>/sua/', views.listing_edit_view, name='listing_edit'),
    path('marketplace/<int:listing_id>/xoa/', views.listing_delete_view, name='listing_delete'),
    path('marketplace/<int:listing_id>/danh-gia/', views.review_create_view, name='review_create'),
    path('predict/',      views.predict_view,  name='predict'),
    path('tco-estimate/', views.tco_estimate_view, name='tco_estimate'),
    path('compare/',      views.compare_view,  name='compare'),
    path('compare-api/',  views.compare_api,   name='compare_api'),
    path('statistics/',   views.statistics_view, name='statistics'),
    path('history/',      views.history_view,  name='history'),
    path('model-visualization/', views.model_visualization_view, name='model_visualization'),
    path('model-visualization/data/', views.model_visualization_data, name='model_visualization_data'),
    path('get-models/',   views.get_models,    name='get_models'),
    path('get-nam-sx/',   views.get_nam_sx,    name='get_nam_sx'),
]
