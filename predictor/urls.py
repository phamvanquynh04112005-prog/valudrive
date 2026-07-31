from django.urls import path
from . import views

urlpatterns = [
    path('',              views.index,         name='index'),
    path('login/',        views.login_view,    name='login'),
    path('register/',     views.register_view, name='register'),
    path('logout/',       views.logout_view,   name='logout'),
    path('predict/',      views.predict_view,  name='predict'),
    path('compare/',      views.compare_view,  name='compare'),
    path('compare-api/',  views.compare_api,   name='compare_api'),
    path('statistics/',   views.statistics_view, name='statistics'),
    path('history/',      views.history_view,  name='history'),
    path('model-visualization/', views.model_visualization_view, name='model_visualization'),
    path('model-visualization/data/', views.model_visualization_data, name='model_visualization_data'),
    path('get-models/',   views.get_models,    name='get_models'),
    path('get-nam-sx/',   views.get_nam_sx,    name='get_nam_sx'),
]
