from django.urls import path
from . import views

app_name = 'predictions'

urlpatterns = [
    # ── Page URLs ────────────────────────────────────────
    path('', views.dashboard, name='dashboard'),
    path('stock/<str:symbol>/', views.stock_detail, name='stock_detail'),
    path('compare/', views.compare, name='compare'),
    path('history/', views.history, name='history'),
    path('about/', views.about, name='about'),

    # ── Original API URLs (Web) ──────────────────────────
    path('api/predict/<str:symbol>/', views.api_predict, name='api_predict'),
    path('api/predict-all/', views.api_predict_all, name='api_predict_all'),
    path('api/stock/<str:symbol>/', views.api_stock_data, name='api_stock_data'),
    path('api/refresh/<str:symbol>/', views.api_refresh, name='api_refresh'),
    path('api/live-prices/', views.get_live_prices, name='api_live_prices'),
    path('api/predict-status/', views.api_predict_status, name='api_predict_status'),

    # ── Flutter: Auth ────────────────────────────────────
    path('api/flutter/login/', views.api_flutter_login, name='api_flutter_login'),
    path('api/flutter/register/', views.api_flutter_register, name='api_flutter_register'),

    # ── Flutter: Data ────────────────────────────────────
    path('api/flutter/dashboard/', views.api_flutter_dashboard, name='api_flutter_dashboard'),
    path('api/flutter/stock/<str:symbol>/', views.api_flutter_stock_detail, name='api_flutter_stock_detail'),
    path('api/flutter/live-prices/', views.get_live_prices, name='api_flutter_live_prices'),
    path('api/flutter/history/', views.api_flutter_history, name='api_flutter_history'),

    # ── Flutter: Predictions (NEW — separate endpoints) ──
    path('api/flutter/refresh/<str:symbol>/', views.api_flutter_refresh, name='api_flutter_refresh'),
    path('api/flutter/predict/<str:symbol>/', views.api_flutter_predict, name='api_flutter_predict'),
    path('api/flutter/predict-all/', views.api_flutter_predict_all, name='api_flutter_predict_all'),
    path('api/flutter/predict-status/', views.api_flutter_predict_status, name='api_flutter_predict_status'),

    # ── Flutter: Profile ─────────────────────────────────
    path('api/flutter/profile/', views.api_flutter_profile, name='api_flutter_profile'),
    path('api/flutter/change-password/', views.api_flutter_change_password, name='api_flutter_change_password'),
    path('api/flutter/request-deletion/', views.api_flutter_request_deletion, name='api_flutter_request_deletion'),
    path('api/flutter/dismiss-rejection/', views.api_flutter_dismiss_rejection, name='api_flutter_dismiss_rejection'),

    # ── Flutter: Admin ───────────────────────────────────
    path('api/flutter/admin/dashboard/', views.api_flutter_admin_dashboard, name='api_flutter_admin_dashboard'),
    path('api/flutter/admin/logs/', views.api_flutter_admin_system_logs, name='api_flutter_admin_logs'),
    path('api/flutter/admin/user/create/', views.api_flutter_admin_create_user, name='api_flutter_admin_create_user'),
    path('api/flutter/admin/user/<int:user_id>/delete/', views.api_flutter_admin_delete_user, name='api_flutter_admin_delete_user'),
    path('api/flutter/admin/user/<int:user_id>/role/', views.api_flutter_admin_update_role, name='api_flutter_admin_update_role'),
    path('api/flutter/admin/user/<int:user_id>/update/', views.api_flutter_admin_update_user, name='api_flutter_admin_update_user'),
    path('api/flutter/admin/user/<int:user_id>/password/', views.api_flutter_admin_user_password, name='api_flutter_admin_user_password'),
    path('api/flutter/admin/deletion/<int:request_id>/approve/', views.api_flutter_admin_approve_deletion, name='api_flutter_admin_approve_deletion'),
    path('api/flutter/admin/deletion/<int:request_id>/reject/', views.api_flutter_admin_reject_deletion, name='api_flutter_admin_reject_deletion'),
    path('api/flutter/admin/toggle-stock/<str:symbol>/', views.api_flutter_admin_toggle_stock, name='api_flutter_admin_toggle_stock'),
    path('api/flutter/admin/clear-predictions/<str:symbol>/', views.api_flutter_admin_clear_predictions, name='api_flutter_admin_clear_predictions'),
    path('api/flutter/admin/generate-token/', views.api_flutter_admin_generate_token, name='api_flutter_admin_generate_token'),
]