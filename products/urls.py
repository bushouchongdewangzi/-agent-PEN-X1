"""Products API 路由"""
from django.urls import path
from . import views

urlpatterns = [
    # 页面
    path("", views.index, name="index"),

    # 产品 CRUD API
    path("api/products/", views.product_list, name="product_list"),
    path("api/products/create/", views.product_create, name="product_create"),
    path("api/products/<int:pk>/", views.product_detail, name="product_detail"),
    path("api/products/<int:pk>/update/", views.product_update, name="product_update"),
    path("api/products/<int:pk>/delete/", views.product_delete, name="product_delete"),
    path("api/template/", views.product_template, name="product_template"),

    # 提示词 & Agent 自动分析
    path("api/products/<int:pk>/prompt/", views.generate_prompt, name="generate_prompt"),
    path("api/products/<int:pk>/run-analysis/", views.run_analysis, name="run_analysis"),
    path("api/products/<int:pk>/analysis-status/", views.analysis_status, name="analysis_status"),

    # 报告
    path("api/products/<int:pk>/report/", views.report_get, name="report_get"),
    path("api/products/<int:pk>/report/save/", views.report_save, name="report_save"),
    path("api/products/<int:pk>/report/docx/", views.report_docx, name="report_docx"),
]
