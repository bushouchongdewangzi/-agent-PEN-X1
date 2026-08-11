"""Django Admin 注册"""
from django.contrib import admin
from .models import Product, Competitor, AnalysisReport


class CompetitorInline(admin.TabularInline):
    model = Competitor
    extra = 1


@admin.register(Product)
class ProductAdmin(admin.ModelAdmin):
    list_display = ["name", "product_type", "target_market", "target_price", "created_at"]
    search_fields = ["name", "key_feature"]
    inlines = [CompetitorInline]


@admin.register(AnalysisReport)
class AnalysisReportAdmin(admin.ModelAdmin):
    list_display = ["product", "updated_at"]
