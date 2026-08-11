"""产品数据模型"""
from django.db import models


class Product(models.Model):
    """产品信息"""

    class ProductType(models.TextChoices):
        PEN_LIGHT = "pen_light", "笔式手电筒"
        EDC = "edc", "EDC手电筒"
        TACTICAL = "tactical", "战术手电筒"
        HEADLAMP = "headlamp", "头灯"
        KEYCHAIN = "keychain", "钥匙扣灯"
        OTHER = "other", "其他"

    name = models.CharField("产品名称", max_length=200)
    product_type = models.CharField("产品类型", max_length=32, choices=ProductType.choices, default=ProductType.PEN_LIGHT)
    key_feature = models.CharField("核心卖点", max_length=500, blank=True, help_text="一句话描述核心差异化卖点")
    tech_solution = models.CharField("技术方案", max_length=500, blank=True, help_text="例: BOOST升压驱动+电池识别+机械补偿")
    tech_details = models.TextField("技术详情", blank=True)
    target_market = models.CharField("目标市场", max_length=200, default="北美亚马逊")
    target_price = models.CharField("目标售价", max_length=100, blank=True, help_text="例: $34.95")
    bom_cost = models.CharField("BOM成本", max_length=100, blank=True, help_text="例: 不含电池 ¥48.6")
    user_profile = models.TextField("目标用户画像", blank=True)
    notes = models.TextField("备注", blank=True)
    created_at = models.DateTimeField("创建时间", auto_now_add=True)
    updated_at = models.DateTimeField("更新时间", auto_now=True)

    class Meta:
        verbose_name = "产品"
        verbose_name_plural = "产品"
        ordering = ["-updated_at"]

    def __str__(self):
        return self.name or "未命名产品"


class Competitor(models.Model):
    """竞品信息"""
    product = models.ForeignKey(Product, on_delete=models.CASCADE, related_name="competitors")
    name = models.CharField("竞品名称", max_length=300)
    order = models.PositiveSmallIntegerField("排序", default=0)

    class Meta:
        verbose_name = "竞品"
        verbose_name_plural = "竞品"
        ordering = ["order"]

    def __str__(self):
        return self.name


class AnalysisReport(models.Model):
    """分析报告"""
    product = models.OneToOneField(Product, on_delete=models.CASCADE, related_name="report")
    content = models.TextField("报告内容 (Markdown)", blank=True)
    preview_text = models.TextField("摘要预览", blank=True)
    created_at = models.DateTimeField("创建时间", auto_now_add=True)
    updated_at = models.DateTimeField("更新时间", auto_now=True)

    class Meta:
        verbose_name = "分析报告"
        verbose_name_plural = "分析报告"

    def __str__(self):
        return f"{self.product.name} - 分析报告"
