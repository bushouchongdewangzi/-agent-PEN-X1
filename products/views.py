"""产品分析视图 — Django View"""
import json
import subprocess
import uuid
import threading
from pathlib import Path

from django.conf import settings
from django.http import JsonResponse, FileResponse, HttpResponse
from django.shortcuts import render, get_object_or_404
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from .models import Product, Competitor, AnalysisReport
from .agent_runner import run_full_analysis


# ── 页面 ─────────────────────────────────────────

def index(request):
    """主页面"""
    return render(request, "products/index.html")


# ── 产品 CRUD API ────────────────────────────────

def product_list(request):
    """获取所有产品"""
    products = Product.objects.prefetch_related("competitors").all()
    return JsonResponse({
        "products": [
            {
                "id": p.id,
                "name": p.name,
                "product_type": p.product_type,
                "key_feature": p.key_feature,
                "tech_solution": p.tech_solution,
                "tech_details": p.tech_details,
                "target_market": p.target_market,
                "target_price": p.target_price,
                "bom_cost": p.bom_cost,
                "user_profile": p.user_profile,
                "notes": p.notes,
                "competitors": [c.name for c in p.competitors.all()],
                "has_report": hasattr(p, "report") and bool(p.report.content),
                "created_at": p.created_at.isoformat(),
            }
            for p in products
        ]
    })


@csrf_exempt
def product_create(request):
    """创建新产品"""
    data = json.loads(request.body)
    p = Product.objects.create(
        name=data.get("name", ""),
        product_type=data.get("product_type", "pen_light"),
        key_feature=data.get("key_feature", ""),
        tech_solution=data.get("tech_solution", ""),
        tech_details=data.get("tech_details", ""),
        target_market=data.get("target_market", "北美亚马逊"),
        target_price=data.get("target_price", ""),
        bom_cost=data.get("bom_cost", ""),
        user_profile=data.get("user_profile", ""),
        notes=data.get("notes", ""),
    )
    for i, c_name in enumerate(data.get("competitors", [])):
        if c_name.strip():
            Competitor.objects.create(product=p, name=c_name.strip(), order=i)
    return JsonResponse({"status": "ok", "id": p.id})


@csrf_exempt
def product_update(request, pk):
    """更新产品"""
    p = get_object_or_404(Product, pk=pk)
    data = json.loads(request.body)

    for field in ["name", "product_type", "key_feature", "tech_solution",
                   "tech_details", "target_market", "target_price",
                   "bom_cost", "user_profile", "notes"]:
        if field in data:
            setattr(p, field, data[field])
    p.save()

    if "competitors" in data:
        p.competitors.all().delete()
        for i, c_name in enumerate(data.get("competitors", [])):
            if c_name.strip():
                Competitor.objects.create(product=p, name=c_name.strip(), order=i)

    return JsonResponse({"status": "ok"})


@csrf_exempt
def product_delete(request, pk):
    """删除产品"""
    p = get_object_or_404(Product, pk=pk)
    p.delete()
    return JsonResponse({"status": "ok"})


def product_detail(request, pk):
    """获取单产品详情"""
    p = get_object_or_404(Product.objects.prefetch_related("competitors"), pk=pk)
    return JsonResponse({
        "id": p.id,
        "name": p.name,
        "product_type": p.product_type,
        "key_feature": p.key_feature,
        "tech_solution": p.tech_solution,
        "tech_details": p.tech_details,
        "target_market": p.target_market,
        "target_price": p.target_price,
        "bom_cost": p.bom_cost,
        "user_profile": p.user_profile,
        "notes": p.notes,
        "competitors": [c.name for c in p.competitors.all()],
    })


def product_template(request):
    """返回空白模板"""
    return JsonResponse({
        "name": "",
        "product_type": "pen_light",
        "key_feature": "",
        "tech_solution": "",
        "tech_details": "",
        "target_market": "北美亚马逊",
        "target_price": "",
        "bom_cost": "",
        "user_profile": "",
        "notes": "",
        "competitors": ["", "", "", ""],
    })


# ── 提示词生成 ────────────────────────────────────

def build_prompt(product: Product) -> str:
    """构造六阶段分析提示词"""
    comps = product.competitors.all()
    comp_list = "\n".join(f"- {c.name}" for c in comps) if comps else "- 待补充"

    return f"""你是一位资深的手电筒行业产品分析师，拥有15年消费电子硬件产品经验。
你需要为新产品做完整的六阶段市场分析。严格按照六阶段流水线执行。

## 产品信息

- **产品名**: {product.name}
- **产品类型**: {product.get_product_type_display()}
- **核心卖点**: {product.key_feature or '待定义'}
- **技术方案**: {product.tech_solution or '待定义'}
- **目标市场**: {product.target_market}
- **目标售价**: {product.target_price or '待定'}
- **BOM成本**: {product.bom_cost or '待定'}

### 竞品列表
{comp_list}

### 目标用户画像
{product.user_profile or '待补充'}

### 技术方案详情
{product.tech_details or '待补充'}

### 其他备注
{product.notes or '无'}

---

## 六阶段分析流水线

### 阶段一：市场全景扫描
用 WebSearch 搜索至少 5 次（北美EDC市场趋势、价格带、品牌格局等）

### 阶段二：竞品评论挖掘
对每款竞品从六个维度分析好评与差评：🔆亮度 🔋电池续航 🔧做工耐用 📏便携尺寸 💰性价比 🎮操作UI

### 阶段三：消费者痛点提炼
从差评中提炼 Top 10 消费者痛点，每个标注：类别(A/B/C/D)、可解决性、解决成本、PEN-X1差异化强度、竞品现状

### 阶段四：SWOT与机会矩阵
结合技术方案做 SWOT 分析（各5要素），构建差异化机会矩阵

### 阶段五：开发难点与解决方案
识别核心技术难点，每个给出量化分析 + 多方案对比 + 推荐方案 + 开发周期 + 预估成本

### 阶段六：综合报告
汇总为可执行的产品决策报告（执行摘要+定位+卖点翻译+定价验证+风险+上市策略+下一步行动）

---

请将完整分析报告写入 {settings.REPORTS_DIR / f'product-{product.id}.md'}，使用中文撰写，每个结论标出来源。"""


def generate_prompt(request, pk):
    """生成分析提示词并保存为文件"""
    p = get_object_or_404(Product, pk=pk)
    prompt = build_prompt(p)

    prompt_file = settings.REPORTS_DIR / f"product-{p.id}-prompt.md"
    prompt_file.parent.mkdir(parents=True, exist_ok=True)
    prompt_file.write_text(prompt, encoding="utf-8")

    return JsonResponse({
        "status": "ok",
        "prompt": prompt,
        "file": str(prompt_file),
    })


# ── Agent 自动分析 ─────────────────────────────────

# 存储运行中的分析任务状态
_running_tasks = {}  # {product_id: {"status": "running"|"done"|"error", "message": str, "result": str|None}}


def run_analysis(request, pk):
    """一键运行 Agent 分析（后台线程执行）"""
    p = get_object_or_404(Product.objects.prefetch_related("competitors"), pk=pk)

    # 检查是否已在运行
    if pk in _running_tasks and _running_tasks[pk]["status"] == "running":
        return JsonResponse({"status": "running", "message": "分析正在进行中，请等待..."})

    comps = [c.name for c in p.competitors.all()]

    # 标记为运行中
    _running_tasks[pk] = {"status": "running", "message": "正在调用 AI 分析引擎...", "result": None}

    # 后台线程执行分析
    def _run():
        try:
            def progress(msg):
                if pk in _running_tasks:
                    _running_tasks[pk]["message"] = msg

            result = run_full_analysis(
                product_name=p.name,
                product_type=p.get_product_type_display(),
                key_feature=p.key_feature,
                tech_solution=p.tech_solution,
                tech_details=p.tech_details,
                target_market=p.target_market,
                target_price=p.target_price,
                bom_cost=p.bom_cost,
                user_profile=p.user_profile,
                notes=p.notes,
                competitors=comps,
                progress_callback=progress,
            )

            # 保存报告
            report, _ = AnalysisReport.objects.get_or_create(product=p)
            report.content = result
            report.preview_text = result[:500] if result else ""
            report.save()

            # 同时写 md 文件
            report_file = settings.REPORTS_DIR / f"product-{p.id}.md"
            report_file.parent.mkdir(parents=True, exist_ok=True)
            report_file.write_text(result, encoding="utf-8")

            _running_tasks[pk] = {"status": "done", "message": "分析完成！", "result": result}
        except Exception as e:
            _running_tasks[pk] = {"status": "error", "message": str(e), "result": None}

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    return JsonResponse({"status": "running", "message": "分析已启动，请稍候..."})


def analysis_status(request, pk):
    """查询分析任务状态"""
    task = _running_tasks.get(pk)
    if not task:
        # 检查是否已有报告
        p = get_object_or_404(Product, pk=pk)
        try:
            if p.report and p.report.content:
                return JsonResponse({"status": "done", "message": "报告已存在"})
        except AnalysisReport.DoesNotExist:
            pass
        return JsonResponse({"status": "idle", "message": "未启动分析"})

    return JsonResponse({
        "status": task["status"],
        "message": task["message"],
    })


# ── 报告 CRUD ─────────────────────────────────────

def report_get(request, pk):
    """获取报告内容"""
    p = get_object_or_404(Product, pk=pk)
    try:
        report = p.report
    except AnalysisReport.DoesNotExist:
        return JsonResponse({"error": "报告尚未生成"}, status=404)
    return JsonResponse({"content": report.content or "", "product_id": pk})


@csrf_exempt
def report_save(request, pk):
    """保存报告"""
    p = get_object_or_404(Product, pk=pk)
    data = json.loads(request.body)
    content = data.get("content", "")

    report, _ = AnalysisReport.objects.get_or_create(product=p)
    report.content = content
    report.preview_text = content[:500] if content else ""
    report.save()

    # 同时写一份到 reports 文件夹
    report_file = settings.REPORTS_DIR / f"product-{p.id}.md"
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(content, encoding="utf-8")

    return JsonResponse({"status": "ok"})


def report_docx(request, pk):
    """导出 Word"""
    p = get_object_or_404(Product, pk=pk)
    report_file = settings.REPORTS_DIR / f"product-{p.id}.md"

    # 确保 md 文件存在
    if not report_file.exists():
        try:
            report = p.report
            if report.content:
                report_file.parent.mkdir(parents=True, exist_ok=True)
                report_file.write_text(report.content, encoding="utf-8")
        except AnalysisReport.DoesNotExist:
            pass

    if not report_file.exists():
        return JsonResponse({"error": "报告不存在"}, status=404)

    docx_file = settings.REPORTS_DIR / f"product-{p.id}.docx"
    try:
        subprocess.run(
            [settings.PANDOC_PATH, str(report_file), "-o", str(docx_file)],
            capture_output=True, text=True, timeout=30,
            shell=False,
        )
    except Exception as e:
        return JsonResponse({"error": f"Word 转换失败: {str(e)}"}, status=500)

    return FileResponse(
        open(docx_file, "rb"),
        as_attachment=True,
        filename=f"{p.name or 'product'}-analysis-report.docx",
        content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
