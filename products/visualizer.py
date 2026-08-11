"""
可视化引擎 — 雷达图 + 瀑布图 + 柱状图 + 情感曲线

使用 Matplotlib，生成 base64 PNG 嵌入报告
"""
import io
import base64
import matplotlib
matplotlib.use('Agg')  # 非 GUI 后端
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.ticker as mticker
import numpy as np
from typing import List, Dict, Optional


# ── 中文字体配置 ─────────────────────────────────────

def _find_cjk_font():
    """查找系统可用的 CJK 字体"""
    fonts = [f.name for f in fm.fontManager.ttflist]
    # Windows 优先
    for name in ['Microsoft YaHei', 'SimHei', 'SimSun', 'KaiTi', 'FangSong',
                 'Noto Sans CJK SC', 'Source Han Sans SC', 'WenQuanYi Micro Hei',
                 'WenQuanYi Zen Hei', 'Noto Sans SC']:
        if name in fonts:
            return name
    # macOS
    for name in ['PingFang SC', 'Heiti SC', 'STHeiti', 'Songti SC']:
        if name in fonts:
            return name
    return None

_CJK_FONT = _find_cjk_font()

# ── 样式配置 ─────────────────────────────────────────

plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'figure.facecolor': '#1a1a2e',
    'axes.facecolor': '#1a1a2e',
    'axes.edgecolor': '#444',
    'axes.labelcolor': '#ccc',
    'text.color': '#ccc',
    'xtick.color': '#999',
    'ytick.color': '#999',
    'grid.color': '#333',
    'grid.alpha': 0.5,
    'legend.facecolor': '#1a1a2e',
    'legend.edgecolor': '#444',
    'legend.labelcolor': '#ccc',
    'savefig.dpi': 120,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})

if _CJK_FONT:
    plt.rcParams['font.family'] = _CJK_FONT
    # 避免 minus sign 问题
    plt.rcParams['axes.unicode_minus'] = False

COLORS = ['#00d4ff', '#ff6b6b', '#ffd93d', '#6bcb77', '#4d96ff',
          '#ff922b', '#cc5de8', '#20c997', '#ff6b9d', '#5c7cfa']

DARK_BG = '#1a1a2e'


def _fig_to_b64(fig) -> str:
    """Matplotlib figure → base64 PNG"""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=DARK_BG)
    plt.close(fig)
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"


# ── 雷达图 ───────────────────────────────────────────

def radar_chart(product_name: str, dimensions: List[str], scores: List[float],
                competitor_scores: List[Dict[str, List[float]]] = None,
                max_score: float = 10.0) -> Optional[str]:
    """
    竞品六维雷达图

    product_name: "PEN-X1"
    dimensions: ["亮度", "续航", "做工", "便携", "性价比", "操作UI"]
    scores: [8, 7, 6, 9, 7, 8]  # 0-10
    competitor_scores: [
        {"name": "ThruNite Archer", "scores": [7, 6, 7, 7, 8, 6]},
        ...
    ]
    """
    if not dimensions or not scores:
        return None

    N = len(dimensions)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # 闭合

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax.set_facecolor(DARK_BG)

    # 网格
    ax.set_rgrids(np.linspace(0, max_score, 5), color='#555', alpha=0.5)
    ax.set_thetagrids(np.degrees(angles[:-1]), dimensions, color='#ccc', fontsize=11)

    # 竞品
    if competitor_scores:
        for i, comp in enumerate(competitor_scores):
            vals = comp['scores'] + comp['scores'][:1]
            color = COLORS[(i + 1) % len(COLORS)]
            ax.fill(angles, vals, alpha=0.05, color=color)
            ax.plot(angles, vals, 'o--', linewidth=1.5, color=color,
                    label=comp['name'], markersize=4)

    # PEN-X1（最上层）
    product_vals = scores + scores[:1]
    ax.fill(angles, product_vals, alpha=0.25, color=COLORS[0])
    ax.plot(angles, product_vals, 'o-', linewidth=2.5, color=COLORS[0],
            label=product_name, markersize=6)

    ax.set_ylim(0, max_score)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
    ax.set_title(f'{product_name} vs 竞品 — 六维雷达图', color='#fff', pad=25, fontsize=14)

    return _fig_to_b64(fig)


# ── 瀑布图 ───────────────────────────────────────────

def waterfall_chart(steps: List[Dict], title: str = "净利润瀑布图") -> Optional[str]:
    """
    瀑布图：售价 → 各项成本 → 净利润

    steps: [{"label": "售价", "value": 34.95}, {"label": "BOM", "value": -6.70}, ...]
    """
    if not steps:
        return None

    labels = [s['label'] for s in steps]
    values = [s['value'] for s in steps]

    fig, ax = plt.subplots(figsize=(10, 5))

    # 计算累积值
    bottoms = []
    running = 0
    for v in values[:-1]:
        if v > 0:
            bottoms.append(running)
            running += v
        else:
            bottoms.append(running + v)
            running += v
    bottoms.append(0)  # 最后一个是净利，从 0 开始

    colors_bar = []
    for v in values:
        if v > 0:
            colors_bar.append(COLORS[0])  # 收入 = 蓝
        elif v < 0:
            colors_bar.append(COLORS[1])  # 成本 = 红
        else:
            colors_bar.append(COLORS[3])  # 结果 = 绿

    # 如果最后一项是结果，特殊颜色
    if values[-1] > 0:
        colors_bar[-1] = '#6bcb77'  # 绿色 = 赚钱
    elif values[-1] < 0:
        colors_bar[-1] = '#ff6b6b'  # 红色 = 亏钱

    bars = ax.bar(labels, values, bottom=bottoms, color=colors_bar, edgecolor='#333', linewidth=0.5)

    # 数值标注
    for bar, val in zip(bars, values):
        height = bar.get_height()
        y_pos = bar.get_y() + height / 2
        if val > 0:
            label_y = bar.get_y() + height + 0.3
        else:
            label_y = bar.get_y() - 0.5
        ax.text(bar.get_x() + bar.get_width() / 2, label_y,
                f'${val:+.2f}', ha='center', va='bottom', fontsize=9, color='#ccc')

    ax.set_title(title, color='#fff', fontsize=14, pad=15)
    ax.set_ylabel('USD', color='#ccc')
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('$%.0f'))
    ax.grid(axis='y', alpha=0.3, color='#555')
    ax.set_axisbelow(True)
    ax.axhline(y=0, color='#888', linewidth=0.8)

    return _fig_to_b64(fig)


# ── 价格对比柱状图 ───────────────────────────────────

def price_comparison_chart(price_data: List[Dict], title: str = "多档售价利润对比") -> Optional[str]:
    """
    价格对比分组柱状图

    price_data: [{"selling_price_usd": 29.9, "net_profit_usd": 3.5, "net_margin_pct": 11.7}, ...]
    """
    if not price_data:
        return None

    prices = [f"${p['selling_price_usd']}" for p in price_data]
    profits = [p['net_profit_usd'] for p in price_data]
    margins = [p['net_margin_pct'] for p in price_data]

    fig, ax1 = plt.subplots(figsize=(8, 4))

    x = np.arange(len(prices))
    width = 0.35

    bars = ax1.bar(x, profits, width, color=COLORS[0], alpha=0.8, edgecolor='#333',
                   label='净利润 (USD)')
    ax1.set_ylabel('净利润 (USD)', color=COLORS[0])
    ax1.tick_params(axis='y', labelcolor=COLORS[0])
    ax1.set_xticks(x)
    ax1.set_xticklabels(prices, color='#ccc')
    ax1.axhline(y=0, color='#888', linewidth=0.8)

    # 利润值标注
    for bar, val in zip(bars, profits):
        y_pos = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, y_pos + (0.15 if val >= 0 else -0.3),
                f'${val:.2f}', ha='center', fontsize=9, color='#fff')

    # 右轴：净利率
    ax2 = ax1.twinx()
    ax2.plot(x, margins, 'o-', color=COLORS[2], linewidth=2, markersize=6, label='净利率 (%)')
    ax2.set_ylabel('净利率 (%)', color=COLORS[2])
    ax2.tick_params(axis='y', labelcolor=COLORS[2])
    for i, m in enumerate(margins):
        ax2.annotate(f'{m}%', (i, m), textcoords="offset points", xytext=(0, 10),
                     ha='center', fontsize=9, color=COLORS[2])

    ax1.grid(axis='y', alpha=0.3, color='#555')
    ax1.set_title(title, color='#fff', fontsize=13, pad=15)

    # 合并图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=9)

    return _fig_to_b64(fig)


# ── 退货率敏感性曲线 ─────────────────────────────────

def return_sensitivity_chart(sensitivity_data: List[Dict],
                             title: str = "退货率 vs 净利润") -> Optional[str]:
    """退货率敏感性折线图"""
    if not sensitivity_data:
        return None

    rates = [r['return_rate_pct'] for r in sensitivity_data]
    profits = [r['effective_profit_usd'] for r in sensitivity_data]

    fig, ax = plt.subplots(figsize=(7, 4))

    # 填充分区
    ax.axhspan(0, max(profits) * 1.1, alpha=0.05, color='#6bcb77')
    ax.axhspan(min(profits) * 1.1, 0, alpha=0.08, color='#ff6b6b')

    ax.plot(rates, profits, 'o-', color=COLORS[0], linewidth=2.5, markersize=8,
            markerfacecolor=DARK_BG, markeredgewidth=2)
    ax.fill_between(rates, profits, alpha=0.15, color=COLORS[0])

    # 标注
    for r, p in zip(rates, profits):
        color = '#6bcb77' if p > 0 else '#ff6b6b'
        ax.annotate(f'${p:.2f}', (r, p), textcoords="offset points", xytext=(0, 12),
                    ha='center', fontsize=9, color=color)

    ax.axhline(y=0, color='#888', linewidth=1, linestyle='--')
    ax.set_xlabel('退货率 (%)', color='#ccc')
    ax.set_ylabel('净利润 (USD)', color='#ccc')
    ax.set_title(title, color='#fff', fontsize=13, pad=15)
    ax.grid(alpha=0.3, color='#555')
    ax.set_axisbelow(True)

    # 添加文字说明
    ax.text(0.98, 0.02, '绿色区域 = 盈利\n红色区域 = 亏损',
            transform=ax.transAxes, ha='right', va='bottom',
            fontsize=8, color='#999', style='italic')

    return _fig_to_b64(fig)


# ── 情感分布饼图 ─────────────────────────────────────

def sentiment_pie_chart(positive_pct: float, neutral_pct: float, negative_pct: float,
                        title: str = "评论情感分布") -> Optional[str]:
    """情感分析饼图"""
    fig, ax = plt.subplots(figsize=(5, 5))

    sizes = [positive_pct, neutral_pct, negative_pct]
    labels = [f'正面 {positive_pct}%', f'中性 {neutral_pct}%', f'负面 {negative_pct}%']
    colors_pie = ['#6bcb77', '#4d96ff', '#ff6b6b']
    explode = (0.05, 0, 0.05)

    wedges, texts, autotexts = ax.pie(
        sizes, explode=explode, labels=labels, colors=colors_pie,
        autopct='', startangle=90, textprops={'color': '#ccc', 'fontsize': 10}
    )

    # 中心文字
    ax.text(0, 0, f'{positive_pct}%', ha='center', va='center',
            fontsize=24, fontweight='bold', color='#6bcb77')
    ax.text(0, -0.15, '好评', ha='center', va='center', fontsize=10, color='#999')

    ax.set_title(title, color='#fff', fontsize=13, pad=15)

    return _fig_to_b64(fig)


# ── 差评归因水平柱状图 ───────────────────────────────

def negative_attribution_chart(dimensions: List[Dict],
                               title: str = "差评归因分析") -> Optional[str]:
    """
    差评归因水平柱状图

    dimensions: [{"dimension": "电池续航", "score": 35.2}, ...]
    """
    if not dimensions:
        return None

    dims = [d['dimension'] for d in reversed(dimensions)]
    scores = [d['score'] for d in reversed(dimensions)]

    fig, ax = plt.subplots(figsize=(8, 4))

    bars = ax.barh(dims, scores, color=COLORS[1], alpha=0.8, height=0.6, edgecolor='#333')

    for bar, val in zip(bars, scores):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f'{val}%', va='center', fontsize=9, color='#ccc')

    ax.set_xlabel('占比 (%)', color='#ccc')
    ax.set_title(title, color='#fff', fontsize=13, pad=15)
    ax.grid(axis='x', alpha=0.3, color='#555')
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(scores) * 1.3)

    return _fig_to_b64(fig)


# ── Monte Carlo 分布直方图 ───────────────────────────

def monte_carlo_histogram(profits_list: List[float], title: str = "Monte Carlo 盈利概率分布",
                          bins: int = 50) -> Optional[str]:
    """Monte Carlo 模拟结果直方图"""
    if not profits_list:
        return None

    fig, ax = plt.subplots(figsize=(8, 4))

    n, bins_edges, patches = ax.hist(profits_list, bins=bins, alpha=0.8,
                                      color=COLORS[0], edgecolor='#333', linewidth=0.3)

    # 盈利/亏损分界线
    ax.axvline(x=0, color='#ff6b6b', linewidth=1.5, linestyle='--', alpha=0.8)
    ax.text(0.02, 0.95, '← 亏损 | 盈利 →', transform=ax.transAxes,
            fontsize=8, color='#999', va='top')

    # 均值线
    mean_val = np.mean(profits_list)
    ax.axvline(x=mean_val, color=COLORS[2], linewidth=1.5, linestyle='-', alpha=0.8)
    ax.text(mean_val, ax.get_ylim()[1] * 0.9, f' 均值 ${mean_val:.2f}',
            fontsize=8, color=COLORS[2])

    # 盈利概率
    prob = np.mean(np.array(profits_list) > 0) * 100
    ax.text(0.98, 0.95, f'盈利概率: {prob:.1f}%', transform=ax.transAxes,
            ha='right', va='top', fontsize=11, fontweight='bold',
            color='#6bcb77' if prob > 50 else '#ff6b6b')

    ax.set_xlabel('净利润 (USD)', color='#ccc')
    ax.set_ylabel('频次', color='#ccc')
    ax.set_title(title, color='#fff', fontsize=13, pad=15)
    ax.grid(axis='y', alpha=0.3, color='#555')

    return _fig_to_b64(fig)


# ── 图表汇总生成 ─────────────────────────────────────

def generate_all_charts(nlp_result: Dict = None,
                        financial_result: Dict = None,
                        competitor_radar: Dict = None) -> Dict[str, str]:
    """
    一键生成所有图表，返回 {chart_name: base64_png}

    各输入均为可选 — 有数据就画，没有就跳过
    """
    charts = {}

    # 雷达图
    if competitor_radar:
        radar = radar_chart(
            product_name=competitor_radar.get('product_name', ''),
            dimensions=competitor_radar.get('dimensions', []),
            scores=competitor_radar.get('scores', []),
            competitor_scores=competitor_radar.get('competitors', []),
        )
        if radar:
            charts['radar'] = radar

    # 瀑布图
    if financial_result and 'waterfall' in financial_result:
        wf = waterfall_chart(financial_result['waterfall'])
        if wf:
            charts['waterfall'] = wf

    # 价格对比
    if financial_result and 'price_comparison' in financial_result:
        pc = price_comparison_chart(financial_result['price_comparison'])
        if pc:
            charts['price_comparison'] = pc

    # 退货敏感性
    if financial_result and 'return_sensitivity' in financial_result:
        rs = return_sensitivity_chart(financial_result['return_sensitivity'])
        if rs:
            charts['return_sensitivity'] = rs

    # 情感饼图
    if nlp_result and 'sentiment' in nlp_result:
        s = nlp_result['sentiment']
        if s.get('count', 0) > 0:
            sp = sentiment_pie_chart(
                s.get('positive_pct', 0),
                s.get('neutral_pct', 0),
                s.get('negative_pct', 0),
            )
            if sp:
                charts['sentiment_pie'] = sp

    # 差评归因
    if nlp_result and 'negative_attribution' in nlp_result:
        dims = nlp_result['negative_attribution'].get('dimensions', [])
        if dims:
            na = negative_attribution_chart(dims)
            if na:
                charts['negative_attribution'] = na

    return charts


def charts_to_html(charts: Dict[str, str]) -> str:
    """将图表 base64 字典转为 HTML img 标签"""
    if not charts:
        return ""

    labels = {
        'radar': '竞品六维雷达图',
        'waterfall': '净利润瀑布图',
        'price_comparison': '多档售价利润对比',
        'return_sensitivity': '退货率敏感性曲线',
        'sentiment_pie': '评论情感分布',
        'negative_attribution': '差评归因分析',
    }

    html_parts = ['<div style="display:flex;flex-wrap:wrap;gap:16px;">']
    for key, b64 in charts.items():
        label = labels.get(key, key)
        html_parts.append(
            f'<div style="flex:1;min-width:400px;">'
            f'<p style="color:#ccc;margin:4px 0;font-weight:bold;">{label}</p>'
            f'<img src="{b64}" style="max-width:100%;border-radius:8px;">'
            f'</div>'
        )
    html_parts.append('</div>')
    return "\n".join(html_parts)


if __name__ == "__main__":
    # 测试雷达图
    r = radar_chart(
        "PEN-X1",
        ["亮度", "续航", "做工", "便携", "性价比", "操作UI"],
        [8, 9, 6, 8, 7, 7],
        [
            {"name": "ThruNite Archer", "scores": [7, 6, 7, 7, 8, 6]},
            {"name": "Streamlight Micro", "scores": [6, 5, 8, 9, 6, 7]},
            {"name": "Nitecore MT2A", "scores": [9, 7, 8, 6, 5, 6]},
        ]
    )
    print(f"雷达图: {'✅' if r else '❌'}")

    # 测试瀑布图
    from financial_engine import waterfall_data, calc_price_comparison, return_rate_sensitivity
    wf = waterfall_chart(waterfall_data(34.95, 48.6))
    print(f"瀑布图: {'✅' if wf else '❌'}")

    # 测试价格对比
    pc = price_comparison_chart(calc_price_comparison([29.9, 34.9, 39.9, 44.9], 48.6))
    print(f"价格对比: {'✅' if pc else '❌'}")

    # 测试退货敏感性
    rs = return_sensitivity_chart(return_rate_sensitivity(34.95, 48.6))
    print(f"退货敏感性: {'✅' if rs else '❌'}")
