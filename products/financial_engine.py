"""
财务模型引擎 — 利润计算 + BOM 敏感性 + Monte Carlo 退货模拟 + 盈亏平衡

全部纯 Python + NumPy 实现
"""
import math
import numpy as np
from typing import Dict, List, Tuple


# ── 常量 ─────────────────────────────────────────────

# 亚马逊费率（2025 实际）
AMAZON_COMMISSION_RATE = 0.15         # 佣金 15%
FBA_SMALL_ITEM_FEE = 3.50             # 小件 FBA 配送费
FBA_MEDIUM_ITEM_FEE = 5.20            # 中件 FBA 配送费
ACOS_NEW_PRODUCT = 0.30               # 新品期广告占比
ACOS_MATURE = 0.15                    # 成熟期广告占比
HEAD_TRANSPORT_PER_UNIT = 1.50        # 头程物流+关税（估）
USD_CNY_RATE = 7.25                   # 汇率


def _safe_float(val) -> float:
    """安全转换：处理空值和中文数字"""
    if val is None or val == "" or val == "待定":
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    try:
        return float(str(val).replace("¥", "").replace("$", "").replace(",", "").strip())
    except (ValueError, TypeError):
        return 0.0


# ── 单档售价利润计算 ─────────────────────────────────

def calc_unit_profit(selling_price_usd: float, bom_cost_cny: float,
                     fba_fee: float = FBA_SMALL_ITEM_FEE,
                     acos: float = ACOS_NEW_PRODUCT) -> Dict:
    """
    计算单件净利润

    selling_price_usd: 亚马逊售价（美元）
    bom_cost_cny: BOM 成本（人民币）
    """
    bom_usd = bom_cost_cny / USD_CNY_RATE
    commission = selling_price_usd * AMAZON_COMMISSION_RATE
    ad_cost = selling_price_usd * acos
    head_transport = HEAD_TRANSPORT_PER_UNIT

    total_cost = bom_usd + commission + fba_fee + ad_cost + head_transport
    net_profit = selling_price_usd - total_cost
    gross_margin = (selling_price_usd - bom_usd) / selling_price_usd * 100
    net_margin = net_profit / selling_price_usd * 100

    return {
        "selling_price_usd": round(selling_price_usd, 2),
        "selling_price_cny": round(selling_price_usd * USD_CNY_RATE, 2),
        "bom_cost_cny": round(bom_cost_cny, 2),
        "bom_cost_usd": round(bom_usd, 2),
        "commission_usd": round(commission, 2),
        "fba_fee_usd": round(fba_fee, 2),
        "ad_cost_usd": round(ad_cost, 2),
        "head_transport_usd": round(head_transport, 2),
        "total_cost_usd": round(total_cost, 2),
        "net_profit_usd": round(net_profit, 2),
        "net_profit_cny": round(net_profit * USD_CNY_RATE, 2),
        "gross_margin_pct": round(gross_margin, 1),
        "net_margin_pct": round(net_margin, 1),
        "is_profitable": net_profit > 0,
    }


# ── 多档售价对比 ─────────────────────────────────────

def calc_price_comparison(prices: List[float], bom_cost_cny: float,
                          fba_fee: float = FBA_SMALL_ITEM_FEE,
                          acos: float = ACOS_NEW_PRODUCT) -> List[Dict]:
    """多档售价利润对比"""
    return [calc_unit_profit(p, bom_cost_cny, fba_fee, acos) for p in prices]


# ── 退货率敏感性分析 ─────────────────────────────────

def return_rate_sensitivity(selling_price_usd: float, bom_cost_cny: float,
                            rates: List[float] = None,
                            fba_fee: float = FBA_SMALL_ITEM_FEE,
                            acos: float = ACOS_NEW_PRODUCT) -> List[Dict]:
    """
    退货率敏感性分析

    退货成本 ≈ 售价 × 佣金不退还 + 退货处理费 + FBA 配送费
    简化模型：每件退货损失 = 售价的 25%
    """
    if rates is None:
        rates = [0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20]

    results = []
    base = calc_unit_profit(selling_price_usd, bom_cost_cny, fba_fee, acos)

    for rate in rates:
        # 退货损失 ≈ FBA fee + 佣金不退 + 退货处理费 + 货损
        return_loss_per_unit = selling_price_usd * 0.25  # 简化估算

        effective_profit = base['net_profit_usd'] - (return_loss_per_unit * rate)
        effective_margin = effective_profit / selling_price_usd * 100

        results.append({
            "return_rate_pct": round(rate * 100, 0),
            "return_loss_per_unit": round(return_loss_per_unit * rate, 2),
            "effective_profit_usd": round(effective_profit, 2),
            "effective_margin_pct": round(effective_margin, 1),
            "is_profitable": effective_profit > 0,
        })

    return results


# ── Monte Carlo 退货模拟 ────────────────────────────

def monte_carlo_return_sim(selling_price_usd: float, bom_cost_cny: float,
                           base_return_rate: float = 0.08,
                           iterations: int = 10000) -> Dict:
    """
    Monte Carlo 模拟退货率波动对盈利概率的影响

    假设退货率服从 Beta 分布（均值=base_return_rate, 标准差=0.03）
    """
    base = calc_unit_profit(selling_price_usd, bom_cost_cny)
    return_loss_ratio = 0.25

    # Beta 分布参数
    alpha = base_return_rate * 50
    beta_param = (1 - base_return_rate) * 50
    sim_rates = np.random.beta(alpha, beta_param, iterations)

    profits = []
    for rate in sim_rates:
        loss = selling_price_usd * return_loss_ratio * rate
        p = base['net_profit_usd'] - loss
        profits.append(p)

    profits = np.array(profits)

    return {
        "simulations": iterations,
        "base_return_rate_pct": round(base_return_rate * 100, 1),
        "mean_profit_usd": round(float(np.mean(profits)), 2),
        "median_profit_usd": round(float(np.median(profits)), 2),
        "std_profit_usd": round(float(np.std(profits)), 2),
        "p10_profit_usd": round(float(np.percentile(profits, 10)), 2),
        "p90_profit_usd": round(float(np.percentile(profits, 90)), 2),
        "profitable_probability_pct": round(float(np.mean(profits > 0) * 100), 1),
        "loss_probability_pct": round(float(np.mean(profits <= 0) * 100), 1),
        "ci_80_lower": round(float(np.percentile(profits, 10)), 2),
        "ci_80_upper": round(float(np.percentile(profits, 90)), 2),
    }


# ── 盈亏平衡点 ───────────────────────────────────────

def calc_breakeven(bom_cost_cny: float, selling_price_usd: float,
                   fixed_cost_cny: float = 20000,  # 模具/认证/设计等固定成本
                   fba_fee: float = FBA_SMALL_ITEM_FEE,
                   acos: float = ACOS_NEW_PRODUCT) -> Dict:
    """
    计算盈亏平衡点

    fixed_cost_cny: 固定成本（模具、认证、首批备货等）
    """
    unit = calc_unit_profit(selling_price_usd, bom_cost_cny, fba_fee, acos)
    profit_per_unit_cny = unit['net_profit_cny']

    if profit_per_unit_cny <= 0:
        return {
            "profitable": False,
            "message": f"单件亏损 ${unit['net_profit_usd']}，任何销量都无法回本",
            "fixed_cost_cny": fixed_cost_cny,
            "loss_per_unit_cny": profit_per_unit_cny,
        }

    units_needed = math.ceil(fixed_cost_cny / profit_per_unit_cny)
    revenue_needed = units_needed * selling_price_usd
    days_to_breakeven_low = math.ceil(units_needed / 10)   # 日均 10 单
    days_to_breakeven_mid = math.ceil(units_needed / 5)    # 日均 5 单
    days_to_breakeven_high = math.ceil(units_needed / 2)   # 日均 2 单

    return {
        "profitable": True,
        "fixed_cost_cny": fixed_cost_cny,
        "profit_per_unit_cny": round(profit_per_unit_cny, 2),
        "profit_per_unit_usd": round(unit['net_profit_usd'], 2),
        "breakeven_units": units_needed,
        "breakeven_revenue_usd": round(revenue_needed, 2),
        "breakeven_revenue_cny": round(revenue_needed * USD_CNY_RATE, 2),
        "scenarios": {
            "optimistic_10day": {"daily_orders": 10, "days": days_to_breakeven_low},
            "base_5day": {"daily_orders": 5, "days": days_to_breakeven_mid},
            "conservative_2day": {"daily_orders": 2, "days": days_to_breakeven_high},
        }
    }


# ── BOM 成本结构分析 ─────────────────────────────────

def bom_sensitivity(bom_cost_cny: float, selling_price_usd: float,
                    perturbation_pct: float = 0.10,
                    fba_fee: float = FBA_SMALL_ITEM_FEE,
                    acos: float = ACOS_NEW_PRODUCT) -> Dict:
    """
    BOM 成本波动对利润的影响

    "如果电池涨价 10%，净利掉多少？"
    """
    base = calc_unit_profit(selling_price_usd, bom_cost_cny, fba_fee, acos)
    up = calc_unit_profit(selling_price_usd, bom_cost_cny * (1 + perturbation_pct), fba_fee, acos)
    down = calc_unit_profit(selling_price_usd, bom_cost_cny * (1 - perturbation_pct), fba_fee, acos)

    return {
        "base_bom_cny": round(bom_cost_cny, 2),
        "perturbation_pct": round(perturbation_pct * 100, 0),
        "base_profit_usd": base['net_profit_usd'],
        "bom_up": {
            "bom_cny": round(bom_cost_cny * (1 + perturbation_pct), 2),
            "profit_usd": up['net_profit_usd'],
            "profit_change_pct": round((up['net_profit_usd'] - base['net_profit_usd']) / abs(base['net_profit_usd']) * 100, 1) if base['net_profit_usd'] != 0 else 0,
        },
        "bom_down": {
            "bom_cny": round(bom_cost_cny * (1 - perturbation_pct), 2),
            "profit_usd": down['net_profit_usd'],
            "profit_change_pct": round((down['net_profit_usd'] - base['net_profit_usd']) / abs(base['net_profit_usd']) * 100, 1) if base['net_profit_usd'] != 0 else 0,
        },
        "leverage": round(abs((up['net_profit_usd'] - down['net_profit_usd']) / (2 * perturbation_pct * bom_cost_cny / USD_CNY_RATE)), 1),
    }


# ── 净利润瀑布图数据 ─────────────────────────────────

def waterfall_data(selling_price_usd: float, bom_cost_cny: float,
                   fba_fee: float = FBA_SMALL_ITEM_FEE,
                   acos: float = ACOS_NEW_PRODUCT) -> List[Dict]:
    """生成瀑布图数据（供 Matplotlib 绘制）"""
    bom_usd = bom_cost_cny / USD_CNY_RATE
    commission = selling_price_usd * AMAZON_COMMISSION_RATE
    ad_cost = selling_price_usd * acos

    steps = [
        {"label": "售价", "value": round(selling_price_usd, 2), "type": "revenue"},
        {"label": "BOM成本", "value": round(-bom_usd, 2), "type": "cost"},
        {"label": "亚马逊佣金", "value": round(-commission, 2), "type": "cost"},
        {"label": "FBA配送", "value": round(-fba_fee, 2), "type": "cost"},
        {"label": "广告费", "value": round(-ad_cost, 2), "type": "cost"},
        {"label": "头程物流", "value": round(-HEAD_TRANSPORT_PER_UNIT, 2), "type": "cost"},
        {"label": "净利润", "value": round(selling_price_usd - bom_usd - commission - fba_fee - ad_cost - HEAD_TRANSPORT_PER_UNIT, 2), "type": "result"},
    ]
    return steps


# ── 完整分析入口 ─────────────────────────────────────

def run_financial_analysis(selling_price_usd: float, bom_cost_cny: float,
                           product_name: str = "") -> Dict:
    """
    一键运行完整财务分析
    """
    price = selling_price_usd
    bom = bom_cost_cny

    if price <= 0:
        return {"error": "售价无效", "product_name": product_name}
    if bom <= 0:
        return {"error": "BOM成本无效", "product_name": product_name}

    # 四档售价对比
    prices = [price - 5, price, price + 5, price + 10]
    price_comp = calc_price_comparison(prices, bom)

    return {
        "product_name": product_name,
        "base_price_usd": price,
        "bom_cost_cny": bom,
        "exchange_rate": USD_CNY_RATE,
        "unit_profit": calc_unit_profit(price, bom),
        "price_comparison": price_comp,
        "return_sensitivity": return_rate_sensitivity(price, bom),
        "monte_carlo": monte_carlo_return_sim(price, bom),
        "breakeven": calc_breakeven(bom, price),
        "bom_sensitivity": bom_sensitivity(bom, price),
        "waterfall": waterfall_data(price, bom),
    }


def financial_summary_for_prompt(result: Dict) -> str:
    """将财务分析结果格式化为 LLM prompt 文本"""
    if "error" in result:
        return f"> 财务分析: {result['error']}"

    lines = ["## 💰 财务模型自动分析\n"]

    # 单位利润
    u = result['unit_profit']
    lines.append(f"### 单件利润 (售价 ${u['selling_price_usd']})")
    lines.append(f"| 项目 | 金额 |")
    lines.append(f"|------|------|")
    lines.append(f"| 售价 | ${u['selling_price_usd']} (¥{u['selling_price_cny']}) |")
    lines.append(f"| BOM成本 | -${u['bom_cost_usd']} (¥{u['bom_cost_cny']}) |")
    lines.append(f"| 亚马逊佣金 | -${u['commission_usd']} |")
    lines.append(f"| FBA配送 | -${u['fba_fee_usd']} |")
    lines.append(f"| 广告费 | -${u['ad_cost_usd']} |")
    lines.append(f"| 头程物流 | -${u['head_transport_usd']} |")
    lines.append(f"| **净利润** | **${u['net_profit_usd']}** (¥{u['net_profit_cny']}) |")
    lines.append(f"| 毛利率 | {u['gross_margin_pct']}% |")
    lines.append(f"| 净利率 | {u['net_margin_pct']}% |")

    # 多档售价
    lines.append(f"\n### 多档售价对比")
    lines.append(f"| 售价 | 净利(USD) | 净利(CNY) | 净利率 | 可做? |")
    lines.append(f"|------|-----------|-----------|--------|-------|")
    for p in result['price_comparison']:
        ok = "✅" if p['is_profitable'] else "❌"
        lines.append(f"| ${p['selling_price_usd']} | ${p['net_profit_usd']} | ¥{p['net_profit_cny']} | {p['net_margin_pct']}% | {ok} |")

    # 退货敏感性
    lines.append(f"\n### 退货率敏感性")
    lines.append(f"| 退货率 | 有效净利(USD) | 有效净利率 | 可做? |")
    lines.append(f"|--------|--------------|-----------|-------|")
    for r in result['return_sensitivity']:
        ok = "✅" if r['is_profitable'] else "❌"
        lines.append(f"| {r['return_rate_pct']}% | ${r['effective_profit_usd']} | {r['effective_margin_pct']}% | {ok} |")

    # Monte Carlo
    mc = result['monte_carlo']
    lines.append(f"\n### Monte Carlo 模拟 ({mc['simulations']} 次)")
    lines.append(f"- 基准退货率: {mc['base_return_rate_pct']}%")
    lines.append(f"- 平均净利: ${mc['mean_profit_usd']} (80%CI: ${mc['ci_80_lower']} ~ ${mc['ci_80_upper']})")
    lines.append(f"- **盈利概率: {mc['profitable_probability_pct']}%** | 亏损概率: {mc['loss_probability_pct']}%")

    # 盈亏平衡
    be = result['breakeven']
    if be['profitable']:
        lines.append(f"\n### 盈亏平衡分析")
        lines.append(f"- 固定成本: ¥{be['fixed_cost_cny']}")
        lines.append(f"- 单件净利: ¥{be['profit_per_unit_cny']}")
        lines.append(f"- **需卖出 {be['breakeven_units']} 单回本** (营收 ${be['breakeven_revenue_usd']})")
        lines.append(f"- 日均10单: {be['scenarios']['optimistic_10day']['days']} 天回本")
        lines.append(f"- 日均5单: {be['scenarios']['base_5day']['days']} 天回本")
        lines.append(f"- 日均2单: {be['scenarios']['conservative_2day']['days']} 天回本")
    else:
        lines.append(f"\n### ⚠️ 盈亏平衡: {be['message']}")

    # BOM 敏感性
    bs = result['bom_sensitivity']
    lines.append(f"\n### BOM 成本敏感性 (±{bs['perturbation_pct']}%)")
    lines.append(f"- BOM 涨 {bs['perturbation_pct']}% → 净利变化 {bs['bom_up']['profit_change_pct']}%")
    lines.append(f"- BOM 降 {bs['perturbation_pct']}% → 净利变化 {bs['bom_down']['profit_change_pct']}%")
    lines.append(f"- 利润杠杆: {bs['leverage']}x (BOM 变动 1% → 净利变动 {bs['leverage']}%)")

    return "\n".join(lines)


if __name__ == "__main__":
    result = run_financial_analysis(34.95, 48.6, "PEN-X1")
    print(financial_summary_for_prompt(result))
