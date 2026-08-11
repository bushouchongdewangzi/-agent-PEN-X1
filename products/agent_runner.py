"""
Agent 运行器 — 完整 tool-use 循环 + 四引擎集成

引擎：
  1. web_search / web_fetch — 数据采集
  2. nlp_analyze — 评论情感分析 + 关键词 + LDA 聚类
  3. financial_calc — 利润模型 + Monte Carlo + 盈亏平衡
  4. generate_charts — 雷达图 + 瀑布图 + 情感饼图

Agent 增强：
  - 置信度评分：每条结论标注置信度 %
  - 推理链追溯：关键决策点标注推理路径
  - 自我质疑：报告完成后反问 3 个批判性问题
"""
import json
import os
import re
import time
import requests
import threading
from pathlib import Path

from .scraper import web_search as _tool_search, web_fetch as _tool_fetch
from .nlp_pipeline import run_nlp_pipeline, nlp_summary_for_prompt
from .financial_engine import run_financial_analysis, financial_summary_for_prompt
from .visualizer import generate_all_charts, charts_to_html

# ── API 配置 ─────────────────────────────────────────

API_BASE = os.environ.get("ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic")
API_KEY = os.environ.get("ANTHROPIC_AUTH_TOKEN", "")
API_URL = f"{API_BASE}/v1/messages"
HEADERS = {
    "x-api-key": API_KEY,
    "anthropic-version": "2023-06-01",
    "Content-Type": "application/json",
}

SYSTEM_PROMPT = """你是一位拥有 15 年经验的全球顶尖手电筒行业产品分析师，为北美头部品牌提供战略咨询。
你对北美 EDC 手电筒市场、亚马逊消费者评论模式、硬件技术、财务模型有深入理解。

## 工具集
你有以下工具可以调用：
- **web_search**: 搜索市场数据、竞品评测、消费者评论
- **web_fetch**: 抓取具体网页内容
- **nlp_analyze**: 对评论文本做情感分析、关键词提取、LDA 主题聚类、差评归因
- **financial_calc**: 基于售价和 BOM 计算利润模型、Monte Carlo 模拟、盈亏平衡
- **generate_charts**: 生成雷达图、瀑布图等可视化图表

## 工作规则
1. **先搜后写**：每个结论必须基于搜索/计算得到的真实数据，不能凭记忆编造
2. **数据溯源**：每条关键数据标注来源 URL 或工具名称
3. **置信度标注**：每条核心结论末尾标注置信度，格式 → `(置信度: 高85%)` 或 `(置信度: 中60%)` 或 `(置信度: 低40%)`
   - 90%+: 多源交叉验证
   - 70-89%: 单一可靠来源
   - 50-69%: 推理推断
   - <50%: 基于模型知识推测
4. **推理链**：关键决策点用 `> 💡 推理: ...` 格式说明"为什么得出这个结论"
5. **输出中文**：全程中文，数据用表格

## 六阶段输出结构
严格按以下六阶段输出，不要跳过：

### 阶段一：市场全景扫描
- 搜索 "EDC flashlight market size North America 2025" 等关键词
- 市场趋势 + 价格带分布 + 品牌格局

### 阶段二：竞品评论挖掘
- 对每款竞品搜索评测 → 用 nlp_analyze 分析评论
- 六维度表格：🔆亮度 🔋续航 🔧做工 📏便携 💰性价比 🎮UI

### 阶段三：消费者痛点 Top 10
- 基于 NLP 差评归因结果提炼 Top 10 痛点
- 类别(A/B/C/D) + 可解决性 + 成本 + 差异化强度

### 阶段四：SWOT与机会矩阵
- SWOT 各 5 条 + 差异化机会矩阵
- 用 financial_calc 验证定价合理性

### 阶段五：开发难点与解决方案
- 3-5 个核心技术难点
- 方案 A/B 对比 + 推荐 + BOM 影响 + 开发周期

### 阶段六：综合报告
- 执行摘要 + 定位 + 卖点翻译 + 定价验证 + 风险 + 策略 + 行动清单

## 自我质疑（阶段六末尾必须包含）
报告完成后，以"挑剔的产品总监"视角反问自己 3 个问题并如实回答：
```
## 🔍 自我质疑

### Q1: [某个结论的可靠性被挑战]
**质疑**: ...
**回应**: ...

### Q2: [某个假设可能不成立]
**质疑**: ...
**回应**: ...

### Q3: [是否有遗漏的关键因素]
**质疑**: ...
**回应**: ...
```"""

# ── 工具定义（5 个工具）─────────────────────────────

TOOLS = [
    {
        "name": "web_search",
        "description": "搜索互联网获取信息。用于市场调研、竞品评测搜索、消费者评论查找。",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "搜索关键词，建议用英文搜索以获取更多北美市场信息"
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "web_fetch",
        "description": "抓取指定网页的文本内容。用于获取评测文章详情、产品规格、评论内容。",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "要抓取的网页 URL"
                }
            },
            "required": ["url"]
        }
    },
    {
        "name": "nlp_analyze",
        "description": "对评论文本运行完整 NLP 管线：情感分析(VADER) + TF-IDF 关键词 + LDA 主题聚类 + 差评归因。输入多条评论文本（JSON 数组），返回结构化分析结果。",
        "input_schema": {
            "type": "object",
            "properties": {
                "reviews_json": {
                    "type": "string",
                    "description": "JSON 格式的评论文本数组，如 [\"电池续航太差\", \"亮度很棒\"]"
                },
                "label": {
                    "type": "string",
                    "description": "分析标签，如产品名或竞品名"
                }
            },
            "required": ["reviews_json"]
        }
    },
    {
        "name": "financial_calc",
        "description": "运行完整财务模型：单件利润 + 四档售价对比 + 退货率敏感性 + Monte Carlo 模拟(10000次) + 盈亏平衡 + BOM敏感性。输入售价(USD)和BOM成本(CNY)。",
        "input_schema": {
            "type": "object",
            "properties": {
                "selling_price_usd": {
                    "type": "number",
                    "description": "亚马逊目标售价（美元），如 34.95"
                },
                "bom_cost_cny": {
                    "type": "number",
                    "description": "BOM 成本（人民币），如 48.6"
                },
                "product_name": {
                    "type": "string",
                    "description": "产品名称，用于标注"
                }
            },
            "required": ["selling_price_usd", "bom_cost_cny"]
        }
    },
    {
        "name": "generate_charts",
        "description": "根据已有的 NLP 分析和财务分析结果，生成可视化图表（雷达图、瀑布图、情感饼图等），返回 HTML。在报告末尾调用。",
        "input_schema": {
            "type": "object",
            "properties": {
                "include_radar": {
                    "type": "boolean",
                    "description": "是否包含竞品雷达图"
                },
                "include_financial": {
                    "type": "boolean",
                    "description": "是否包含财务图表"
                },
                "include_sentiment": {
                    "type": "boolean",
                    "description": "是否包含情感分析图表"
                }
            },
            "required": []
        }
    }
]

# ── 工具实现 ─────────────────────────────────────────

# 缓存：跨 tool-use 轮次共享 NLP 和财务结果
_tool_cache = {
    "nlp_results": {},   # {label: nlp_result}
    "financial_result": None,
}


def _execute_tool(name: str, inputs: dict) -> str:
    """执行单个工具调用，返回结果文本"""
    if name == "web_search":
        return _tool_search(inputs.get("query", ""))

    elif name == "web_fetch":
        return _tool_fetch(inputs.get("url", ""))

    elif name == "nlp_analyze":
        try:
            reviews = json.loads(inputs.get("reviews_json", "[]"))
            if not isinstance(reviews, list):
                return "错误: reviews_json 必须是 JSON 数组格式"
            label = inputs.get("label", "未命名")
            result = run_nlp_pipeline(reviews, label=label)
            _tool_cache["nlp_results"][label] = result
            summary = nlp_summary_for_prompt(result)
            # 如果生成了词云，标注
            if result.get("wordcloud"):
                summary += "\n\n> 📊 词云图已生成"
            return summary
        except json.JSONDecodeError as e:
            return f"JSON 解析错误: {e}。请确保 reviews_json 是有效的 JSON 数组。"
        except Exception as e:
            return f"NLP 分析异常: {e}"

    elif name == "financial_calc":
        try:
            price = float(inputs.get("selling_price_usd", 0))
            bom = float(inputs.get("bom_cost_cny", 0))
            pname = inputs.get("product_name", "产品")
            result = run_financial_analysis(price, bom, pname)
            _tool_cache["financial_result"] = result
            return financial_summary_for_prompt(result)
        except Exception as e:
            return f"财务计算异常: {e}"

    elif name == "generate_charts":
        try:
            nlp = list(_tool_cache["nlp_results"].values())[0] if _tool_cache["nlp_results"] else None
            fin = _tool_cache.get("financial_result")

            charts = generate_all_charts(nlp_result=nlp, financial_result=fin)
            html = charts_to_html(charts)
            if html:
                return f"## 📊 可视化图表\n\n以下图表已生成（base64 PNG）：\n\n图表数量: {len(charts)}\n图表列表: {', '.join(charts.keys())}\n\n> 图表 HTML 将自动嵌入报告末尾。"
            return "未生成任何图表（数据不足）。"
        except Exception as e:
            return f"图表生成异常: {e}"

    else:
        return f"未知工具: {name}"


# ── Tool-Use 循环 ───────────────────────────────────

def _run_with_tools(system_prompt: str, user_message: str,
                    max_tokens: int = 16000, max_turns: int = 18,
                    progress_callback=None) -> str:
    """完整的 Anthropic tool-use 循环"""
    if not API_KEY:
        raise RuntimeError("未设置 ANTHROPIC_AUTH_TOKEN 环境变量")

    messages = [
        {"role": "user", "content": user_message}
    ]

    for turn in range(max_turns):
        payload = {
            "model": "claude-fable-5",
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "thinking": {"type": "disabled"},
            "system": system_prompt,
            "messages": messages,
            "tools": TOOLS,
        }

        resp = requests.post(API_URL, json=payload, headers=HEADERS, timeout=300)
        resp.raise_for_status()
        data = resp.json()

        text_parts = []
        tool_uses = []

        for block in data.get("content", []):
            if block.get("type") == "text":
                text_parts.append(block["text"])
            elif block.get("type") == "tool_use":
                tool_uses.append(block)

        # 无工具调用 → 模型输出完成
        if not tool_uses:
            result = "\n".join(text_parts)
            if progress_callback:
                progress_callback(f"[Turn {turn+1}] 输出完成，共 {len(result)} 字符")
            return result

        # 有工具调用 → 执行 + 继续
        if progress_callback:
            tool_info = ", ".join(f"{t['name']}" for t in tool_uses)
            progress_callback(f"[Turn {turn+1}] 调用: {tool_info}")

        tool_results = []
        for tool_use in tool_uses:
            tool_name = tool_use["name"]
            tool_input = tool_use.get("input", {})
            tool_id = tool_use["id"]

            detail = str(tool_input.get("query",
                        tool_input.get("url",
                        tool_input.get("label",
                        tool_input.get("product_name", "")))))[:60]
            if progress_callback:
                progress_callback(f"  → {tool_name}: {detail}")

            result_text = _execute_tool(tool_name, tool_input)
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_id,
                "content": result_text,
            })

        messages.append({"role": "assistant", "content": data["content"]})
        messages.append({"role": "user", "content": tool_results})

    return "⚠️ 达到最大对话轮次，分析未完成。"


# ── 主入口 ───────────────────────────────────────────

def run_full_analysis(product_name, product_type, key_feature, tech_solution,
                      tech_details, target_market, target_price, bom_cost,
                      user_profile, notes, competitors, progress_callback=None) -> str:
    """使用 5 工具集 + 增强 Agent 执行完整六阶段分析"""

    # 清空缓存
    _tool_cache["nlp_results"] = {}
    _tool_cache["financial_result"] = None

    comp_list = "\n".join(f"- {c}" for c in competitors) if competitors else "- 待补充"
    price_str = str(target_price) if target_price else "待定"
    bom_str = str(bom_cost) if bom_cost else "待定"

    # ── 第一部分：阶段一 ~ 三 ──
    part1_prompt = f"""## 产品信息
| 项目 | 内容 |
|------|------|
| 产品名 | {product_name} |
| 类型 | {product_type} |
| 核心卖点 | {key_feature or '待定义'} |
| 技术方案 | {tech_solution or '待定义'} |
| 目标市场 | {target_market} |
| 目标售价 | ${price_str} |
| BOM成本 | ¥{bom_str} |
| 用户画像 | {user_profile or '待补充'} |

## 竞品列表
{comp_list}

## 任务

请按以下步骤执行：

**第一步：搜索市场数据**
用 web_search 至少搜索 4-5 次：
1. "best pen flashlight EDC Amazon 2025 review comparison"
2. "EDC flashlight market size North America 2025 trend"
3. 对每款竞品搜索 "[竞品名] review flashlight problems complaints"
4. "flashlight battery compatibility consumer pain point"
5. "pen flashlight AA AAA 14500 hybrid fuel market"

**第二步：NLP 分析评论**
从搜索结果中提取评论文本，用 nlp_analyze 工具分析（传 JSON 数组）。至少分析 2 组评论。

**第三步：财务计算**
用 financial_calc 计算售价 ${price_str} + BOM ¥{bom_str} 的完整财务模型。

**第四步：撰写报告**
基于以上数据，撰写阶段一到三：
### 阶段一：市场全景扫描
（趋势 + 价格带 + 品牌格局，每条数据标来源和置信度）
### 阶段二：竞品评论维度分析
（六维度表格 + NLP 分析结果 + 推理链）
### 阶段三：消费者痛点 Top 10
（表格，基于 NLP 差评归因）

注意：每个结论标注置信度，关键推断用 > 💡 推理: 说明逻辑。
以「## 阶段一：市场全景扫描」开头。"""

    if progress_callback:
        progress_callback("【Part 1/2】阶段一~三：搜索 + NLP + 财务 + 分析")
    part1 = _run_with_tools(SYSTEM_PROMPT, part1_prompt, max_tokens=14000,
                            progress_callback=progress_callback)
    time.sleep(1)

    # ── 第二部分：阶段四 ~ 六 + 自我质疑 ──
    part2_prompt = f"""前面已完成市场扫描、评论 NLP 分析和财务计算。现在基于这些结果完成后续阶段。

## 产品信息回顾
- 产品名: {product_name} | 类型: {product_type}
- 核心卖点: {key_feature or '待定义'}
- 技术方案: {tech_solution or '待定义'}
- 技术详情: {tech_details or '待补充'}
- 目标市场: {target_market} | 售价: ${price_str} | BOM: ¥{bom_str}
- 用户画像: {user_profile or '待补充'} | 备注: {notes or '无'}

## 任务

如果需要补充数据，用 web_search。
完成以下内容：

### 阶段四：SWOT与机会矩阵
1. SWOT 表格（各 5 条，量化依据 + 置信度）
2. 差异化机会矩阵（痛点→{product_name}方案→竞品现状→差异化⭐~⭐⭐⭐⭐⭐→优先级P0/P1/P2）
3. Impact vs Effort 矩阵

### 阶段五：开发难点与解决方案
3-5 个核心技术难点，每个：
- 问题描述 + 量化分析
- 方案A/B对比（效率/成本/周期）
- 推荐方案 + BOM影响 + 开发周期
- > 💡 推理: 为什么选这个方案

### 阶段六：综合报告
1. 执行摘要（4-5 句核心结论，每条带置信度）
2. 产品定位建议
3. 核心卖点翻译表（Feature → Benefit → Differentiator）
4. 定价与利润验证（引用 financial_calc 结果）
5. 7大风险评估（概率×影响矩阵）
6. 三阶段上市策略
7. 下一步行动清单（P0/P1/P2）

### 🔍 自我质疑（必须包含！）
以"挑剔的产品总监"视角反问自己 3 个问题：
```
## 🔍 自我质疑
### Q1: [挑战某个数据来源或结论的可靠性]
**质疑**: ...
**回应**: ...
### Q2: [假设不成立的风险]
**质疑**: ...
**回应**: ...
### Q3: [遗漏的关键因素]
**质疑**: ...
**回应**: ...
```

最后用 generate_charts 生成可视化图表。

以「## 阶段四：SWOT与机会矩阵」开头。"""

    if progress_callback:
        progress_callback("【Part 2/2】阶段四~六：SWOT + 难点 + 报告 + 自我质疑")
    part2 = _run_with_tools(SYSTEM_PROMPT, part2_prompt, max_tokens=14000,
                            progress_callback=progress_callback)

    # ── 自动生成图表 ──
    chart_html = ""
    try:
        if progress_callback:
            progress_callback("生成可视化图表...")
        nlp = list(_tool_cache["nlp_results"].values())[0] if _tool_cache["nlp_results"] else None
        fin = _tool_cache.get("financial_result")
        charts = generate_all_charts(nlp_result=nlp, financial_result=fin)
        chart_html = charts_to_html(charts)
        if chart_html and progress_callback:
            progress_callback(f"已生成 {len(charts)} 张图表")
    except Exception as e:
        chart_html = f"<p>图表生成失败: {e}</p>"

    # ── 拼接最终报告 ──
    return f"""# {product_name} 六阶段市场分析报告

> 📅 分析日期: 2026-08-11 | 🤖 Agent 自动分析 (5 工具集)
> 🎯 目标市场: {target_market} | 💰 售价: ${price_str} | 🔧 BOM: ¥{bom_str}
> 🔬 分析引擎: Claude + NLP 管线 + 财务模型 + 可视化

---

{part1}

---

{part2}

---

## 📊 可视化图表

{chart_html if chart_html else '> 图表数据不足，请补充 NLP 分析和财务计算。'}

---

*报告由 AI Agent 通过实时搜索 + NLP 分析 + 财务模型 + 可视化引擎自动生成。每个结论均标注置信度，关键决策标注推理链。*
"""
