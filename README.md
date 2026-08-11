# 🔦 手电筒产品分析师 AI Agent

> **Flashlight Product Analyst** — 基于 Claude + 五工具集的六阶段北美市场分析系统

![Web 数据可视化](网页数据可视化.png)

---

## 🎯 项目概述

这是一个面向深圳外贸工厂的 **AI Agent 产品分析系统**，专为新款手电筒（以 PEN-X1 五电池兼容笔式手电为例）进入北美亚马逊市场提供竞品分析、消费者洞察、财务建模和可视化报告。

### 区别于普通 ChatGPT Prompt：
- ✅ 真正的 **Tool-Use 循环**（非一次性问答）
- ✅ 5 个专业分析工具（搜索/抓取/NLP/财务/可视化）
- ✅ **置信度评分** + **推理链追溯** + **自我质疑机制**
- ✅ 可运行的 Django Web 平台，非纸上原型

---

## 🏗️ 系统架构

```
用户输入产品信息
       │
       ▼
┌──────────────────────────────────────┐
│         Django Web 前端              │
│  产品管理 → 一键分析 → 报告渲染       │
└──────────────┬───────────────────────┘
               │
               ▼
┌──────────────────────────────────────┐
│     Agent Runner (agent_runner.py)   │
│                                      │
│  Claude Tool-Use Loop (最多18轮)      │
│  ┌─────────┐ ┌──────────┐           │
│  │ Part 1  │ │  Part 2  │           │
│  │ 阶段1-3 │ │  阶段4-6 │           │
│  └────┬────┘ └────┬─────┘           │
│       │            │                 │
│       ▼            ▼                 │
│  ┌────────────────────────┐         │
│  │     5 大工具集          │         │
│  │ ① web_search  数据采集 │         │
│  │ ② web_fetch   网页抓取 │         │
│  │ ③ nlp_analyze 评论分析 │         │
│  │ ④ financial_calc 财务  │         │
│  │ ⑤ generate_charts 可视化│        │
│  └───────┬────────────────┘         │
│          │                           │
└──────────┼───────────────────────────┘
           │
     ┌─────┴─────────┐
     ▼               ▼
┌─────────┐   ┌──────────┐
│  NLP引擎 │   │ 财务引擎  │
│ VADER   │   │ Monte    │
│ TF-IDF  │   │ Carlo    │
│ LDA聚类 │   │ 盈亏平衡 │
└────┬────┘   └────┬─────┘
     │             │
     ▼             ▼
┌────────────────────────┐
│    可视化引擎 (7张图)    │
│ 雷达图/瀑布图/情感饼图   │
└───────────┬────────────┘
            │
            ▼
┌────────────────────────┐
│   六阶段分析报告 (.md)   │
│   + Word 导出 (.docx)   │
└────────────────────────┘
```

---

## 📊 六阶段分析流水线

| 阶段 | 内容 | 数据来源 |
|------|------|----------|
| **阶段一** | 市场全景扫描（趋势/价格带/品牌格局） | web_search |
| **阶段二** | 竞品评论六维度分析（亮度/续航/做工/便携/性价比/UI） | web_search + nlp_analyze |
| **阶段三** | 消费者痛点 Top 10（严重程度/可解决性/差异化） | nlp_analyze 差评归因 |
| **阶段四** | SWOT 矩阵 + 差异化机会矩阵 | 综合 |
| **阶段五** | 开发难点与方案 A/B 对比 | 综合 + BOM 分析 |
| **阶段六** | 综合报告 + 自我质疑 + 行动清单 | financial_calc + generate_charts |

---

## 🛠️ 五大工具集

| 工具 | 输入 | 后端引擎 | 核心能力 |
|------|------|----------|----------|
| `web_search` | 搜索关键词 | DuckDuckGo → Bing 回退 | 竞品搜索、市场数据 |
| `web_fetch` | URL | requests + HTMLParser | 评测详情、规格抓取 |
| `nlp_analyze` | 评论文本 JSON | VADER + TF-IDF + LDA | 情感/关键词/主题/差评归因 |
| `financial_calc` | 售价 + BOM成本 | Monte Carlo (N=10000) | 利润/盈亏平衡/敏感性 |
| `generate_charts` | 图表开关 | Matplotlib 暗色主题 | 7种图表 → base64 HTML |

---

## 🧠 Agent 增强能力

- **置信度评分**：每条核心结论标注置信度（90%+ 多源验证 / 70-89% 单源 / 50-69% 推理 / <50% 推测）
- **推理链追溯**：`> 💡 推理:` 标注关键决策逻辑
- **自我质疑**：报告末尾以产品总监视角反向挑战 3 个问题

---

## 📁 项目结构

```
pen-x1-analysis/
├── products/                    # Django 主应用
│   ├── agent_runner.py          # 🔥 Agent 核心引擎（Tool-Use 循环）
│   ├── nlp_pipeline.py          # 📝 NLP 管线（情感/关键词/聚类）
│   ├── financial_engine.py      # 💰 财务模型（利润/Monte Carlo）
│   ├── visualizer.py            # 📊 可视化（Matplotlib 7张图）
│   ├── scraper.py               # 🌐 数据采集（DuckDuckGo→Bing）
│   ├── views.py                 # Django API
│   ├── models.py                # 数据模型（产品/竞品/报告）
│   └── templates/products/
│       └── index.html           # 前端界面（暗色主题）
├── pen_analyzer/                # Django 配置
├── reports/                     # 📄 分析报告
│   ├── PEN-X1-claude-code-report-v2.md   # Claude Code 增强版
│   ├── PEN-X1-claude-code-report.md      # Claude Code 基础版
│   └── product-1.md                      # Django Web 版
├── requirements.txt
└── manage.py
```

> 📂 **完整分析报告在 `reports/` 目录下，推荐查看 `PEN-X1-claude-code-report-v2.md`（最详细版）**

---

## 🚀 本地运行

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 设置 API Key
export ANTHROPIC_AUTH_TOKEN="sk-your-key-here"

# 3. 初始化数据库
python manage.py migrate

# 4. 启动
python manage.py runserver 0.0.0.0:5050
```

打开 `http://127.0.0.1:5050/` → 创建产品 → 点击"开始分析" → 等待 Agent 运行 → 查看报告

> ⚠️ 需要 Python 3.7+ 和 Anthropic 兼容 API（支持 DeepSeek 代理）

---

## 🎓 技术栈

| 层级 | 技术 |
|------|------|
| AI 模型 | Claude (via Anthropic Messages API) |
| Web 框架 | Django 3.2 |
| NLP | VADER / scikit-learn (TF-IDF, LDA) / wordcloud |
| 财务 | NumPy (Monte Carlo, Beta 分布) |
| 可视化 | Matplotlib (暗色主题, CJK 字体) |
| 报告导出 | Pandoc (Markdown → Word) |
| 前端 | 原生 JS (暗色主题 SPA) |

---

## 📋 完成度

**70%** ████████████████████░░░░░░ (46.5/66 项)

- Agent 核心引擎: 63%
- 六阶段流水线: 88%
- NLP 管线: 92%
- 可视化引擎: 83%
- 财务模型引擎: **100%**
- Web 平台: **100%**

详见 [PROJECT-STATUS.md](PROJECT-STATUS.md)

---

*Built for Shenzhen flashlight factory interview portfolio | 2026*
