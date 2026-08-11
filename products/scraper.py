"""
搜索 & 抓取工具后端
为 Agent 的 web_search / web_fetch 工具提供实际执行能力

支持三种搜索后端（按优先级自动回退）：
  1. DuckDuckGo — 最可靠，但不一定能在国内访问
  2. Bing — 国内可访问，但只抓摘要
  3. 模型知识 — 全部失败时的降级方案
"""
import re
import requests
from html.parser import HTMLParser
from typing import List, Dict, Optional

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}


# ── 网页抓取 ─────────────────────────────────────────

def fetch_page_text(url: str, timeout: int = 15) -> Optional[str]:
    """抓取网页纯文本（>100 字符才返回）"""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()

        class TextExtractor(HTMLParser):
            def __init__(self):
                super().__init__()
                self.text = []
                self.skip = 0

            def handle_starttag(self, tag, attrs):
                if tag in ("script", "style", "nav", "footer", "header", "noscript"):
                    self.skip += 1

            def handle_endtag(self, tag):
                if tag in ("script", "style", "nav", "footer", "header", "noscript"):
                    self.skip -= 1

            def handle_data(self, data):
                if self.skip == 0:
                    t = data.strip()
                    if t and len(t) > 20:
                        self.text.append(t)

        extractor = TextExtractor()
        extractor.feed(resp.text)
        text = "\n".join(extractor.text)

        if len(text) < 100:
            return None
        return text[:10000]  # 截断到 10000 字符，够模型用了
    except Exception:
        return None


# ── Web 搜索 ─────────────────────────────────────────

def search_duckduckgo(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """DuckDuckGo 搜索（最可靠，国内可能不通）"""
    from duckduckgo_search import DDGS
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append({
                "title": r.get("title", ""),
                "url": r.get("href", ""),
                "snippet": r.get("body", "")[:400],
            })
    return results


def search_bing(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Bing 搜索回退（国内可访问，但只抓搜索结果页摘要）"""
    results = []
    try:
        resp = requests.get(
            f"https://www.bing.com/search?q={requests.utils.quote(query)}",
            headers=HEADERS, timeout=15
        )
        # 提取搜索结果摘要段落
        snippets = re.findall(r'<p[^>]*>(.*?)</p>', resp.text, re.DOTALL)
        for s in snippets[:max_results]:
            clean = re.sub(r'<[^>]+>', '', s).strip()
            clean = re.sub(r'&[a-z]+;', ' ', clean)
            if len(clean) > 50:
                results.append({
                    "title": "",
                    "url": "",
                    "snippet": clean[:400],
                })
    except Exception:
        pass
    return results


def web_search(query: str) -> str:
    """
    Agent 调用的搜索工具 — 依次尝试多个后端

    返回格式化文本供模型阅读
    """
    results = []

    # Backend 1: DuckDuckGo
    try:
        ddg_results = search_duckduckgo(query)
        if ddg_results:
            lines = ["## 搜索结果 (DuckDuckGo)\n"]
            for r in ddg_results:
                title = r.get("title", "无标题")
                url = r.get("url", "")
                snippet = r.get("snippet", "")
                lines.append(f"- **[{title}]({url})**\n  {snippet}")
            return "\n".join(lines)
    except Exception:
        pass

    # Backend 2: Bing
    try:
        bing_results = search_bing(query)
        if bing_results:
            lines = ["## 搜索结果 (Bing)\n"]
            for r in bing_results:
                lines.append(f"- {r['snippet']}")
            return "\n".join(lines)
    except Exception:
        pass

    # Backend 3: 全失败
    return (
        f"搜索 '{query}' 暂时无法获取结果（网络限制）。\n"
        "请基于你的知识库中关于该主题的信息继续分析，并在报告中标注「基于模型知识」。"
    )


def web_fetch(url: str) -> str:
    """
    Agent 调用的网页抓取工具

    返回格式化文本供模型阅读
    """
    text = fetch_page_text(url)
    if not text:
        return (
            f"抓取 {url} 失败或内容过短。\n"
            "可能是动态加载页面、反爬保护、或网络限制。请尝试其他来源或基于模型知识继续。"
        )

    return f"## 网页内容 ({url})\n\n{text}"


# ── 旧版兼容接口（保留给可能的批量调用场景）─────────

def scrape_competitor_reviews(competitor_names: List[str],
                              progress_callback=None) -> Dict[str, List[Dict]]:
    """
    批量搜索竞品评测（兼容旧接口）

    现在改为对每款竞品执行一次搜索，返回结构化结果
    """
    results = {}
    for i, name in enumerate(competitor_names):
        if not name or not name.strip():
            continue
        name = name.strip()
        if progress_callback:
            progress_callback(f"搜索 {name} 的评测数据...")

        query = f"{name} review flashlight EDC"
        search_result = web_search(query)

        results[name] = [{
            "source": "Web搜索",
            "title": name,
            "text": search_result[:2000],
            "type": "搜索结果",
        }]
    return results


def format_reviews_for_prompt(reviews_data: Dict[str, List[Dict]]) -> str:
    """将搜索结果格式化为 prompt 文本"""
    parts = []
    total = 0
    for name, reviews in reviews_data.items():
        if not reviews:
            parts.append(f"\n### {name}\n> 未获取到数据\n")
            continue
        parts.append(f"\n### {name} — 搜索数据\n")
        for r in reviews:
            parts.append(f"**[{r.get('type','')} | {r.get('source','')}]**")
            parts.append(f"{r.get('text','')}\n")
            total += 1
    if total == 0:
        return "（未获取到评论数据，请基于模型知识分析）"
    return "\n".join(parts)


if __name__ == "__main__":
    # 快速测试
    print("=== 搜索测试 ===")
    print(web_search("ThruNite Archer 2A C review flashlight"))
    print("\n=== 抓取测试 ===")
    print(web_fetch("https://www.reddit.com/r/flashlight/"))
