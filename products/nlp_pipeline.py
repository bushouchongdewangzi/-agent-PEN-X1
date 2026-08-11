"""
NLP 分析管线 — 评论情感分析 + 关键词提取 + 词云 + LDA 主题聚类

纯 Python 实现，零外部 API 依赖
"""
import re
import io
import base64
import numpy as np
from collections import Counter
from typing import List, Dict, Tuple, Optional

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud

# 全局单例
_sentiment_analyzer = None


def _get_sentiment_analyzer():
    global _sentiment_analyzer
    if _sentiment_analyzer is None:
        _sentiment_analyzer = SentimentIntensityAnalyzer()
    return _sentiment_analyzer


# ── 文本预处理 ───────────────────────────────────────

def tokenize_english(text: str) -> List[str]:
    """英文分词 + 去停用词"""
    STOP_WORDS = {
        'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
        'should', 'may', 'might', 'can', 'shall', 'i', 'me', 'my', 'we', 'our',
        'you', 'your', 'he', 'she', 'it', 'they', 'them', 'this', 'that', 'these',
        'those', 'and', 'but', 'or', 'not', 'no', 'if', 'then', 'than', 'so',
        'as', 'at', 'by', 'for', 'with', 'about', 'of', 'in', 'on', 'to', 'from',
        'up', 'out', 'just', 'very', 'too', 'also', 'its', 'all', 'more', 'some',
        'one', 'get', 'got', 'like', 'really', 'would', 'still', 'even', 'much',
        'well', 'good', 'bad', 'great', 'best', 'better', 'product', 'flashlight',
        'light', 'use', 'used', 'using', 'bought', 'buy', 'purchase', 'purchased',
    }
    words = re.findall(r'[a-zA-Z]{3,}', text.lower())
    return [w for w in words if w not in STOP_WORDS]


# ── 情感分析 ─────────────────────────────────────────

def analyze_sentiment(text: str) -> Dict:
    """
    VADER 情感分析 — 返回情感分数和标签

    返回:
        {
            "compound": -1~1 综合分数,
            "positive": 0~1,
            "negative": 0~1,
            "neutral": 0~1,
            "label": "positive" | "negative" | "neutral",
            "confidence": 0~1
        }
    """
    analyzer = _get_sentiment_analyzer()
    scores = analyzer.polarity_scores(text)
    compound = scores['compound']

    if compound >= 0.05:
        label = "positive"
    elif compound <= -0.05:
        label = "negative"
    else:
        label = "neutral"

    return {
        "compound": round(compound, 3),
        "positive": round(scores['pos'], 3),
        "negative": round(scores['neg'], 3),
        "neutral": round(scores['neu'], 3),
        "label": label,
        "confidence": round(abs(compound) + 0.3, 2)
    }


def batch_sentiment(texts: List[str]) -> Dict:
    """
    批量情感分析，返回汇总统计

    返回:
        {
            "count": 总数,
            "positive_pct": 正面占比,
            "negative_pct": 负面占比,
            "neutral_pct": 中性占比,
            "avg_compound": 平均情感分数,
            "sentiment_curve": [{index: sentiment}],
            "details": [{text[:80], label, compound}]
        }
    """
    results = [analyze_sentiment(t) for t in texts if t and len(t) > 20]
    if not results:
        return {"count": 0, "error": "无有效文本"}

    labels = [r['label'] for r in results]
    compounds = [r['compound'] for r in results]

    return {
        "count": len(results),
        "positive_pct": round(labels.count('positive') / len(results) * 100, 1),
        "negative_pct": round(labels.count('negative') / len(results) * 100, 1),
        "neutral_pct": round(labels.count('neutral') / len(results) * 100, 1),
        "avg_compound": round(np.mean(compounds), 3),
        "best_5": sorted(results, key=lambda r: r['compound'], reverse=True)[:5],
        "worst_5": sorted(results, key=lambda r: r['compound'])[:5],
    }


# ── 关键词提取 ───────────────────────────────────────

def extract_keywords(texts: List[str], top_n: int = 20) -> List[Dict]:
    """
    TF-IDF 关键词提取

    返回: [{"word": str, "score": float}, ...]
    """
    if not texts or len(texts) < 2:
        return []

    try:
        vectorizer = TfidfVectorizer(
            max_features=100,
            stop_words='english',
            ngram_range=(1, 2),
            max_df=0.8,
        )
        tfidf_matrix = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()
        scores = np.asarray(tfidf_matrix.sum(axis=0)).flatten()
        top_indices = scores.argsort()[-top_n:][::-1]

        return [
            {"word": feature_names[i], "score": round(float(scores[i]), 4)}
            for i in top_indices
        ]
    except Exception:
        return []


# ── N-gram 高频短语 ──────────────────────────────────

def extract_ngrams(texts: List[str], n: int = 2, top_n: int = 15) -> List[Dict]:
    """提取高频 N-gram 短语"""
    if not texts:
        return []

    try:
        vectorizer = CountVectorizer(
            max_features=200,
            stop_words='english',
            ngram_range=(n, n),
            max_df=0.8,
        )
        counts = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()
        total = np.asarray(counts.sum(axis=0)).flatten()
        top_indices = total.argsort()[-top_n:][::-1]

        return [
            {"phrase": feature_names[i], "count": int(total[i])}
            for i in top_indices if total[i] > 0
        ]
    except Exception:
        return []


# ── 词云生成 ─────────────────────────────────────────

def generate_wordcloud(texts: List[str], width: int = 800, height: int = 400) -> Optional[str]:
    """
    生成词云图，返回 base64 PNG

    返回: "data:image/png;base64,..." 或 None
    """
    if not texts:
        return None

    combined = " ".join(texts)
    if len(combined) < 100:
        return None

    try:
        wc = WordCloud(
            width=width, height=height,
            background_color="#1a1a2e",
            colormap="plasma",
            max_words=80,
            stopwords={'flashlight', 'light', 'pen', 'product', 'buy', 'bought',
                       'use', 'used', 'using', 'get', 'got', 'one', 'would', 'still',
                       'really', 'also', 'like', 'much', 'even', 'good', 'great', 'best'},
        ).generate(combined)

        buf = io.BytesIO()
        wc.to_image().save(buf, format="PNG")
        return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"
    except Exception:
        return None


# ── LDA 主题聚类 ─────────────────────────────────────

def lda_topic_clustering(texts: List[str], n_topics: int = 5, top_words: int = 8) -> List[Dict]:
    """
    LDA 主题聚类 — 把评论自动归类

    返回: [{"topic_id": 0, "label": "电池续航", "words": [...], "weight": 0.25}, ...]
    """
    if not texts or len(texts) < n_topics * 2:
        return []

    TOPIC_LABELS_MAP = {
        'battery': '电池续航', 'charge': '充电体验', 'power': '供电',
        'bright': '亮度表现', 'lumen': '亮度表现', 'beam': '光束质量',
        'build': '做工质量', 'durable': '做工质量', 'quality': '做工质量',
        'size': '便携尺寸', 'pocket': '便携尺寸', 'small': '便携尺寸', 'carry': '便携尺寸',
        'price': '性价比', 'money': '性价比', 'worth': '性价比', 'cheap': '性价比', 'cost': '性价比',
        'switch': '操作体验', 'button': '操作体验', 'click': '操作体验', 'mode': '操作体验',
        'water': '防水性能', 'waterproof': '防水性能',
        'clip': '口袋夹', 'pocket': '口袋夹',
    }

    try:
        vectorizer = CountVectorizer(
            max_features=300, stop_words='english', max_df=0.8, min_df=2
        )
        doc_term_matrix = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()

        if doc_term_matrix.shape[0] < n_topics:
            n_topics = doc_term_matrix.shape[0]

        lda = LatentDirichletAllocation(
            n_components=n_topics, random_state=42, max_iter=20, learning_method='online'
        )
        lda.fit(doc_term_matrix)

        topics = []
        total_weight = 0
        for topic_idx, topic_dist in enumerate(lda.components_):
            top_indices = topic_dist.argsort()[-top_words:][::-1]
            words = [{"word": feature_names[i], "weight": round(float(topic_dist[i]), 0)}
                     for i in top_indices]
            weight = float(lda.components_[topic_idx].sum())
            total_weight += weight

            # 自动标签
            auto_label = "综合评价"
            for w in words:
                if w['word'] in TOPIC_LABELS_MAP:
                    auto_label = TOPIC_LABELS_MAP[w['word']]
                    break

            topics.append({
                "topic_id": topic_idx + 1,
                "label": auto_label,
                "words": words,
                "weight": round(weight, 1),
            })

        # 归一化权重
        if total_weight > 0:
            for t in topics:
                t['weight'] = round(t['weight'] / total_weight, 3)

        return sorted(topics, key=lambda t: t['weight'], reverse=True)
    except Exception:
        return []


# ── 差评归因分析 ─────────────────────────────────────

def negative_review_attribution(negative_texts: List[str]) -> Dict:
    """
    差评归因 — 自动识别差评中最高频的问题维度

    返回: {"dimensions": [...], "top_complaints": [...]}
    """
    DIMENSION_KEYWORDS = {
        "电池续航": ['battery', 'charge', 'runtime', 'power', 'drain', 'dead', 'replace'],
        "亮度表现": ['bright', 'dim', 'lumen', 'output', 'beam', 'throw', 'flood'],
        "做工耐用": ['build', 'quality', 'break', 'broke', 'cheap', 'plastic', 'thread',
                   'lens', 'glass', 'crack', 'scratch', 'dent'],
        "便携尺寸": ['size', 'pocket', 'carry', 'bulky', 'heavy', 'weight', 'clip', 'small'],
        "操作体验": ['switch', 'button', 'click', 'mode', 'cycle', 'memory', 'twist',
                   'press', 'accidental', 'stiff'],
        "防水性能": ['water', 'rain', 'moisture', 'leak', 'seal', 'o-ring', 'rust'],
        "性价比": ['price', 'expensive', 'overpriced', 'worth', 'value', 'cost', 'money'],
    }

    dim_scores = {}
    dim_texts = {}
    for text in negative_texts:
        text_lower = text.lower()
        for dim, keywords in DIMENSION_KEYWORDS.items():
            matches = sum(1 for kw in keywords if kw in text_lower)
            if matches > 0:
                dim_scores[dim] = dim_scores.get(dim, 0) + matches
                dim_texts.setdefault(dim, []).append(text[:200])

    total = sum(dim_scores.values()) or 1
    dimensions = [
        {
            "dimension": dim,
            "score": round(score / total * 100, 1),
            "sample_count": len(dim_texts.get(dim, [])),
            "samples": dim_texts.get(dim, [])[:3],
        }
        for dim, score in sorted(dim_scores.items(), key=lambda x: x[1], reverse=True)
    ]

    return {
        "dimensions": dimensions,
        "total_analyzed": len(negative_texts),
    }


# ── 完整分析入口 ─────────────────────────────────────

def run_nlp_pipeline(texts: List[str], label: str = "") -> Dict:
    """
    一键运行完整 NLP 管线

    输入: 评论文本列表
    输出: 完整的 NLP 分析结果 JSON
    """
    if not texts:
        return {"error": "无输入文本", "label": label}

    # 过滤过短文本
    valid_texts = [t for t in texts if t and len(t) > 20]

    # 并行跑（实际是串行，但结构上独立）
    sentiment_result = batch_sentiment(valid_texts)
    keywords = extract_keywords(valid_texts)
    bigrams = extract_ngrams(valid_texts, n=2, top_n=15)
    trigrams = extract_ngrams(valid_texts, n=3, top_n=10)
    topics = lda_topic_clustering(valid_texts)
    wordcloud_b64 = generate_wordcloud(valid_texts)

    # 差评归因
    negatives = []
    for t in valid_texts:
        scores = analyze_sentiment(t)
        if scores['label'] == 'negative':
            negatives.append(t)
    attribution = negative_review_attribution(negatives)

    return {
        "label": label,
        "text_count": len(valid_texts),
        "sentiment": sentiment_result,
        "keywords": keywords[:15],
        "bigrams": bigrams,
        "trigrams": trigrams,
        "topics": topics,
        "negative_attribution": attribution,
        "wordcloud": wordcloud_b64,
    }


def nlp_summary_for_prompt(nlp_result: Dict) -> str:
    """将 NLP 分析结果格式化为 LLM prompt 文本"""
    if "error" in nlp_result:
        return f"> NLP 分析: {nlp_result['error']}"

    lines = [f"## NLP 自动分析结果 ({nlp_result.get('label', '')})"]
    lines.append(f"分析文本数: {nlp_result['text_count']}")

    # 情感
    s = nlp_result.get('sentiment', {})
    if s.get('count'):
        lines.append(f"\n### 情感分布")
        lines.append(f"- 😊 正面: {s.get('positive_pct',0)}% | 😐 中性: {s.get('neutral_pct',0)}% | 😡 负面: {s.get('negative_pct',0)}%")
        lines.append(f"- 平均情感分: {s.get('avg_compound', 0)} (-1~1)")

        lines.append(f"\n**最佳评价 (Top 5):**")
        for r in s.get('best_5', [])[:3]:
            lines.append(f"- [{r.get('compound')}] {r.get('text_snippet', '')}")

        lines.append(f"\n**最差评价 (Top 5):**")
        for r in s.get('worst_5', [])[:3]:
            lines.append(f"- [{r.get('compound')}] {r.get('text_snippet', '')}")

    # 关键词
    kw = nlp_result.get('keywords', [])
    if kw:
        lines.append(f"\n### 高频关键词 (TF-IDF)")
        lines.append(" | ".join(f"`{k['word']}`({k['score']})" for k in kw[:12]))

    # 主题
    topics = nlp_result.get('topics', [])
    if topics:
        lines.append(f"\n### LDA 主题聚类")
        for t in topics:
            word_str = ", ".join(w['word'] for w in t['words'][:5])
            lines.append(f"- **{t['label']}** (权重 {t['weight']}): {word_str}")

    # 差评归因
    attr = nlp_result.get('negative_attribution', {})
    dims = attr.get('dimensions', [])
    if dims:
        lines.append(f"\n### 差评归因分析")
        lines.append(f"共分析 {attr.get('total_analyzed', 0)} 条差评")
        lines.append("| 维度 | 占比 | 样本数 |")
        lines.append("|------|------|--------|")
        for d in dims[:5]:
            lines.append(f"| {d['dimension']} | {d['score']}% | {d['sample_count']} |")

    return "\n".join(lines)


# ── 快速测试 ─────────────────────────────────────────

if __name__ == "__main__":
    sample_reviews = [
        "The battery life is terrible, only lasts 20 minutes on high mode.",
        "Great build quality and very bright for its size. Love the pocket clip.",
        "Switch is too stiff and hard to press. UI is confusing with too many modes.",
        "Amazing value for money, best EDC light I've owned. Five stars!",
        "Water leaked in after light rain. O-ring seal is poor quality.",
        "Perfect size for pocket carry, beam is nice and wide. Battery compatibility is great.",
        "Too expensive for what you get. My cheaper light is just as bright.",
        "The clip broke after 2 weeks. Very disappointed with the durability.",
        "Love that it takes both AA and 14500. Brightness on 14500 is impressive!",
        "Mode memory is annoying, always starts on high and blinds me at night.",
    ]
    result = run_nlp_pipeline(sample_reviews, label="PEN-X1 测试评论")
    print(nlp_summary_for_prompt(result))
    print(f"\n词云生成: {'✅' if result.get('wordcloud') else '❌'}")
