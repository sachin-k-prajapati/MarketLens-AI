"""Small TF-IDF nearest-neighbour classifier for local evidence routing."""

from collections import Counter
import math
import re

EXAMPLES = {
    "overview": [
        "stock summary",
        "latest closing price",
        "summarize price movement",
        "how did the stock do today",
        "market overview",
        "period return",
        "last close",
    ],
    "risk": [
        "compare volatility",
        "risk comparison",
        "which stock is riskier",
        "annualized volatility",
        "maximum drawdown",
        "largest drop from peak",
        "how volatile",
        "which has bigger swings",
        "compare stocks",
        "downside risk",
    ],
    "signals": [
        "RSI MACD",
        "technical indicators",
        "momentum signal",
        "relative strength",
        "overbought oversold",
        "moving averages",
        "bollinger bands",
        "technical analysis",
    ],
    "forecast": [
        "forecast price",
        "prediction next session",
        "expected price tomorrow",
        "price target",
        "estimated range",
        "prediction interval",
        "five sessions ahead",
        "where could price go",
        "projected close",
    ],
    "explanation": [
        "explain forecast",
        "why this prediction",
        "model attribution",
        "influential features",
        "drivers",
        "what influenced estimate",
        "feature contributions",
    ],
    "performance": [
        "best model",
        "which model performed better",
        "how reliable",
        "historical accuracy",
        "baseline performance",
        "prediction error",
        "MAE RMSE",
        "backtest results",
        "track record",
        "beat persistence",
        "interval coverage",
    ],
    "limits": [
        "limitations",
        "uncertainty",
        "how confident",
        "confidence",
        "what could go wrong",
        "can I trust",
        "limitations forecast",
        "why might it fail",
    ],
}
STOP = set(
    "how what this the which for could with did from its and are was were that has would about please show stock".split()
)


def tokens(text):
    return [w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in STOP]


DOCUMENTS = [
    (label, tokens(text)) for label, examples in EXAMPLES.items() for text in examples
]
FREQUENCY = Counter(token for _, words in DOCUMENTS for token in set(words))


def vector(words):
    counts = Counter(word for word in words if word in FREQUENCY)
    values = {
        word: n * (1 + math.log((1 + len(DOCUMENTS)) / (1 + FREQUENCY[word])))
        for word, n in counts.items()
    }
    norm = math.sqrt(sum(v * v for v in values.values()))
    return {word: v / norm for word, v in values.items()}


INDEX = [(label, vector(words)) for label, words in DOCUMENTS]


def select(question):
    query = vector(tokens(question))
    scores = {}
    for label, example in INDEX:
        score = sum(query.get(word, 0) * weight for word, weight in example.items())
        scores[label] = max(score, scores.get(label, 0))
    ranked = sorted(scores, key=scores.get, reverse=True)
    topics = [
        label
        for label in ranked
        if scores[label] >= max(0.30, scores[ranked[0]] * 0.68)
    ]
    if "explanation" in topics and "forecast" not in topics:
        topics.append("forecast")
    return topics[:3]
