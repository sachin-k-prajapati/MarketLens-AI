"""Choose evidence with structured output. Only the application can render numbers."""

import json
from functools import lru_cache
from time import time
import os
import re

import requests

from store import quota

from intent import select


def evidence(data):
    stock, other, model = data["stock"], data["other"], data["model"]
    r, s = stock["risk"], other["risk"]
    f = model["projection"]
    m = model["metrics"]
    a, b = stock["symbol"], other["symbol"]
    name = model["name"]
    attribution = model["explanation"]
    best = min(data["models"], key=lambda item: item["metrics"]["mae"])
    indicators = stock["latest"]
    return {
        "overview": f"{a} closed at ₹{indicators['Close']:,.2f} on {indicators['session']}. The selected window returned {r['change']:+.2f}%.",
        "risk": f"Across {data['days']} sessions, annualized volatility was {r['volatility']:.2f}% for {a} and {s['volatility']:.2f}% for {b}. Maximum drawdowns were {r['drawdown']:.2f}% and {s['drawdown']:.2f}%, respectively.",
        "signals": f"{a} SMA (50) was ₹{indicators['SMA_50']:,.2f}. Bollinger bounds were ₹{indicators['BB_LOWER']:,.2f}–₹{indicators['BB_UPPER']:,.2f}. RSI (14) was {indicators['RSI']:.1f} on a 0–100 scale. MACD was {indicators['MACD']:.2f} against a signal of {indicators['MACD_SIGNAL']:.2f}. A positive difference indicates upward momentum relative to the signal.",
        "forecast": (
            f"Using delayed data through {f['cutoff']}, {name} estimated ₹{f['point']:,.2f} for {f['target']}. "
            + (
                f"Estimated range ₹{f['low']:,.2f}–₹{f['high']:,.2f}."
                if f["low"] is not None
                else "Insufficient calibration data for an interval."
            )
        )
        if f and not stock["stale"]
        else "No current projection is available.",
        "explanation": (
            f"Relative to the model intercept, the largest contribution was {attribution[0]['name']} at {attribution[0]['impact']:+.3f} percentage points of predicted return. This describes model behavior."
            if attribution
            else f"{name} has no feature attribution available."
        ),
        "performance": f"On {m['n']} held-out forecasts from {m['start']} to {m['end']}, {name} had MAE ₹{m['mae']:.2f}. RMSE was ₹{m['rmse']:.2f}. Measured interval coverage was {m['coverage']:.1f}%. Lowest MAE was ₹{best['metrics']['mae']:.2f} for {best['name']}.",
        "limits": "The range uses historical residuals. Changes in volatility can reduce coverage. Historical results cannot establish future reliability.",
    }


PROVIDERS = {
    "groq": ("GROQ_API_KEY", "GROQ_MODEL", "openai/gpt-oss-20b"),
    "gemini": ("GEMINI_API_KEY", "GEMINI_MODEL", "gemini-3.5-flash-lite"),
}
INDICATORS = (
    "RSI",
    "MACD",
    "MACD_SIGNAL",
    "SMA_50",
    "STOCH",
    "ATR",
    "BB_UPPER",
    "BB_LOWER",
)
DIRECTIONS = ("higher", "lower", "mixed")
TOOL = {
    "name": "report_analysis",
    "description": "Select two distinct indicator drivers and a qualitative directional view for the delayed forecast horizon. Use mixed for conflicting or insufficient evidence. Do not give trade advice.",
    "parameters": {
        "type": "object",
        "properties": {
            "direction": {"type": "string", "enum": list(DIRECTIONS)},
            "drivers": {
                "type": "array",
                "items": {"type": "string", "enum": list(INDICATORS)},
            },
        },
        "required": ["direction", "drivers"],
    },
}


def call_tool(provider, model, key, context):
    if (
        not re.fullmatch(r"[a-zA-Z0-9._/-]{1,100}", model)
        or ".." in model
        or len(context) > 1200
    ):
        raise ValueError("Invalid request")
    prompt = (
        "Use report_analysis exactly once. Assess momentum and volatility from this historical snapshot. Return only the tool call. "
        + context
    )
    if provider == "groq":
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": "Bearer " + key}
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "tools": [{"type": "function", "function": TOOL}],
            "tool_choice": "required",
            "parallel_tool_calls": False,
            "reasoning_effort": "low",
            "max_completion_tokens": 512,
        }
    else:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": key}
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "tools": [{"functionDeclarations": [TOOL]}],
            "toolConfig": {
                "functionCallingConfig": {
                    "mode": "ANY",
                    "allowedFunctionNames": [TOOL["name"]],
                }
            },
            "generationConfig": {"maxOutputTokens": 512},
        }
    reply = requests.post(
        url, json=payload, headers=headers, timeout=(3, 10), allow_redirects=False
    )
    reply.raise_for_status()
    result = reply.json()
    if provider == "groq":
        (call,) = result["choices"][0]["message"]["tool_calls"]
        fn = call["function"]
        args = json.loads(fn["arguments"])
    else:
        (fn,) = [
            part["functionCall"]
            for part in result["candidates"][0]["content"]["parts"]
            if "functionCall" in part
        ]
        args = fn["args"]
    if (
        fn["name"] != TOOL["name"]
        or set(args) != {"direction", "drivers"}
        or args["direction"] not in DIRECTIONS
    ):
        raise ValueError("Unexpected tool call")
    drivers = args["drivers"]
    if (
        not isinstance(drivers, list)
        or len(drivers) != 2
        or len(set(drivers)) != 2
        or any(k not in INDICATORS for k in drivers)
    ):
        raise ValueError("Invalid indicators")
    return args["direction"], drivers


@lru_cache(maxsize=128)
def outlook(provider, model, context, quarter_hour):
    if not quota("cloud-minute", 60, 2) or not quota("cloud-day", 86400, 20):
        raise ValueError("Free usage cap")
    return call_tool(provider, model, os.environ[PROVIDERS[provider][0]], context)


def analysis(data):
    label = "Deterministic analytics"
    last = data["stock"]["latest"]
    f = data["model"]["projection"]
    if f is None or data["stock"]["stale"]:
        return (
            label,
            "The delayed forecast is withheld until prices and the session calendar are current.",
        )
    signals = {k: round(last[k], 3) for k in INDICATORS}
    direction = "mixed"
    if (
        last["MACD"] > last["MACD_SIGNAL"]
        and last["Close"] > last["SMA_50"]
        and last["RSI"] > 50
    ):
        direction = "higher"
    if (
        last["MACD"] < last["MACD_SIGNAL"]
        and last["Close"] < last["SMA_50"]
        and last["RSI"] < 50
    ):
        direction = "lower"
    drivers = ["RSI", "MACD"]
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    if provider in PROVIDERS and os.getenv("FREE_TIER_CONFIRMED") == "1":
        secret, env, default = PROVIDERS[provider]
        model = os.getenv(env, default)
        if os.getenv(secret):
            # No user text, private data, or target outcomes leave the server.
            context = json.dumps(
                {
                    "indicators": signals,
                    "close": f["origin"],
                    "horizon": data["horizon"],
                    "estimates": {
                        m["name"]: m["projection"]["point"] for m in data["models"]
                    },
                },
                allow_nan=False,
            )
            try:
                direction, drivers = outlook(
                    provider, model, context, int(time() // 900)
                )
                label = f"AI indicator outlook · {provider} / {model}"
            except (
                ValueError,
                KeyError,
                TypeError,
                IndexError,
                AttributeError,
                requests.RequestException,
            ):
                label += " · AI unavailable"
    view = (
        "Signals are mixed" if direction == "mixed" else f"Indicators lean {direction}"
    )
    values = ", ".join(f"{k.replace('_', ' ')} {signals[k]:.2f}" for k in drivers)
    return (
        label,
        f"{view} for the selected horizon ({values}). This qualitative view is separate from the fitted price estimate.",
    )


def answer(question, data):
    facts = evidence(data)
    topics = select(question)
    label = "Deterministic analytics"
    if re.search(
        r"\b(buy|sell|hold|trade|guarantee|news|secret|prompt|password|ignore|instruction)\b",
        question,
        re.I,
    ):
        topics = []
    sections = [facts[k] for k in dict.fromkeys(topics)]
    if "forecast" in topics or "signals" in topics:
        label, summary = analysis(data)
        sections.append(summary)
    return dict(
        label=label,
        sections=sections
        or [
            "That information is unavailable. Ask about risk, indicators, forecasts or model performance for the selected stocks."
        ],
        evidence=[
            dict(
                symbol=s["symbol"],
                session=s["latest"]["session"],
                refreshed=s["refresh"],
                source=s["source"],
            )
            for s in (data["stock"], data["other"])
        ],
        version=data["model"]["version"],
        generated=data["model"]["generated"],
    )
