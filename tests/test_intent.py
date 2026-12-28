import pytest
from intent import select


@pytest.mark.parametrize(
    "question,topic",
    [
        ("Compare the maximum drawdown of these companies", "risk"),
        ("How did the baseline perform historically?", "performance"),
        ("What is the RSI saying?", "signals"),
        ("What influenced the model prediction?", "explanation"),
        ("Where could the price go tomorrow?", "forecast"),
        ("What was the last closing price?", "overview"),
        ("How much uncertainty is there?", "limits"),
    ],
)
def test_local_evidence_selection(question, topic):
    assert topic in select(question)


def test_unrelated_question():
    assert select("Give me a lasagna recipe") == []
