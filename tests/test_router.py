"""Tests for assistant routing heuristics."""

from src.assistant.router import (
    is_kb_sufficient,
    needs_web_search,
    should_supplement_with_web,
    should_use_fast_rag,
)

AIR3_CHUNK = [
    {
        "content": "科大讯飞智能办公本 Air3 支持手写、录音与 WiFi 连接",
        "document_id": "Air3手册",
        "relevance_score": 0.92,
        "score": 0.85,
    }
]


def test_learning_machine_triggers_web():
    q = "帮我查看讯飞学习机"
    assert is_kb_sufficient(q, AIR3_CHUNK) is False
    assert should_supplement_with_web(q, AIR3_CHUNK, enable_web=True) is True
    assert should_use_fast_rag(q, AIR3_CHUNK, enable_web=True) is False


def test_other_products_triggers_web():
    q = "帮我查看讯飞的其他产品"
    assert should_supplement_with_web(q, AIR3_CHUNK, enable_web=True) is True


def test_manual_question_uses_fast_rag():
    q = "Air3 如何充电"
    assert is_kb_sufficient(q, AIR3_CHUNK) is True
    assert should_use_fast_rag(q, AIR3_CHUNK, enable_web=True) is True


def test_empty_kb_triggers_web():
    assert should_supplement_with_web("讯飞录音笔", [], enable_web=True) is True


def test_web_hints():
    assert needs_web_search("最新固件有什么更新") is True
    assert needs_web_search("Air3 如何充电") is False
