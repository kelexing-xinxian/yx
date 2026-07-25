#!/usr/bin/env python3
"""Gradio Web UI — universal hardware manual RAG knowledge base.
Optimized: dark mode, keyboard shortcuts, health check, batch upload, enhanced UX.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (  # noqa: E402
    AGENT_CHAT_STRATEGY,
    AGENT_CHAT_TOP_K,
    AGENT_DEFAULT_PARADIGM,
    AGENT_ENABLE_WEB,
    EXCLUDE_TEST_DOCS_DEFAULT,
    GRADIO_SERVER_PORT,
    GRADIO_SHARE,
    RAG_TOP_K,
    SEARCH_PAGE_SIZE,
    ensure_dirs,
)

ensure_dirs()

logger = logging.getLogger(__name__)

import gradio as gr  # noqa: E402

from src.document_parser.mineru_client import MinerUError  # noqa: E402
from src.pipeline.file_types import format_hint, gradio_file_types
from src.pipeline.ingest import IngestPipeline, document_id_from_source  # noqa: E402
from src.rag.retriever import RAGRetriever  # noqa: E402
from src.assistant.hardware_assistant import HardwareAssistant  # noqa: E402
from src.assistant.paradigms import PARADIGM_LABELS  # noqa: E402
from src.llm.deepseek_client import DeepSeekClient  # noqa: E402
from src.storage.document_catalog import DocumentCatalog  # noqa: E402
from src.storage.mysql_store import MySQLStore  # noqa: E402
from src.services.cache_manager import invalidate_caches  # noqa: E402

retriever = RAGRetriever()
pipeline = IngestPipeline(store=retriever.store)
catalog = DocumentCatalog()
_assistant: HardwareAssistant | None = None

CHAT_EXAMPLES = [
    "Air3 如何充电？",
    "X5 Pro 支持哪些功能？",
    "蓝牙耳机 Air2 怎么配对？",
    "如何恢复出厂设置？",
    "科大讯飞智能办公本最新固件有什么更新？",
    "对比一下智能办公本和普通平板的优缺点",
]


def _get_assistant() -> HardwareAssistant:
    global _assistant
    if _assistant is None:
        _assistant = HardwareAssistant(retriever=retriever, catalog=catalog)
    return _assistant

CSS_PATH = PROJECT_ROOT / "frontend" / "theme.css"
CUSTOM_CSS = CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.exists() else ""

SEARCH_EXAMPLES = [
    "如何充电",
    "WiFi 连接",
    "恢复出厂设置",
    "按键功能",
    "安全注意事项",
]

# ---------- JS: theme, typewriter & micro-interactions ----------
_JS_HEAD = r"""
<script>
;(function() {
  var key = 'rag_theme';
  var verKey = 'rag_theme_ver';
  var currentVer = 'v10-search-doc';
  if (localStorage.getItem(verKey) !== currentVer) {
    localStorage.setItem(key, 'light');
    localStorage.setItem(verKey, currentVer);
  }
  var saved = localStorage.getItem(key);
  var theme = saved || 'light';
  document.documentElement.setAttribute('data-theme', theme);
  if (!saved) localStorage.setItem(key, 'light');

  function setToggleIcon() {
    var isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    var btn = document.querySelector('button.theme-toggle');
    if (btn) btn.setAttribute('data-mode', isDark ? 'light' : 'dark');
  }

  window.toggleTheme = function() {
    var isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    var next = isDark ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem(key, next);
    setToggleIcon();
  };

  function initTypewriter() {
    var chat = document.querySelector('.typewriter-chat');
    if (!chat || chat.dataset.twReady) return;
    chat.dataset.twReady = '1';
    var lastLen = 0;
    var observer = new MutationObserver(function() {
      var bubbles = chat.querySelectorAll('.message.bot, .message.assistant, [data-role="assistant"]');
      if (!bubbles.length) return;
      var last = bubbles[bubbles.length - 1];
      var textEl = last.querySelector('.prose, .markdown, p, .bot');
      if (!textEl) textEl = last;
      var full = textEl.textContent || '';
      if (full.length <= lastLen || full.length < 8) { lastLen = full.length; return; }
      lastLen = full.length;
      var shown = '';
      var i = 0;
      textEl.textContent = '';
      textEl.classList.add('typing');
      var timer = setInterval(function() {
        if (i >= full.length) { clearInterval(timer); textEl.classList.remove('typing'); return; }
        shown += full.charAt(i++);
        textEl.textContent = shown;
      }, 12);
    });
    observer.observe(chat, { childList: true, subtree: true, characterData: true });
  }

  function initSegmentControl() {
    document.querySelectorAll('.segment-control').forEach(function(group) {
      if (group.dataset.segReady) return;
      group.dataset.segReady = '1';
      var wrap = group.querySelector('.wrap') || group.querySelector('fieldset') || group;
      if (!wrap) return;
      function sync() {
        var labels = wrap.querySelectorAll('label');
        labels.forEach(function(l) {
          if (l.querySelector('input:checked') || l.classList.contains('selected')) {
            l.style.setProperty('color', '#fff', 'important');
            l.style.setProperty('font-weight', '600', 'important');
          } else {
            l.style.setProperty('color', '', '');
            l.style.setProperty('font-weight', '', '');
          }
        });
      }
      wrap.addEventListener('click', function() { setTimeout(sync, 40); });
      new MutationObserver(sync).observe(wrap, { attributes: true, subtree: true });
      setTimeout(sync, 300);
    });
  }

  document.addEventListener('keydown', function(e) {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      var btn = document.querySelector('button#search-btn');
      if (btn) btn.click();
    }
  });

  document.addEventListener('click', function(e) {
    var item = e.target.closest('.history-item');
    if (!item) return;
    var query = item.getAttribute('data-query');
    if (!query) return;
    var box = document.querySelector('#search-input textarea, #search-input input');
    if (!box) return;
    box.value = query;
    box.dispatchEvent(new Event('input', { bubbles: true }));
    box.focus();
    var searchBtn = document.querySelector('button#search-btn');
    if (searchBtn) setTimeout(function() { searchBtn.click(); }, 120);
  });

  function initRipple() {
    document.addEventListener('click', function(e) {
      var btn = e.target.closest('button');
      if (!btn || btn.disabled) return;
      var rect = btn.getBoundingClientRect();
      var ripple = document.createElement('span');
      ripple.className = 'ripple';
      var size = Math.max(rect.width, rect.height);
      ripple.style.width = ripple.style.height = size + 'px';
      ripple.style.left = (e.clientX - rect.left - size / 2) + 'px';
      ripple.style.top = (e.clientY - rect.top - size / 2) + 'px';
      btn.appendChild(ripple);
      setTimeout(function() { ripple.remove(); }, 600);
    });
  }

  function transformCitePills(root) {
    var scope = root || document;
    scope.querySelectorAll('.agent-chatbot .message.bot, .agent-chatbot .message.assistant, .agent-chatbot [data-testid="bot"]').forEach(function(msg) {
      var el = msg.querySelector('.prose, .markdown, .message-content') || msg;
      if (!el || el.dataset.citesDone) return;
      var text = el.textContent || '';
      if (!/\[\d+\]/.test(text)) return;
      el.innerHTML = text.replace(/\[(\d+)\]/g, function(_, n) {
        return '<span class="cite-pill" data-ref="' + n + '" role="button" tabindex="0">' + n + '</span>';
      });
      el.dataset.citesDone = '1';
    });
  }

  document.addEventListener('click', function(e) {
    var pill = e.target.closest('.cite-pill');
    if (!pill) return;
    var ref = pill.getAttribute('data-ref');
    var target = document.getElementById('ref-' + ref);
    if (target) {
      var panel = target.closest('.cite-panel-v2, .cite-list');
      if (panel) panel.scrollTop = Math.max(0, target.offsetTop - panel.offsetTop - 8);
      document.querySelectorAll('.cite-card-v2.highlight').forEach(function(el) {
        el.classList.remove('highlight');
      });
      target.classList.add('highlight');
      target.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      setTimeout(function() { target.classList.remove('highlight'); }, 2200);
    }
  });

  document.addEventListener('keydown', function(e) {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    var pill = e.target.closest('.cite-pill');
    if (!pill) return;
    e.preventDefault();
    pill.click();
  });

  function initSearchLoading() {
    var searchBtn = document.querySelector('#search-btn');
    if (!searchBtn || searchBtn.dataset.loadReady) return;
    searchBtn.dataset.loadReady = '1';
    searchBtn.addEventListener('click', function() {
      var panel = document.querySelector('.search-panel');
      if (panel) panel.classList.add('is-searching');
    });
    var resultBox = document.querySelector('.search-panel');
    if (resultBox) {
      new MutationObserver(function() {
        if (resultBox.querySelector('.search-result-item, .search-error')) {
          resultBox.classList.remove('is-searching');
        }
      }).observe(resultBox, { childList: true, subtree: true });
    }
  }

  function initUploadDropzone() {
    document.querySelectorAll('.upload-dropzone').forEach(function(zone) {
      if (zone.dataset.dzReady) return;
      zone.dataset.dzReady = '1';
      zone.addEventListener('dragover', function(e) { e.preventDefault(); zone.classList.add('drag-over'); });
      zone.addEventListener('dragleave', function() { zone.classList.remove('drag-over'); });
      zone.addEventListener('drop', function() { zone.classList.remove('drag-over'); });
    });
  }

  function initSearchUX() {
    initSegmentControl();
    initRipple();
    initSearchLoading();
    initUploadDropzone();
    setTimeout(function() { transformCitePills(); }, 800);
    new MutationObserver(function() { transformCitePills(); }).observe(document.body, { childList: true, subtree: true });
  }

  document.addEventListener('DOMContentLoaded', function() {
    setToggleIcon();
    initSearchUX();
  });
  if (document.readyState !== 'loading') {
    setToggleIcon();
    setTimeout(initSearchUX, 600);
  }

  window.toggleAdvancedDrawer = function() {
    document.querySelectorAll('.advanced-drawer').forEach(function(el) {
      el.classList.toggle('is-collapsed');
    });
  };
})();
</script>
"""


# ============ Helper functions ============

def _escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _section(title: str, *, subtitle: str = "") -> str:
    sub = f'<div class="section-subtitle">{_escape_html(subtitle)}</div>' if subtitle else ""
    return f'<div class="section-head"><div class="section-title">{title}</div>{sub}</div>'


def _search_help_html() -> str:
    return (
        '<div class="help-panel">'
        '<div class="help-item"><span class="help-num">1</span>'
        "<div><strong>上传文档</strong><p>支持 PDF、Word、PPT、Excel、图片、HTML、Markdown、TXT</p></div></div>"
        '<div class="help-item"><span class="help-num">2</span>'
        "<div><strong>检索策略</strong><p>自动路由、标准向量、HyDE、查询重写、多查询扩展</p></div></div>"
        '<div class="help-item"><span class="help-num">3</span>'
        "<div><strong>重排与快捷键</strong><p>启用重排可融合初排与精排分数；<code>Ctrl+Enter</code> 快速检索</p></div></div>"
        "</div>"
    )


def _empty_state(title: str, desc: str = "", *, thinking: bool = False) -> str:
    desc_html = f'<p class="empty-desc">{_escape_html(desc)}</p>' if desc else ""
    loader = (
        '<div class="thinking-dots"><span></span><span></span><span></span></div>'
        if thinking
        else '<div class="empty-state-icon"></div>'
    )
    return (
        f'<div class="empty-state">'
        f"{loader}"
        f'<p class="empty-title">{_escape_html(title)}</p>'
        f"{desc_html}</div>"
    )


def _ai_status_indicator(online: bool) -> str:
    state = "online" if online else "offline"
    label = "LangChain 就绪" if online else "模型未配置"
    return (
        f'<div class="ai-status-indicator {state}">'
        f'<span class="ai-breathe"></span>'
        f'<span class="ai-label">{label}</span>'
        f"</div>"
    )


def _agent_status_html(online: bool, extra: str = "") -> str:
    if online:
        extra_html = f'<span class="status-extra">{_escape_html(extra)}</span>' if extra else ""
        return (
            f'<div class="status-bar online">'
            f'<span class="status-dot ok"></span>'
            f'<span class="status-text">LangChain 智能体在线 · 知识库 + 联网</span>'
            f"{extra_html}</div>"
        )
    return (
        '<div class="status-bar offline">'
        '<span class="status-dot warn"></span>'
        '<span class="status-text">请在 .env 配置 DEEPSEEK_API_KEY 后重启服务</span>'
        "</div>"
    )


def _format_agent_trace_html(
    paradigm_label: str,
    trace: list[dict],
    plan: list[dict] | None = None,
    reflection: str = "",
    *,
    loading: bool = False,
) -> str:
    """Render tool-call trace / plan / reflection for the agent side panel."""
    if loading:
        return (
            '<div class="agent-trace-panel trace-loading">'
            '<div class="thinking-dots"><span></span><span></span><span></span></div>'
            '<div class="trace-paradigm">正在检索知识库并生成回答…</div>'
            "</div>"
        )

    parts = [
        '<div class="agent-trace-panel">',
        f'<div class="trace-paradigm">范式：{_escape_html(paradigm_label or "—")}</div>',
    ]

    if plan:
        parts.append('<div class="trace-section-title">执行计划</div><ol class="trace-plan">')
        for step in plan:
            action = _escape_html(str(step.get("action", "")))
            goal = _escape_html(str(step.get("goal", "")))
            parts.append(f"<li><strong>{action}</strong> — {goal}</li>")
        parts.append("</ol>")

    if trace:
        parts.append('<div class="trace-section-title">工具轨迹</div>')
        for i, t in enumerate(trace, 1):
            tool = _escape_html(str(t.get("tool", "")))
            inp = _escape_html(str(t.get("input", ""))[:120])
            out = _escape_html(str(t.get("output", ""))[:180])
            parts.append(
                f'<div class="trace-step">'
                f'<div class="trace-step-head">#{i} {tool}</div>'
                f'<div class="trace-step-in">输入：{inp}</div>'
                f'<div class="trace-step-out">观察：{out}{"…" if len(str(t.get("output", ""))) > 180 else ""}</div>'
                f"</div>"
            )
    else:
        parts.append('<div class="trace-empty">回答后将展示工具调用轨迹</div>')

    if reflection:
        parts.append('<div class="trace-section-title">反思质检</div>')
        parts.append(f'<pre class="trace-reflection">{_escape_html(reflection[:600])}</pre>')

    parts.append("</div>")
    return "".join(parts)


def _health_status_dot(ok: bool) -> str:
    return f'<span class="status-dot {"ok" if ok else "error"}"></span>'


def _sparkline_svg(seed: int, stroke: str = "#06b6d4") -> str:
    import random

    r = random.Random(seed)
    w, h = 72, 28
    pts = [r.randint(6, h - 6) for _ in range(8)]
    coords = " ".join(f"{i * (w / 7):.1f},{h - v}" for i, v in enumerate(pts))
    return (
        f'<svg class="stat-sparkline" viewBox="0 0 {w} {h}" width="{w}" height="{h}" aria-hidden="true">'
        f'<polyline fill="none" stroke="{stroke}" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round" points="{coords}"/></svg>'
    )


def _linear_icon(kind: str) -> str:
    icons = {
        "doc": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M7 4h7l3 3v13H7z"/><path d="M14 4v4h4"/></svg>',
        "chunk": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg>',
        "cat": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 6h16M4 12h10M4 18h14"/></svg>',
        "dim": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="8"/><path d="M12 8v8M8 12h8"/></svg>',
    }
    return f'<span class="stat-icon">{icons.get(kind, icons["doc"])}</span>'


def _stat_card_html(label: str, value: str | int, kind: str, seed: int) -> str:
    return (
        f'<div class="stat-card-pro">'
        f'{_linear_icon(kind)}'
        f'<div class="stat-card-body">'
        f'<div class="stat-card-value">{value}</div>'
        f'<div class="stat-card-label">{label}</div>'
        f"</div>"
        f"{_sparkline_svg(seed)}"
        f"</div>"
    )


def _build_doc_tree_html() -> str:
    docs = retriever.list_documents()
    if docs:
        catalog.sync_from_store(docs)
    summary = catalog.summary()
    if not summary["categories"]:
        return _empty_state("暂无文档", "上传后将按类别展示文档树")
    parts = ['<div class="doc-tree">']
    for cat in catalog.list_categories():
        cat_docs = summary["categories"].get(cat, [])
        if not cat_docs:
            continue
        chunk_sum = sum(d.get("chunk_count", 0) for d in cat_docs)
        parts.append(f'<div class="tree-node">')
        parts.append(
            f'<div class="tree-node-head">'
            f'<span class="tree-chevron"></span>'
            f'<span class="tree-label">{_escape_html(cat)}</span>'
            f'<span class="tree-meta">{len(cat_docs)} · {chunk_sum}</span>'
            f"</div>"
        )
        parts.append('<ul class="tree-children">')
        for doc in cat_docs:
            doc_id = doc.get("document_id", "")
            dtype = doc.get("doc_type", "")
            chunks = doc.get("chunk_count", 0)
            parts.append(
                f'<li class="tree-leaf" data-doc="{_escape_html(doc_id)}">'
                f'<span class="tree-leaf-dot"></span>'
                f'<span class="tree-leaf-title">{_escape_html(doc_id)}</span>'
                f'<span class="tree-leaf-tag">{_escape_html(dtype)}</span>'
                f'<span class="tree-leaf-count">{chunks}</span>'
                f"</li>"
            )
        parts.append("</ul></div>")
    parts.append("</div>")
    return "".join(parts)


def _total_pages(total: int, page_size: int = SEARCH_PAGE_SIZE) -> int:
    if total <= 0:
        return 1
    return (total + page_size - 1) // page_size


def _paginate_items(items: list, page: int, page_size: int = SEARCH_PAGE_SIZE) -> list:
    page = max(1, min(page, _total_pages(len(items), page_size)))
    start = (page - 1) * page_size
    return items[start : start + page_size]


def _page_controls(page: int, total: int) -> tuple[str, gr.update, gr.update]:
    total_pages = _total_pages(total)
    if total == 0:
        return "暂无结果", gr.update(interactive=False), gr.update(interactive=False)
    info = f"**第 {page} / {total_pages} 页** · 共 {total} 条 · 每页 {SEARCH_PAGE_SIZE} 条"
    return info, gr.update(interactive=page > 1), gr.update(interactive=page < total_pages)


def _query_terms(query: str) -> list[str]:
    terms = re.findall(r"[\w\u4e00-\u9fff]+", query.strip())
    return sorted({t for t in terms if len(t) >= 2}, key=len, reverse=True)


def _highlight_keywords(text: str, query: str) -> str:
    escaped = _escape_html(text)
    for term in _query_terms(query):
        pattern = re.compile(re.escape(term), re.IGNORECASE)
        escaped = pattern.sub(lambda m: f'<mark class="kw-highlight">{m.group(0)}</mark>', escaped)
    return escaped


def _score_ring_html(chunk_or_score: dict | float) -> str:
    if isinstance(chunk_or_score, dict):
        score = chunk_or_score.get("relevance_score", chunk_or_score.get("score", 0))
    else:
        score = float(chunk_or_score)
    pct = min(max(score * 100, 0), 100)
    return (
        f'<div class="score-ring" style="--pct:{pct:.1f}" title="相关度 {score:.3f}">'
        f'<span class="score-ring-value">{score:.2f}</span></div>'
    )


def _relevance_bar_html(chunk: dict, *, thin: bool = False) -> str:
    score = chunk.get("relevance_score", chunk.get("score", 0))
    pct = min(max(score * 100, 0), 100)
    level = "" if score >= 0.8 else " low"
    thin_cls = " thin" if thin else ""
    return (
        f'<div class="relevance-bar{thin_cls}" title="相关度 {score:.3f}">'
        f'<div class="relevance-fill{level}" style="width:{pct:.1f}%"></div>'
        f'<span class="relevance-label">{pct:.0f}%</span></div>'
    )


_DOC_ICON_SVG = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">'
    '<path d="M7 4h7l3 3v13H7z"/><path d="M14 4v4h4"/></svg>'
)


def _format_score_html(chunk: dict) -> str:
    score = chunk.get("score", 0)
    pct = min(max(int(score * 100), 0), 100)
    if chunk.get("reranked"):
        orig = chunk.get("original_score")
        rerank_s = chunk.get("rerank_score")
        orig_text = f"{orig:.3f}" if orig is not None else "—"
        rerank_text = f"{rerank_s:.3f}" if rerank_s is not None else "—"
        return (
            f'<span class="rerank-score">{score:.3f} ({pct}%)</span>'
            f'<span class="score-delta" title="初排 → 重排">{orig_text} → {rerank_text}</span>'
        )
    return f'{score:.3f} ({pct}%)'


def _format_sources_html(sources: list[dict], page: int = 1, query: str = "") -> str:
    """Context highlight cards with score rings."""
    if not sources:
        return _empty_state("等待检索", "输入问题并点击检索按钮")

    page_items = _paginate_items(sources, page)
    start_idx = (page - 1) * SEARCH_PAGE_SIZE
    parts = []
    for offset, s in enumerate(page_items):
        i = start_idx + offset + 1
        heading = s.get("heading_path") or s.get("heading") or "未知章节"
        doc_id = s.get("document_id") or "未知文档"
        content = s.get("content") or ""
        preview = content[:220]
        hl = _highlight_keywords(preview, query)
        suffix = "..." if len(content) > 220 else ""
        parts.append(
            f'<div class="source-item result-highlight-card">'
            f'<div class="result-card-top">'
            f'<div class="result-meta"><span class="result-rank">#{i}</span>'
            f'<span class="result-doc">{_escape_html(doc_id)}</span></div>'
            f"{_score_ring_html(s)}"
            f"</div>"
            f"{_relevance_bar_html(s)}"
            f'<div class="source-heading">{_highlight_keywords(heading, query)}</div>'
            f'<div class="source-content">{hl}{suffix}</div>'
            f"</div>"
        )
    return "".join(parts)


def _format_search_results(chunks: list[dict], page: int = 1, query: str = "") -> str:
    """Highlight cards with keyword marks and score rings."""
    if not chunks:
        return _empty_state("暂无检索结果", "尝试更换关键词、调整策略或扩大检索范围")

    total = len(chunks)
    total_pages = _total_pages(total)
    page = max(1, min(page, total_pages))
    page_chunks = _paginate_items(chunks, page)
    start_idx = (page - 1) * SEARCH_PAGE_SIZE

    parts = []
    for i, chunk in enumerate(page_chunks, start_idx + 1):
        doc_id = chunk.get("document_id") or "未知文档"
        heading = chunk.get("heading_path") or "未知章节"
        content = chunk.get("content") or ""
        preview = content[:320]
        full = _escape_html(content)
        hl_preview = _highlight_keywords(preview, query)
        hl_heading = _highlight_keywords(heading, query)
        suffix = "..." if len(content) > 320 else ""
        parts.append(
            f'<div class="search-result-item result-highlight-card">'
            f'<div class="result-card-top">'
            f'<div class="result-meta"><span class="result-rank">#{i}</span>'
            f'<span class="result-doc">{_escape_html(doc_id)}</span></div>'
            f"{_score_ring_html(chunk)}"
            f"</div>"
            f"{_relevance_bar_html(chunk)}"
            f'<div class="search-result-heading">{hl_heading}</div>'
            f'<div class="search-result-content">{hl_preview}{suffix}</div>'
            f'<details class="compare-details">'
            f'<summary>展开完整内容（{len(content)} 字）</summary>'
            f'<pre class="compare-full">{full}</pre>'
            f'</details>'
            f"</div>"
        )
    return "".join(parts)


def _render_search_page(chunks: list[dict], page: int, query: str = "") -> tuple[str, str, str, gr.update, gr.update]:
    page_info, prev_upd, next_upd = _page_controls(page, len(chunks))
    return (
        _format_search_results(chunks, page, query),
        _format_sources_html(chunks, page, query),
        page_info,
        prev_upd,
        next_upd,
    )


def _build_stats_html() -> str:
    """Build stats panel with categorized document list."""
    stats = retriever.get_stats()
    docs = stats["documents"]
    if docs:
        catalog.sync_from_store(docs)
    doc_count = stats["document_count"]
    chunk_count = stats["chunk_count"]
    avg_chunks = stats.get("avg_chunks_per_doc", 0)
    emb_dim = stats.get("embedding_dim", 1024)

    cards = (
        f'<div class="stat-grid-pro">'
        f'{_stat_card_html("已入库文档", doc_count, "doc", doc_count)}'
        f'{_stat_card_html("知识片段", chunk_count, "chunk", chunk_count)}'
        f'{_stat_card_html("产品分类", len(catalog.list_categories()), "cat", len(catalog.list_categories()) + 7)}'
        f'{_stat_card_html("向量维度", emb_dim, "dim", emb_dim)}'
        f"</div>"
    )
    if not docs:
        return cards + _empty_state("暂无文档", "上传说明书后将自动归类展示")
    return cards + f'<div class="catalog-scroll">{catalog.format_sections_html()}</div>'


def _category_choices() -> list[str]:
    return ["全部"] + catalog.list_categories()


def _doc_ids_for_category(
    category: str,
    selected_docs: list[str] | None = None,
    exclude_test: bool = EXCLUDE_TEST_DOCS_DEFAULT,
) -> list[str] | None:
    test_ids = set(catalog.get_test_document_ids()) if exclude_test else set()

    if selected_docs:
        ids = list(selected_docs)
    elif category and category != "全部":
        ids = catalog.get_document_ids_by_category(category) or []
    else:
        all_ids = _document_choices()
        if exclude_test and test_ids:
            filtered = [d for d in all_ids if d not in test_ids]
            return filtered or None
        return None

    if exclude_test and test_ids:
        ids = [d for d in ids if d not in test_ids]
    return ids or None


def _default_doc_filter_value() -> list[str]:
    choices = _document_choices()
    if not EXCLUDE_TEST_DOCS_DEFAULT:
        return choices
    test_ids = set(catalog.get_test_document_ids())
    return [d for d in choices if d not in test_ids]


def _gauge_card(label: str, value: str | int, pulse: str | None = None) -> str:
    pulse_html = f'<span class="gauge-pulse {pulse}"></span>' if pulse else ""
    state = ""
    if pulse == "ok":
        state = " gauge-ok"
    elif pulse == "warn":
        state = " gauge-warn"
    elif value in ("异常", "未连接"):
        state = " gauge-warn"
    return (
        f'<div class="gauge-card{state}">'
        f"{pulse_html}"
        f'<div class="gauge-body">'
        f'<div class="gauge-value">{value}</div>'
        f'<div class="gauge-label">{label}</div>'
        f"</div></div>"
    )


def _build_health_html() -> str:
    """Build health check panel with gauge cards and retrieval telemetry."""
    h = retriever.store.health_check()
    status_badge = "正常" if h["status"] == "ok" else "异常"
    telem = retriever.get_telemetry_summary()
    cache = retriever.get_cache_stats()

    latency = h.get("latency_ms")
    if isinstance(latency, (int, float)):
        latency_pulse = "ok" if latency < 10 else ("warn" if latency > 50 else None)
        latency_display = f"{latency}ms"
    else:
        latency_pulse = None
        latency_display = "N/A"

    mysql_gauge = ""
    mysql_note = ""
    if MySQLStore.is_enabled():
        mysql_h = MySQLStore().health_check()
        mysql_status = mysql_h.get("status", "error")
        if mysql_status == "ok":
            doc_cnt = mysql_h.get("document_count", 0)
            mysql_gauge = _gauge_card("MySQL", "正常", "ok")
            mysql_note = (
                f'<div class="health-note ok">已连接 {mysql_h.get("host")}:{mysql_h.get("port")} · '
                f'库 `{mysql_h.get("database")}` · {doc_cnt} 篇文档</div>'
            )
        elif mysql_status == "warn":
            mysql_gauge = _gauge_card("MySQL", "待初始化", "warn")
            mysql_note = f'<div class="health-note warn">{_escape_html(mysql_h.get("error", ""))}</div>'
        else:
            mysql_gauge = _gauge_card("MySQL", "异常", "warn")
            mysql_note = f'<div class="health-note warn">{_escape_html(mysql_h.get("error", "连接失败"))}</div>'
    else:
        mysql_note = '<div class="health-note muted">MySQL 未启用（.env 中配置 MYSQL_PASSWORD 后重启）</div>'

    infra_row = (
        f'<div class="stat-grid-pro health-grid">'
        f'{_gauge_card("Milvus", status_badge, "ok" if h["status"] == "ok" else "warn")}'
        f'{_gauge_card("连接延迟", latency_display, latency_pulse)}'
        f'{_gauge_card("向量实体", h.get("entity_count", 0))}'
        f"{mysql_gauge}"
        f"</div>"
        f"{mysql_note}"
    )

    avg_ms = telem.get("avg_latency_ms", 0)
    cache_rate = cache.get("hit_rate_pct", 0)

    drift_note = ""
    if MySQLStore.is_enabled() and h.get("status") == "ok":
        try:
            mysql_h = MySQLStore().health_check()
            milvus_docs = len(retriever.list_documents())
            mysql_docs = int(mysql_h.get("document_count", 0))
            if mysql_h.get("status") == "ok" and milvus_docs != mysql_docs:
                drift_note = (
                    f'<div class="health-note warn">数据同步提示：Milvus {milvus_docs} 篇 vs '
                    f"MySQL {mysql_docs} 篇，可运行 sync_mysql.py 同步</div>"
                )
        except Exception:
            pass

    metrics_row = (
        f'<div class="stat-grid-pro health-grid metrics-grid">'
        f'{_gauge_card("检索次数", telem.get("total_queries", 0))}'
        f'{_gauge_card("平均耗时", str(avg_ms) + "ms")}'
        f'{_gauge_card("缓存命中", str(cache_rate) + "%")}'
        f'{_gauge_card("缓存条目", cache.get("entries", 0))}'
        f"</div>"
    )
    return infra_row + drift_note + metrics_row


def _build_doc_table_html() -> str:
    """Zebra-striped document list for management panel."""
    docs = retriever.list_documents()
    if docs:
        catalog.sync_from_store(docs)
    if not docs:
        return _empty_state("暂无文档", "上传后将在此展示文档列表")

    rows = []
    for i, doc in enumerate(docs):
        doc_id = doc.get("document_id", "")
        chunks = doc.get("chunk_count", 0)
        meta = catalog.get(doc_id)
        cat = (meta or {}).get("category", "其他")
        dtype = (meta or {}).get("doc_type", "—")
        rows.append(
            f"<tr>"
            f'<td class="doc-name"><strong>{_escape_html(doc_id)}</strong></td>'
            f'<td><span class="doc-chip doc-chip-cat">{_escape_html(cat)}</span></td>'
            f'<td><span class="doc-chip doc-chip-type">{_escape_html(dtype)}</span></td>'
            f'<td class="doc-chunks"><span class="doc-chip doc-chip-count">{chunks} 片段</span></td>'
            f"</tr>"
        )
    return (
        '<div class="doc-table-wrap">'
        '<table class="doc-table">'
        "<thead><tr>"
        "<th>文档</th><th>分类</th><th>类型</th><th>片段</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _document_choices() -> list[str]:
    return [d["document_id"] for d in retriever.list_documents()]


def _doc_filter_update() -> gr.update:
    choices = _document_choices()
    return gr.update(choices=choices, value=_default_doc_filter_value())


def _after_doc_change() -> tuple[gr.update, gr.update, gr.update, str, str, str, gr.update, str, str]:
    """Refresh all document-related panels after upload/delete."""
    invalidate_caches(_assistant)
    choices = _document_choices()
    filter_upd = gr.update(choices=choices, value=_default_doc_filter_value())
    stats = _build_stats_html()
    health = _build_health_html()
    cat_upd = gr.update(choices=_category_choices(), value="全部")
    return (
        filter_upd,
        filter_upd,
        _dropdown_update(),
        stats,
        health,
        _format_sources_html([]),
        cat_upd,
        _build_doc_tree_html(),
        _build_doc_table_html(),
    )


def refresh_health() -> str:
    return _build_health_html()


def refresh_all() -> tuple:
    return _after_doc_change()


def _dropdown_update() -> gr.update:
    choices = _document_choices()
    return gr.update(choices=choices, value=choices[0] if choices else None)


def upload_document(file_obj, custom_doc_id: str, progress=gr.Progress()) -> tuple:
    empty = _after_doc_change()
    if file_obj is None:
        return ("请先选择文件。", *empty)

    file_path = Path(file_obj if isinstance(file_obj, str) else file_obj)
    doc_id = custom_doc_id.strip() or document_id_from_source(file_path.name)

    def on_progress(message: str, pct: float) -> None:
        progress(pct, desc=message)

    try:
        result = pipeline.ingest_file(
            file_path,
            document_id=doc_id,
            replace=True,
            on_progress=on_progress,
        )
        catalog.classify_document(result.document_id, result.chunk_count)
        mysql_note = ""
        if MySQLStore.is_enabled():
            mysql_note = "\nMySQL：已同步至 yingjianzhushou"
        msg = (
            f"入库成功：{result.message}\n"
            f"文档 ID：{result.document_id}\n"
            f"来源：{result.source}\n"
            f"本次入库：{result.chunk_count} 片段\n"
            f"知识库总计：{result.total_entities} 片段"
            f"{mysql_note}"
        )
        refreshed = _after_doc_change()
        return (msg, *refreshed)
    except (MinerUError, FileNotFoundError, ValueError) as e:
        return (f"入库失败：{e}", *_after_doc_change())
    except Exception as e:
        logger.exception("Upload failed: %s", e)
        return (f"入库失败：系统错误，请稍后重试。（{type(e).__name__}）", *_after_doc_change())


def delete_document(doc_id: str) -> tuple[str, gr.update, gr.update, str, str, str, gr.update, str, str]:
    if not doc_id:
        return ("请选择要删除的文档。", *_after_doc_change())

    deleted = retriever.store.delete_document(doc_id)
    if MySQLStore.is_enabled():
        try:
            MySQLStore().delete_document(doc_id)
        except Exception as e:
            refreshed = _after_doc_change()
            return (f"Milvus 已删除 {deleted} 片段，但 MySQL 删除失败：{e}", *refreshed)

    mysql_note = "，MySQL 已同步" if MySQLStore.is_enabled() else ""
    msg = f"已删除文档「{doc_id}」（{deleted} 个片段{mysql_note}）。"
    refreshed = _after_doc_change()
    return (msg, *refreshed)


def _format_chat_sources_html(
    sources: list[dict],
    *,
    thinking: bool = False,
    query: str = "",
) -> str:
    if not sources:
        return _empty_state(
            "正在检索…" if thinking else "引用来源",
            "匹配知识库片段中" if thinking else "回答后将在此展示引用片段，点击角标可定位",
            thinking=thinking,
        )

    parts = [
        '<div class="cite-panel-v2">',
        '<div class="cite-panel-head">',
        f'<span class="cite-count-badge">{len(sources)} 条引用</span>',
        '<span class="cite-panel-hint">点击回答中的角标定位片段</span>',
        "</div>",
        '<div class="cite-list">',
    ]
    for i, s in enumerate(sources, 1):
        doc_id = s.get("document_id") or "未知文档"
        heading = s.get("heading") or "未知章节"
        full = (s.get("full_content") or s.get("content") or "").strip()
        preview = full[:300]
        hl_preview = _highlight_keywords(preview, query)
        hl_heading = _highlight_keywords(heading, query)
        suffix = "…" if len(full) > 300 else ""
        parts.append(
            f'<div class="cite-card-v2 result-highlight-card" id="ref-{i}" data-ref="{i}">'
            f'<div class="result-card-top">'
            f'<div class="result-meta">'
            f'<span class="cite-ref-badge">{i}</span>'
            f'<span class="result-doc">{_escape_html(doc_id)}</span>'
            f"</div>"
            f"{_score_ring_html(s)}"
            f"</div>"
            f"{_relevance_bar_html(s, thin=True)}"
            f'<div class="cite-heading">{hl_heading}</div>'
            f'<div class="cite-snippet">{hl_preview}{suffix}</div>'
        )
        if len(full) > 300:
            parts.append(
                f'<details class="cite-expand">'
                f'<summary>展开完整片段（{len(full)} 字）</summary>'
                f'<pre class="cite-full">{_escape_html(full)}</pre>'
                f"</details>"
            )
        parts.append("</div>")

    parts.append("</div></div>")
    return "".join(parts)


def chat_with_assistant(
    message: str,
    history: list,
    category: str,
    strategy: str,
    top_k: int,
    rerank: bool,
    selected_docs: list[str],
    exclude_test: bool,
    paradigm: str = "auto",
    enable_web: bool = True,
):
    empty_trace = _format_agent_trace_html(PARADIGM_LABELS.get(paradigm, paradigm), [])
    if not message.strip():
        yield (
            history,
            _format_chat_sources_html([]),
            _agent_status_html(DeepSeekClient.is_configured()),
            empty_trace,
        )
        return

    loading_status = _agent_status_html(DeepSeekClient.is_configured(), "检索中…")
    loading_trace = _format_agent_trace_html("", [], loading=True)
    loading_sources = _format_chat_sources_html([], thinking=True)
    yield history, loading_sources, loading_status, loading_trace

    doc_ids = _doc_ids_for_category(
        category,
        selected_docs if selected_docs else None,
        exclude_test=exclude_test,
    )
    assistant = _get_assistant()
    start = time.time()
    user_turn = {"role": "user", "content": message.strip()}
    history_with_user = history + [user_turn]

    sources_html = loading_sources
    trace_html = loading_trace
    status_html = loading_status
    partial_answer = ""
    final_result: dict[str, Any] | None = None

    for event in assistant.ask_stream(
        message.strip(),
        top_k=int(top_k),
        category=category,
        document_ids=doc_ids,
        strategy=strategy,
        rerank=rerank,
        paradigm=paradigm,
        enable_web=enable_web,
    ):
        kind = event.get("event")
        if kind == "retrieval":
            sources_html = _format_chat_sources_html(
                event.get("sources") or [],
                query=message.strip(),
            )
            trace_html = _format_agent_trace_html(
                event.get("paradigm_label") or paradigm,
                event.get("trace") or [],
            )
            retrieval_ms = float(event.get("retrieval_ms") or 0)
            status_html = _agent_status_html(
                DeepSeekClient.is_configured(),
                f"检索 {retrieval_ms:.0f}ms · 生成中…",
            )
            yield history_with_user, sources_html, status_html, trace_html
        elif kind == "status":
            status_html = _agent_status_html(
                DeepSeekClient.is_configured(),
                event.get("message") or "处理中…",
            )
            yield history_with_user, sources_html, status_html, trace_html
        elif kind == "token":
            partial_answer += event.get("text") or ""
            streaming_history = history_with_user + [{"role": "assistant", "content": partial_answer}]
            yield streaming_history, sources_html, status_html, trace_html
        elif kind == "done":
            final_result = event.get("result") or {}

    elapsed = time.time() - start
    result = final_result or {
        "answer": partial_answer or "未能生成回答，请重试。",
        "sources": [],
        "trace": [],
        "paradigm_label": paradigm,
        "paradigm": paradigm,
        "plan": [],
        "reflection": "",
    }

    sources = result.get("sources") or []
    citation = "".join(f" [{i}]" for i in range(1, len(sources) + 1))
    answer = (result.get("answer") or partial_answer) + (citation if sources else "")

    final_history = history_with_user + [{"role": "assistant", "content": answer}]
    extras = [f"{elapsed:.1f}s"]
    if category != "全部":
        extras.append(f"范围：{category}")
    extras.append(result.get("paradigm_label") or paradigm)
    if enable_web:
        extras.append("联网开")
    else:
        extras.append("联网关")
    if any(t.get("tool") == "web_search" for t in result.get("trace") or []):
        extras.append("已联网检索")
    if result.get("paradigm") == "fallback":
        extras.append("已降级")
    status_html = _agent_status_html(DeepSeekClient.is_configured(), " · ".join(extras))
    trace_html = _format_agent_trace_html(
        result.get("paradigm_label") or paradigm,
        result.get("trace") or [],
        plan=result.get("plan") or [],
        reflection=result.get("reflection") or "",
    )
    sources_html = _format_chat_sources_html(sources, query=message.strip())
    yield final_history, gr.update(value=sources_html), status_html, trace_html


def clear_chat_session() -> tuple[list, str, str, str]:
    global _assistant
    if _assistant is not None:
        _assistant.reset_session()
    return (
        [],
        _format_chat_sources_html([]),
        _agent_status_html(DeepSeekClient.is_configured()),
        _format_agent_trace_html("—", []),
    )


def _delete_all_documents() -> tuple:
    doc_ids = [d["document_id"] for d in retriever.list_documents()]
    deleted = pipeline.store.delete_all() if pipeline.store.count() > 0 else 0
    if MySQLStore.is_enabled():
        for doc_id in doc_ids:
            try:
                MySQLStore().delete_document(doc_id)
            except Exception:
                pass
    refreshed = _after_doc_change()
    msg = f"已清空知识库，共删除 {deleted} 个片段。"
    return (msg, *refreshed)


def _strategy_label(strategy: str) -> str:
    return {
        "auto": "自动路由",
        "standard": "标准向量检索",
        "hyde": "假设性文档",
        "rewrite": "查询重写",
        "multi_query": "多查询扩展",
    }.get(strategy, strategy)


def search_knowledge(
    query: str,
    top_k: int,
    selected_docs: list[str],
    category: str,
    strategy: str,
    rerank: bool,
    exclude_test: bool,
    history_state: list[dict],
) -> tuple[str, str, str, list[dict], int, gr.update, gr.update, list[dict], str, str]:
    if not query.strip():
        empty = _empty_state("请输入关键词", "在上方输入检索问题后点击开始检索")
        info, prev_upd, next_upd = _page_controls(1, 0)
        return empty, _format_sources_html([]), info, [], 1, prev_upd, next_upd, history_state, _format_history_html(history_state), ""

    doc_ids = _doc_ids_for_category(
        category,
        selected_docs if selected_docs else None,
        exclude_test=exclude_test,
    )
    start = time.time()
    try:
        detail = retriever.retrieve_with_detail(
            query.strip(),
            top_k=int(top_k),
            document_ids=doc_ids,
            strategy=strategy,
            rerank=rerank,
        )
        elapsed = round(time.time() - start, 2)
        chunks = detail["results"]
        meta = detail["metadata"]
        strategy_label = meta.get("strategy_label", strategy)
        route_meta = meta.get("route") or {}
        if route_meta:
            strategy_label += f' <span class="route-hint" title="{_escape_html(route_meta.get("reason", ""))}">({route_meta.get("confidence", 0):.0%})</span>'
        rerank_meta = meta.get("rerank") or {}
        if rerank and rerank_meta:
            method_label = {
                "embedding_reuse": "向量复用",
                "hybrid": "混合加速",
                "text_encode": "全文编码",
            }.get(rerank_meta.get("method"), "精排")
            rerank_label = (
                f"已重排 · 候选 {rerank_meta.get('candidate_count', '?')} 条"
                f" → Top {rerank_meta.get('returned_count', int(top_k))}"
                f" · {method_label}"
            )
        else:
            rerank_label = "未重排"

        history_entry = {
            "query": query.strip(),
            "strategy": strategy,
            "rerank": rerank,
            "time": datetime.now().strftime("%m-%d %H:%M"),
            "count": len(chunks),
        }
        new_history = [history_entry] + [h for h in history_state if h["query"] != query.strip()]
        new_history = new_history[:10]

        result, sources, info, prev_upd, next_upd = _render_search_page(chunks, 1, query.strip())
        strategy_header = (
            f'<div class="search-strategy-bar">'
            f'<span>检索策略：<span class="badge">{strategy_label}</span></span>'
            f'<span>重排：{rerank_label}</span>'
            f'<span>耗时：{elapsed}s</span>'
            f'</div>'
        )
        result = strategy_header + result
        return result, sources, info, chunks, 1, prev_upd, next_upd, new_history, _format_history_html(new_history), query.strip()
    except Exception as e:
        empty = f'<div class="search-error">检索失败：{_escape_html(str(e))}</div>'
        info, prev_upd, next_upd = _page_controls(1, 0)
        return empty, _format_sources_html([]), info, [], 1, prev_upd, next_upd, history_state, _format_history_html(history_state), ""


def _format_history_html(history: list[dict]) -> str:
    if not history:
        return '<div class="history-empty">' + _empty_state("暂无搜索记录", "检索后将自动保存最近查询") + '</div>'
    items = []
    for h in history:
        label = _strategy_label(h["strategy"])
        rerank = "重排" if h["rerank"] else "未重排"
        items.append(
            f'<div class="history-item" data-query="{h["query"]}">'
            f'<span>{h["query"]} <span style="color:var(--text-muted);font-size:0.7rem">· {label} · {rerank}</span></span>'
            f'<span class="time">{h["time"]}</span>'
            f'</div>'
        )
    return f'<div class="history-list">{"".join(items)}</div>'


def _format_favorites_html(favorites: list[dict]) -> str:
    if not favorites:
        return '<div class="history-empty">' + _empty_state("暂无收藏", "点击「收藏查询」保存常用检索") + '</div>'
    items = []
    for f in favorites:
        label = _strategy_label(f["strategy"])
        items.append(
            f'<div class="fav-item">'
            f'<div class="fav-query">{f["query"]}</div>'
            f'<div class="fav-meta">{label} · {"重排" if f["rerank"] else "未重排"}</div>'
            f'</div>'
        )
    return f'<div class="fav-list">{"".join(items)}</div>'


def change_search_page(
    chunks: list[dict], page: int, direction: str, query: str
) -> tuple[str, str, str, int, gr.update, gr.update]:
    if not chunks:
        info, prev_upd, next_upd = _page_controls(1, 0)
        return _empty_state("暂无结果", "请先进行检索"), _format_sources_html([]), info, 1, prev_upd, next_upd

    total_pages = _total_pages(len(chunks))
    if direction == "prev":
        page = max(1, page - 1)
    else:
        page = min(total_pages, page + 1)

    result, sources, info, prev_upd, next_upd = _render_search_page(chunks, page, query or "")
    return result, sources, info, page, prev_upd, next_upd


def export_results(chunks: list[dict]) -> str:
    """Export search results as JSONL string."""
    if not chunks:
        return "暂无检索结果可供导出。"
    lines = [json.dumps(c, ensure_ascii=False) for c in chunks]
    return "\n".join(lines)


def add_to_favorites(
    query: str,
    strategy: str,
    rerank: bool,
    favorites: list[dict],
) -> tuple[str, list[dict], str]:
    if not query.strip():
        return "请先进行一次搜索。", favorites, _format_favorites_html(favorites)
    entry = {
        "query": query.strip(),
        "strategy": strategy,
        "rerank": rerank,
        "time": datetime.now().strftime("%m-%d %H:%M"),
    }
    if any(f["query"] == entry["query"] and f["strategy"] == entry["strategy"] and f["rerank"] == entry["rerank"] for f in favorites):
        return "该查询已收藏。", favorites, _format_favorites_html(favorites)
    new_favorites = [entry] + favorites
    new_favorites = new_favorites[:20]
    return "已收藏查询。", new_favorites, _format_favorites_html(new_favorites)


def load_from_history(query: str, history: list[dict]) -> tuple[str, str]:
    # Find matching entry to restore strategy
    for h in history:
        if h["query"] == query:
            return query, h["strategy"]
    return query, "auto"


def build_ui() -> gr.Blocks:
    initial_choices = _document_choices()
    initial_filter = _default_doc_filter_value()
    docs = retriever.list_documents()
    if docs and not catalog.list_all():
        catalog.sync_from_store(docs)
    initial_categories = _category_choices()
    agent_status = _agent_status_html(DeepSeekClient.is_configured())

    with gr.Blocks(title="硬件说明书智能体", elem_classes=["app-shell"]) as demo:
        # ---------- Global states ----------
        search_chunks_state = gr.State([])
        search_page_state = gr.State(1)
        search_history_state = gr.State([])
        search_query_state = gr.State("")
        favorites_state = gr.State([])

        # ========== Ambient Background Orbs ==========
        gr.HTML(
            '<div class="ambient-orbs" aria-hidden="true">'
            '<span class="ambient-orb"></span>'
            '<span class="ambient-orb"></span>'
            '<span class="ambient-orb"></span>'
            '</div>'
        )

        # ========== Header ==========
        gr.HTML(
            '<div class="pro-header">'
            '<div>'
            '<div class="brand-tag">iFlytek Hardware RAG</div>'
            '<h1>硬件说明书智能体</h1>'
            '<p>知识库优先，必要时联网补充。支持 ReAct、Plan-and-Solve、Reflection 三种智能体范式。</p>'
            '</div>'
            f'<div class="pro-header-actions">{_ai_status_indicator(DeepSeekClient.is_configured())}</div>'
            '</div>'
        )

        with gr.Column(elem_classes=["segment-bar"]):
            global_category = gr.Radio(
                choices=initial_categories,
                value="全部",
                label="产品分类",
                show_label=False,
                elem_classes=["segment-control"],
            )

        # ========== Tabs ==========
        with gr.Tabs(elem_classes=["app-tabs"]):
            # ====== Tab 1: Agent ======
            with gr.TabItem("硬件智能体"):
                with gr.Row(equal_height=False, elem_classes=["agent-workspace"]):
                    with gr.Column(scale=1, min_width=230, elem_classes=["panel-left"]):
                        gr.HTML(_section("文档范围"))
                        agent_doc_tree = gr.HTML(_build_doc_tree_html())
                        with gr.Accordion("限定文档 / 过滤", open=False):
                            agent_doc_filter = gr.CheckboxGroup(
                                label="勾选后仅检索所选文档",
                                choices=initial_choices,
                                value=initial_filter,
                                elem_classes=["doc-tree-check"],
                            )
                            agent_exclude_test = gr.Checkbox(
                                label="排除测试文档",
                                value=EXCLUDE_TEST_DOCS_DEFAULT,
                            )

                    with gr.Column(scale=3, min_width=520, elem_classes=["panel-center"]):
                        gr.HTML(
                            '<div class="chat-header">'
                            '<div class="chat-header-title">LangChain 硬件智能体</div>'
                            '<div class="chat-header-sub">先检索说明书，不足时再联网；回答可溯源到引用片段</div>'
                            '<div class="chat-capability-row">'
                            '<span class="chat-capability">知识库检索</span>'
                            '<span class="chat-capability">联网增强</span>'
                            '<span class="chat-capability">引用溯源</span>'
                            '</div>'
                            '</div>'
                        )
                        chatbot = gr.Chatbot(
                            value=[],
                            height=460,
                            elem_classes=["agent-chatbot"],
                            feedback_options=None,
                            placeholder="从下方示例开始，或直接输入产品使用问题…",
                            show_label=False,
                        )
                        with gr.Column(elem_classes=["chat-composer"]):
                            with gr.Row(elem_classes=["chat-input-row"]):
                                chat_input = gr.Textbox(
                                    placeholder="例如：Air3 如何连接 WiFi？讯飞耳机最新固件有什么更新？",
                                    scale=5,
                                    lines=2,
                                    max_lines=6,
                                    show_label=False,
                                    container=False,
                                )
                                chat_send_btn = gr.Button(
                                    "发送",
                                    variant="primary",
                                    scale=0,
                                    min_width=84,
                                    elem_classes=["chat-send-btn"],
                                )
                            with gr.Row(elem_classes=["chat-toolbar"]):
                                chat_clear_btn = gr.Button("清空对话", variant="secondary", size="sm")
                                chat_status = gr.HTML(agent_status, elem_classes=["agent-status"])
                        with gr.Column(elem_classes=["agent-suggestions"]):
                            gr.Examples(
                                examples=[[q] for q in CHAT_EXAMPLES[:4]],
                                inputs=chat_input,
                                label="试试这些问题",
                            )

                    with gr.Column(scale=1, min_width=250, elem_classes=["panel-right"]):
                        gr.HTML(_section("智能体范式"))
                        agent_paradigm = gr.Dropdown(
                            choices=[
                                ("智能路由（快速 RAG / Agent）", "auto"),
                                ("ReAct（推理+行动）", "react"),
                                ("Plan-and-Solve（先规划再执行）", "plan_solve"),
                                ("Reflection（生成+反思优化）", "reflection"),
                            ],
                            value=AGENT_DEFAULT_PARADIGM
                            if AGENT_DEFAULT_PARADIGM in ("auto", "react", "plan_solve", "reflection")
                            else "auto",
                            label="范式",
                            container=True,
                        )
                        agent_enable_web = gr.Checkbox(
                            label="启用联网搜索",
                            value=AGENT_ENABLE_WEB,
                        )
                        with gr.Accordion("检索高级设置", open=False):
                            agent_strategy = gr.Dropdown(
                                choices=[
                                    ("自动路由", "auto"),
                                    ("标准向量检索", "standard"),
                                    ("假设性文档", "hyde"),
                                    ("查询重写", "rewrite"),
                                    ("多查询扩展", "multi_query"),
                                ],
                                value=AGENT_CHAT_STRATEGY
                                if AGENT_CHAT_STRATEGY in ("auto", "standard", "hyde", "rewrite", "multi_query")
                                else "standard",
                                label="检索策略",
                            )
                            agent_top_k = gr.Slider(1, 10, value=AGENT_CHAT_TOP_K, step=1, label="返回条数")
                            agent_rerank = gr.Checkbox(label="启用重排", value=False)
                        gr.HTML(_section("引用片段"))
                        chat_sources_panel = gr.HTML(
                            _format_chat_sources_html([]),
                            elem_classes=["cite-sources-wrap"],
                        )
                        gr.HTML(_section("执行轨迹"))
                        agent_trace_panel = gr.HTML(_format_agent_trace_html("—", []))

            # ====== Tab 2: Search ======
            with gr.TabItem("语义检索"):
                with gr.Row(equal_height=False, elem_classes=["search-layout-row"]):
                    with gr.Column(scale=3, min_width=280, elem_classes=["search-layout-left"]):
                        with gr.Column(elem_classes=["section-card", "search-sidebar-card"]):
                            gr.HTML(_section("知识库概览", subtitle="文档与向量统计"))
                            stats_panel = gr.HTML(_build_stats_html())
                            refresh_btn = gr.Button("刷新状态", size="sm", variant="secondary")

                        with gr.Column(elem_classes=["section-card", "search-sidebar-card"]):
                            gr.HTML(_section("搜索历史"))
                            history_panel = gr.HTML(_format_history_html([]))
                            gr.Markdown('<p class="shortcut-hint">点击历史记录可快速填充</p>')

                        with gr.Column(elem_classes=["section-card", "search-sidebar-card"]):
                            gr.HTML(_section("收藏查询"))
                            favorites_panel = gr.HTML(_format_favorites_html([]))

                    with gr.Column(scale=7, min_width=480, elem_classes=["search-layout-main"]):
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=2, min_width=400):
                                with gr.Column(elem_classes=["section-card", "search-panel"]):
                                    gr.HTML(
                                        '<div class="search-page-head">'
                                        '<div><div class="search-page-title">语义检索</div>'
                                        '<div class="search-page-sub">BGE 向量 · 策略路由 · 可选重排</div></div>'
                                        '<span class="input-shortcut-badge">Ctrl+Enter</span>'
                                        '</div>'
                                    )

                                    with gr.Column(elem_classes=["search-bar-wrap"]):
                                        with gr.Row(elem_classes=["search-input-row"]):
                                            search_input = gr.Textbox(
                                                label="",
                                                placeholder="例如：如何充电？怎么连接 WiFi？",
                                                lines=2,
                                                scale=10,
                                                elem_id="search-input",
                                                show_label=False,
                                            )
                                            search_btn = gr.Button(
                                                "检索",
                                                variant="primary",
                                                elem_id="search-btn",
                                                elem_classes=["search-fab"],
                                                scale=0,
                                                min_width=56,
                                            )

                                    with gr.Row(elem_classes=["strategy-toolbar", "config-strip"]):
                                        strategy_radio = gr.Radio(
                                            choices=[
                                                ("自动", "auto"),
                                                ("标准", "standard"),
                                                ("假设文档", "hyde"),
                                                ("查询重写", "rewrite"),
                                                ("多查询", "multi_query"),
                                            ],
                                            value="auto",
                                            label="检索策略",
                                            show_label=False,
                                            elem_classes=["strategy-toggle-group"],
                                        )
                                        rerank_checkbox = gr.Checkbox(
                                            label="重排",
                                            value=False,
                                            elem_classes=["rerank-toggle"],
                                        )

                                    gr.HTML(
                                        '<button type="button" class="advanced-settings-pill" '
                                        'onclick="toggleAdvancedDrawer()" aria-expanded="false">'
                                        '<span class="pill-dot"></span>高级设置</button>'
                                    )

                                    with gr.Column(elem_classes=["advanced-drawer", "is-collapsed"]):
                                        doc_filter = gr.CheckboxGroup(
                                            label="检索范围（不选则搜索全部文档）",
                                            choices=initial_choices,
                                            value=initial_filter,
                                        )
                                        exclude_test_checkbox = gr.Checkbox(
                                            label="排除测试文档",
                                            value=EXCLUDE_TEST_DOCS_DEFAULT,
                                        )
                                        top_k_slider = gr.Slider(
                                            minimum=1,
                                            maximum=15,
                                            value=RAG_TOP_K,
                                            step=1,
                                            label="返回条数",
                                        )
                                        with gr.Row():
                                            fav_btn = gr.Button("收藏查询", size="sm", variant="secondary")
                                            export_btn = gr.Button("导出结果", size="sm", variant="secondary")

                                    gr.HTML(
                                        '<div class="results-loading" aria-hidden="true">'
                                        '<div class="thinking-dots"><span></span><span></span><span></span></div>'
                                        '<span>检索中…</span></div>'
                                    )

                                with gr.Column(elem_classes=["section-card", "search-results-card"]):
                                    gr.HTML(_section("检索结果"))
                                    search_result = gr.HTML()
                                    with gr.Row(elem_classes=["pagination-row"]):
                                        prev_page_btn = gr.Button("上一页", size="sm", variant="secondary")
                                        page_info = gr.Markdown("暂无结果", elem_classes=["page-info"])
                                        next_page_btn = gr.Button("下一页", size="sm", variant="secondary")

                                with gr.Column(elem_classes=["search-examples-wrap"]):
                                    gr.Examples(
                                        examples=[[q] for q in SEARCH_EXAMPLES],
                                        inputs=search_input,
                                        label="示例查询",
                                    )

                            with gr.Column(scale=1, min_width=260, elem_classes=["search-side-rail"]):
                                with gr.Column(elem_classes=["section-card"]):
                                    gr.HTML(_section("匹配片段", subtitle="右侧预览检索命中"))
                                    sources_panel = gr.HTML(_format_sources_html([]))

                                with gr.Column(elem_classes=["section-card"]):
                                    gr.HTML(_section("使用说明"))
                                    gr.HTML(_search_help_html())

            # ====== Tab 3: Document Management ======
            with gr.TabItem("文档管理"):
                gr.HTML(
                    '<div class="doc-mgmt-head">'
                    '<div class="doc-mgmt-title">文档管理</div>'
                    '<div class="doc-mgmt-sub">上传入库 · 删除维护 · 健康监控</div>'
                    '</div>'
                )
                with gr.Row(equal_height=False, elem_classes=["doc-mgmt-row"]):
                    with gr.Column(scale=1, min_width=300, elem_classes=["section-card", "doc-mgmt-upload"]):
                        gr.HTML(_section("上传文档", subtitle="MinerU 解析后写入 Milvus"))
                        doc_upload = gr.File(
                            label="拖拽或点击上传",
                            file_types=gradio_file_types(),
                            type="filepath",
                            elem_classes=["upload-dropzone"],
                        )
                        gr.Markdown(f'<p class="shortcut-hint">支持格式：{format_hint()}</p>')
                        custom_doc_id = gr.Textbox(
                            label="自定义文档 ID（可选）",
                            placeholder="留空则使用文件名",
                        )
                        upload_btn = gr.Button("开始入库", variant="primary", elem_classes=["doc-primary-btn"])
                        upload_log = gr.Textbox(label="入库日志", lines=5, interactive=False, elem_classes=["log-box"])

                    with gr.Column(scale=1, min_width=280, elem_classes=["section-card", "doc-mgmt-delete"]):
                        gr.HTML(_section("删除文档", subtitle="从向量库移除所选文档"))
                        delete_dropdown = gr.Dropdown(
                            label="选择文档",
                            choices=initial_choices,
                            value=initial_choices[0] if initial_choices else None,
                            allow_custom_value=False,
                        )
                        with gr.Row(elem_classes=["doc-danger-row"]):
                            delete_btn = gr.Button("删除所选", variant="stop", size="sm", scale=2)
                            delete_all_btn = gr.Button("清空全部", variant="stop", size="sm", scale=1)
                        delete_log = gr.Textbox(label="操作结果", lines=3, interactive=False, elem_classes=["log-box"])

                    with gr.Column(scale=1, min_width=320, elem_classes=["doc-mgmt-aside"]):
                        with gr.Column(elem_classes=["section-card"]):
                            gr.HTML(_section("文档列表"))
                            doc_table_panel = gr.HTML(_build_doc_table_html())
                        with gr.Column(elem_classes=["section-card"]):
                            with gr.Row(elem_classes=["health-head-row"]):
                                gr.HTML(_section("系统健康", subtitle="Milvus · MySQL · 检索遥测"))
                                doc_health_refresh_btn = gr.Button("刷新", size="sm", variant="secondary")
                            health_panel = gr.HTML(_build_health_html())

        # ========== Footer ==========
        gr.HTML(
            '<div class="app-footer">'
            "Hardware Manual RAG &middot; MinerU + BGE + Milvus"
            "</div>"
        )

        gr.HTML(
            '<button class="theme-toggle" onclick="toggleTheme()" title="切换主题" data-mode="dark"></button>'
        )

        # ========== Hidden export ==========
        export_output = gr.Textbox(visible=False)

        # ========== Event Wiring ==========
        doc_refresh_outputs = [
            doc_filter,
            agent_doc_filter,
            delete_dropdown,
            stats_panel,
            health_panel,
            sources_panel,
            global_category,
            agent_doc_tree,
            doc_table_panel,
        ]

        refresh_btn.click(refresh_all, outputs=doc_refresh_outputs)
        doc_health_refresh_btn.click(refresh_health, outputs=[health_panel])

        upload_btn.click(
            upload_document,
            inputs=[doc_upload, custom_doc_id],
            outputs=[upload_log, *doc_refresh_outputs],
        )

        delete_btn.click(
            delete_document,
            inputs=[delete_dropdown],
            outputs=[delete_log, *doc_refresh_outputs],
        )

        delete_all_btn.click(_delete_all_documents, outputs=[delete_log, *doc_refresh_outputs])

        search_outputs = [
            search_result,
            sources_panel,
            page_info,
            search_chunks_state,
            search_page_state,
            prev_page_btn,
            next_page_btn,
            search_history_state,
            history_panel,
            search_query_state,
        ]
        search_inputs = [
            search_input,
            top_k_slider,
            doc_filter,
            global_category,
            strategy_radio,
            rerank_checkbox,
            exclude_test_checkbox,
            search_history_state,
        ]
        search_btn.click(
            search_knowledge,
            inputs=search_inputs,
            outputs=search_outputs,
        )
        search_input.submit(
            search_knowledge,
            inputs=search_inputs,
            outputs=search_outputs,
        )

        prev_page_btn.click(
            lambda chunks, page, q: change_search_page(chunks, page, "prev", q),
            inputs=[search_chunks_state, search_page_state, search_query_state],
            outputs=[search_result, sources_panel, page_info, search_page_state, prev_page_btn, next_page_btn],
        )
        next_page_btn.click(
            lambda chunks, page, q: change_search_page(chunks, page, "next", q),
            inputs=[search_chunks_state, search_page_state, search_query_state],
            outputs=[search_result, sources_panel, page_info, search_page_state, prev_page_btn, next_page_btn],
        )

        export_btn.click(
            export_results,
            inputs=[search_chunks_state],
            outputs=[export_output],
        ).then(lambda: gr.update(visible=True), outputs=[export_output])

        fav_btn.click(
            add_to_favorites,
            inputs=[search_input, strategy_radio, rerank_checkbox, favorites_state],
            outputs=[delete_log, favorites_state, favorites_panel],
        )

        chat_inputs = [
            chat_input,
            chatbot,
            global_category,
            agent_strategy,
            agent_top_k,
            agent_rerank,
            agent_doc_filter,
            agent_exclude_test,
            agent_paradigm,
            agent_enable_web,
        ]
        chat_outputs = [chatbot, chat_sources_panel, chat_status, agent_trace_panel]

        def _submit_chat(msg, hist, cat, strat, tk, rr, docs, ex_test, paradigm, enable_web):
            for i, batch in enumerate(
                chat_with_assistant(msg, hist, cat, strat, tk, rr, docs, ex_test, paradigm, enable_web)
            ):
                inp = "" if i == 0 else gr.update()
                yield (*batch, inp)

        chat_send_btn.click(
            _submit_chat,
            inputs=chat_inputs,
            outputs=[*chat_outputs, chat_input],
        )
        chat_input.submit(
            _submit_chat,
            inputs=chat_inputs,
            outputs=[*chat_outputs, chat_input],
        )
        chat_clear_btn.click(clear_chat_session, outputs=chat_outputs)

    return demo


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    demo = build_ui()
    try:
        retriever.store.count()
        _ = retriever.embedder
        _get_assistant().prewarm()
        logger.info("Startup prewarm completed")
    except Exception as exc:
        logger.warning("Startup prewarm skipped: %s", exc)
    for port in range(GRADIO_SERVER_PORT, GRADIO_SERVER_PORT + 5):
        try:
            demo.launch(
                server_name="0.0.0.0",
                server_port=port,
                share=GRADIO_SHARE,
                show_error=True,
                css=CUSTOM_CSS,
                theme=gr.themes.Base(
                    primary_hue=gr.themes.colors.cyan,
                    secondary_hue=gr.themes.colors.blue,
                    neutral_hue=gr.themes.colors.slate,
                ).set(
                    body_background_fill="#eef3f8",
                    body_background_fill_dark="#0f172a",
                    block_background_fill="#ffffff",
                    block_background_fill_dark="#1e293b",
                    block_border_color="rgba(15,23,42,0.08)",
                    block_border_color_dark="rgba(148,163,184,0.1)",
                    block_label_text_color="#334155",
                    block_label_text_color_dark="#94a3b8",
                    block_title_text_color="#0f172a",
                    block_title_text_color_dark="#e2e8f0",
                    input_background_fill="#ffffff",
                    input_background_fill_dark="#1e293b",
                    input_border_color="rgba(15,23,42,0.12)",
                    input_border_color_dark="rgba(148,163,184,0.15)",
                    body_text_color="#0f172a",
                    body_text_color_dark="#e2e8f0",
                    body_text_color_subdued="#334155",
                    body_text_color_subdued_dark="#94a3b8",
                    background_fill_primary="#ffffff",
                    background_fill_primary_dark="#1e293b",
                    background_fill_secondary="#f7fafc",
                    background_fill_secondary_dark="#1e293b",
                    border_color_primary="rgba(15,23,42,0.08)",
                    border_color_primary_dark="rgba(148,163,184,0.1)",
                    button_primary_background_fill="linear-gradient(135deg, #0e7490, #0369a1)",
                    button_primary_background_fill_dark="linear-gradient(135deg, #0e7490, #0369a1)",
                    button_primary_text_color="#ffffff",
                    button_primary_text_color_dark="#ffffff",
                    slider_color="#0e7490",
                    slider_color_dark="#22d3ee",
                ),
                head=_JS_HEAD,
            )
            break
        except OSError:
            if port == GRADIO_SERVER_PORT + 4:
                raise