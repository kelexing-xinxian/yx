#!/usr/bin/env python3
"""Gradio Web UI — universal hardware manual RAG knowledge base.
Optimized: dark mode, keyboard shortcuts, health check, batch upload, enhanced UX.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# Preload torch to prevent Windows access violation segfault when
# transformers imports it later alongside other C extensions.
try:
    import torch  # noqa: F401, E402
except Exception:
    pass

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
from src.assistant.constants import PARADIGM_LABELS  # noqa: E402
from src.llm.deepseek_client import DeepSeekClient  # noqa: E402
from src.storage.document_catalog import DocumentCatalog  # noqa: E402
from src.storage.mysql_store import MySQLStore  # noqa: E402
from src.services.cache_manager import invalidate_caches  # noqa: E402
from src.multiagent.manager import MultiAgentManager  # noqa: E402
from src.core.container import Application  # noqa: E402
from src.services.chat_service import ChatService  # noqa: E402
from src.services.document_service import DocumentService  # noqa: E402
from src.services.search_service import SearchService  # noqa: E402
from src.services.health_service import HealthService  # noqa: E402

retriever = RAGRetriever()
pipeline = IngestPipeline(store=retriever.store)
catalog = DocumentCatalog()
_assistant: HardwareAssistant | None = None
_manager: MultiAgentManager | None = None

# Initialize service layer
app_ctx = Application.get_instance().initialize()
chat_svc = ChatService(app_ctx)
doc_svc = DocumentService(app_ctx)
search_svc = SearchService(app_ctx)
health_svc = HealthService(app_ctx)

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


def _get_manager() -> MultiAgentManager:
    global _manager
    if _manager is None:
        _manager = MultiAgentManager(retriever=retriever)
    return _manager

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
  'use strict';

  var key = 'rag_theme';
  var verKey = 'rag_theme_ver';
  var currentVer = 'v12-enterprise';
  if (localStorage.getItem(verKey) !== currentVer) {
    localStorage.setItem(key, 'light');
    localStorage.setItem(verKey, currentVer);
  }
  var saved = localStorage.getItem(key);
  var theme = saved || 'light';
  document.documentElement.setAttribute('data-theme', theme);
  if (!saved) localStorage.setItem(key, 'light');

  // ---------- Utilities ----------
  function debounce(fn, wait) {
    var t;
    return function() {
      clearTimeout(t);
      t = setTimeout(fn, wait);
    };
  }

  function prefersReducedMotion() {
    return window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  }

  function smoothScrollTo(el, offset) {
    if (!el) return;
    offset = offset || 80;
    var top = el.getBoundingClientRect().top + window.pageYOffset - offset;
    window.scrollTo({ top: top, behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
  }

  // ---------- Theme ----------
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

  // ---------- Toast Notifications ----------
  window.showToast = function(message, type, duration) {
    type = type || 'info';
    duration = duration || 3200;
    var icons = { success: '✓', warning: '⚠', error: '✕', info: 'ℹ' };
    var toast = document.createElement('div');
    toast.className = 'app-toast ' + type;
    toast.setAttribute('role', 'alert');
    toast.innerHTML = '<span style="font-weight:700">' + icons[type] + '</span><span>' + message + '</span>';
    document.body.appendChild(toast);
    setTimeout(function() {
      toast.classList.add('fade-out');
      setTimeout(function() { toast.remove(); }, 300);
    }, duration);
  };

  // ---------- Global Loading Overlay ----------
  function getLoadingOverlay() {
    var el = document.querySelector('.global-loading-overlay');
    if (!el) {
      el = document.createElement('div');
      el.className = 'global-loading-overlay';
      el.innerHTML = '<div class="loading-spinner"></div>';
      document.body.appendChild(el);
    }
    return el;
  }
  window.showLoading = function() { getLoadingOverlay().classList.add('active'); };
  window.hideLoading = function() { getLoadingOverlay().classList.remove('active'); };

  // ---------- Typewriter Effect ----------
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
      }, 10);
    });
    observer.observe(chat, { childList: true, subtree: true, characterData: true });
  }

  // ---------- Segment Control Visual Sync ----------
  function initSegmentControl() {
    document.querySelectorAll('.segment-control').forEach(function(group) {
      if (group.dataset.segReady) return;
      group.dataset.segReady = '1';
      var wrap = group.querySelector('.wrap') || group.querySelector('fieldset') || group;
      if (!wrap) return;
      function sync() {
        wrap.querySelectorAll('label').forEach(function(l) {
          var checked = l.querySelector('input:checked') || l.classList.contains('selected');
          l.style.setProperty('color', checked ? '#fff' : '', 'important');
          l.style.setProperty('font-weight', checked ? '600' : '', 'important');
        });
      }
      wrap.addEventListener('click', function() { setTimeout(sync, 40); });
      new MutationObserver(sync).observe(wrap, { attributes: true, subtree: true });
      setTimeout(sync, 300);
    });
  }

  // ---------- Keyboard Shortcuts ----------
  document.addEventListener('keydown', function(e) {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      var btn = document.querySelector('button#search-btn');
      if (btn) { e.preventDefault(); btn.click(); }
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'l') {
      e.preventDefault();
      var chatInput = document.querySelector('.chat-input-row textarea, .chat-composer textarea');
      if (chatInput) { chatInput.focus(); }
    }
  });

  // ---------- History Click ----------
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

  // ---------- Ripple Effect ----------
  function initRipple() {
    document.addEventListener('click', function(e) {
      var btn = e.target.closest('button');
      if (!btn || btn.disabled || btn.classList.contains('theme-toggle')) return;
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

  // ---------- Citation Pills ----------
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
      document.querySelectorAll('.cite-card-v2.highlight').forEach(function(el) { el.classList.remove('highlight'); });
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

  // ---------- Search Loading & Scroll ----------
  function initSearchLoading() {
    var searchBtn = document.querySelector('#search-btn');
    var resultBox = document.querySelector('.search-panel');
    if (!searchBtn || searchBtn.dataset.loadReady) return;
    searchBtn.dataset.loadReady = '1';
    searchBtn.addEventListener('click', function() {
      if (resultBox) {
        resultBox.classList.add('is-searching');
        resultBox.classList.remove('has-error');
      }
      var input = document.querySelector('#search-input textarea, #search-input input');
      if (input && !input.value.trim()) {
        window.showToast('请输入检索关键词', 'warning');
        input.focus();
        return;
      }
      if (resultBox) smoothScrollTo(resultBox, 100);
    });
    if (resultBox) {
      new MutationObserver(function() {
        var hasResult = resultBox.querySelector('.search-result-item, .search-error, .empty-state');
        if (hasResult) resultBox.classList.remove('is-searching');
        var err = resultBox.querySelector('.search-error');
        if (err) {
          resultBox.classList.add('has-error');
          window.showToast('检索出现错误，请查看详情', 'error', 5000);
        }
      }).observe(resultBox, { childList: true, subtree: true });
    }
  }

  // ---------- Upload Dropzone ----------
  function initUploadDropzone() {
    document.querySelectorAll('.upload-dropzone').forEach(function(zone) {
      if (zone.dataset.dzReady) return;
      zone.dataset.dzReady = '1';
      zone.addEventListener('dragover', function(e) { e.preventDefault(); zone.classList.add('drag-over'); });
      zone.addEventListener('dragleave', function() { zone.classList.remove('drag-over'); });
      zone.addEventListener('drop', function() { zone.classList.remove('drag-over'); });
    });
  }

  // ---------- Input Focus Glow ----------
  function initInputFocus() {
    document.querySelectorAll('.search-bar-wrap, .chat-composer').forEach(function(wrap) {
      var input = wrap.querySelector('textarea, input');
      if (!input) return;
      input.addEventListener('focus', function() { wrap.classList.add('is-focused'); });
      input.addEventListener('blur', function() { wrap.classList.remove('is-focused'); });
    });
  }

  // ---------- Scroll Reveal Animation ----------
  function initScrollReveal() {
    if (prefersReducedMotion()) return;
    var targets = document.querySelectorAll('.section-card, .pro-card, .panel-left, .panel-center, .panel-right, .doc-mgmt-upload, .doc-mgmt-delete, .doc-mgmt-aside');
    var observer = new IntersectionObserver(function(entries) {
      entries.forEach(function(entry) {
        if (entry.isIntersecting) {
          entry.target.classList.add('is-visible');
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: 0.08, rootMargin: '0px 0px -40px 0px' });
    targets.forEach(function(el) {
      el.classList.add('reveal-on-scroll');
      observer.observe(el);
    });
  }

  // ---------- Button Loading State ----------
  function setButtonLoading(btn, loading) {
    if (!btn) return;
    if (loading) {
      btn.dataset.originalText = btn.textContent || '';
      btn.classList.add('is-loading');
      btn.disabled = true;
    } else {
      btn.classList.remove('is-loading');
      btn.disabled = false;
      if (btn.dataset.originalText) btn.textContent = btn.dataset.originalText;
    }
  }

  function initButtonLoading() {
    document.querySelectorAll('button').forEach(function(btn) {
      if (btn.dataset.blReady) return;
      btn.dataset.blReady = '1';
      btn.addEventListener('click', function() {
        if (btn.id === 'search-btn' || btn.classList.contains('chat-send-btn') || btn.classList.contains('doc-primary-btn')) {
          setButtonLoading(btn, true);
          setTimeout(function() { setButtonLoading(btn, false); }, 2500);
        }
      });
    });
  }

  // ---------- Error Boundary ----------
  window.addEventListener('error', function(e) {
    console.warn('UI error captured:', e.message);
    if (e.message && e.message.indexOf('Gradio') === -1) {
      window.showToast('页面出现脚本错误，请刷新重试', 'error', 4000);
    }
  });

  // ---------- Chat Auto-scroll ----------
  function initChatScroll() {
    var chat = document.querySelector('.agent-chatbot');
    if (!chat) return;
    var observer = new MutationObserver(debounce(function() {
      var messages = chat.querySelectorAll('.message');
      if (messages.length) {
        messages[messages.length - 1].scrollIntoView({ behavior: 'smooth', block: 'end' });
      }
    }, 120));
    observer.observe(chat, { childList: true, subtree: true });
  }

  // ---------- Hide Gradio 6.x Queue Status Indicator ----------
  // Gradio 6.x renders "queue: 1/1 | 4.7s" in floating overlays that overlap UI.
  // Class names are dynamically generated, so we detect by textContent.
  function hideQueueIndicators() {
    var all = document.querySelectorAll('*');
    for (var i = 0; i < all.length; i++) {
      var el = all[i];
      // Only check leaf-ish text nodes (skip containers that would match trivially)
      var text = (el.textContent || '').trim();
      if (text.length < 40 && /^queue[:\s]/i.test(text) && el.children.length <= 2) {
        el.style.display = 'none';
        el.style.visibility = 'hidden';
        el.style.opacity = '0';
        el.style.pointerEvents = 'none';
        el.style.height = '0';
        el.style.overflow = 'hidden';
      }
    }
  }
  // Run immediately and on DOM mutations
  hideQueueIndicators();
  new MutationObserver(hideQueueIndicators).observe(document.body, { childList: true, subtree: true, characterData: true });

  // ---------- Initialization ----------
  function initSearchUX() {
    initSegmentControl();
    initRipple();
    initSearchLoading();
    initUploadDropzone();
    initInputFocus();
    initScrollReveal();
    initButtonLoading();
    initChatScroll();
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

  window.switchAgentMode = function(mode) {
    var opts = document.querySelectorAll('#mode-switch .mode-option');
    opts.forEach(function(opt) {
      opt.classList.toggle('active', opt.getAttribute('data-mode') === mode);
    });
    var radioWrap = document.querySelector('#agent-mode-radio');
    if (!radioWrap) return;
    var inputs = radioWrap.querySelectorAll('input[type="radio"]');
    inputs.forEach(function(inp) {
      if (inp.value === mode) {
        inp.checked = true;
        inp.dispatchEvent(new Event('change', { bubbles: true }));
        inp.dispatchEvent(new Event('input', { bubbles: true }));
      }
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
    sub = "知识库 + 联网" if online else "请在 .env 配置 DEEPSEEK_API_KEY"
    icon = "⚡" if online else "🔌"
    return (
        f'<div class="ai-status-indicator {state}" role="status" aria-live="polite">'
        f'<span class="ai-breathe"></span>'
        f'<span class="ai-icon">{icon}</span>'
        f'<span class="ai-text"><span class="ai-label">{label}</span>'
        f'<span class="ai-sub">{sub}</span></span>'
        f"</div>"
    )


def _agent_status_html(online: bool, extra: str = "") -> str:
    if online:
        extra_html = f'<span class="status-extra">{_escape_html(extra)}</span>' if extra else ""
        return (
            f'<div class="status-bar online" role="status">'
            f'<span class="status-dot ok"></span>'
            f'<span class="status-text">智能体在线</span>'
            f'<span class="status-divider"></span>'
            f'<span class="status-badge">KB + Web</span>'
            f"{extra_html}</div>"
        )
    return (
        '<div class="status-bar offline" role="status">'
        '<span class="status-dot warn"></span>'
        '<span class="status-text">API 未配置</span>'
        '<span class="status-divider"></span>'
        '<span class="status-hint">请配置 DEEPSEEK_API_KEY</span>'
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
    logger.info("Refreshing health via HealthService")
    health_svc.check()
    return _build_health_html()


def refresh_all() -> tuple:
    logger.info("Refreshing all panels via services")
    doc_svc.get_stats()
    health_svc.check()
    return _after_doc_change()


def _dropdown_update() -> gr.update:
    choices = _document_choices()
    return gr.update(choices=choices, value=choices[0] if choices else None)


def upload_document(file_obj, custom_doc_id: str, progress=gr.Progress()) -> tuple:
    def on_progress(msg: str, pct: float) -> None:
        progress(pct, desc=msg)

    logger.info("Uploading document via DocumentService: %s", file_obj)
    result = doc_svc.upload(file_obj, custom_doc_id, progress_callback=on_progress)
    empty = _after_doc_change()

    if not result.get("success"):
        logger.warning("Upload failed: %s", result.get("message"))
        return (result.get("message", "入库失败"), *empty)

    refreshed = _after_doc_change()
    return (result.get("message", "入库成功"), *refreshed)


def delete_document(doc_id: str) -> tuple[str, gr.update, gr.update, str, str, str, gr.update, str, str]:
    logger.info("Deleting document via DocumentService: %s", doc_id)
    result = doc_svc.delete(doc_id)
    empty = _after_doc_change()

    if not result.get("success"):
        logger.warning("Delete failed: %s", result.get("message"))
        return (result.get("message", "删除失败"), *empty)

    refreshed = _after_doc_change()
    return (result.get("message", "已删除"), *refreshed)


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
    logger.info("Starting single-agent chat via ChatService: %s", message[:50])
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

    sources_html = loading_sources
    trace_html = loading_trace
    status_html = loading_status
    history_with_user = history

    for event in chat_svc.chat_single_agent(
        message.strip(),
        history,
        category=category,
        strategy=strategy,
        top_k=top_k,
        rerank=rerank,
        selected_docs=selected_docs if selected_docs else None,
        exclude_test=exclude_test,
        paradigm=paradigm,
        enable_web=enable_web,
    ):
        kind = event.get("event")
        data = event.get("data", {})

        if kind == "empty":
            yield (
                data.get("history", history),
                _format_chat_sources_html([]),
                _agent_status_html(DeepSeekClient.is_configured()),
                empty_trace,
            )
            return

        if kind == "error":
            msg = data.get("message", "错误")
            yield (
                history,
                _format_chat_sources_html([]),
                _agent_status_html(DeepSeekClient.is_configured(), msg),
                empty_trace,
            )
            return

        history_with_user = data.get("history", history_with_user)

        if kind == "retrieval":
            sources_html = _format_chat_sources_html(
                data.get("sources") or [],
                query=message.strip(),
            )
            trace_html = _format_agent_trace_html(
                data.get("paradigm_label") or paradigm,
                data.get("trace") or [],
            )
            retrieval_ms = float(data.get("retrieval_ms") or 0)
            status_html = _agent_status_html(
                DeepSeekClient.is_configured(),
                f"检索 {retrieval_ms:.0f}ms · 生成中…",
            )
            yield history_with_user, sources_html, status_html, trace_html
        elif kind == "status":
            status_html = _agent_status_html(
                DeepSeekClient.is_configured(),
                data.get("status") or "处理中…",
            )
            yield history_with_user, sources_html, status_html, trace_html
        elif kind == "token":
            yield data.get("history", history_with_user), sources_html, status_html, trace_html
        elif kind == "done":
            final_history = data.get("history", history_with_user)
            sources = data.get("sources") or []
            trace_html = _format_agent_trace_html(
                data.get("paradigm_label") or paradigm,
                data.get("trace") or [],
                plan=data.get("plan") or [],
                reflection=data.get("reflection") or "",
            )
            sources_html = _format_chat_sources_html(sources, query=message.strip())
            status_html = _agent_status_html(
                DeepSeekClient.is_configured(),
                data.get("status") or "完成",
            )
            yield final_history, gr.update(value=sources_html), status_html, trace_html

    logger.info("Single-agent chat completed")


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


# ---------- Multimodal Multi-Agent helpers ----------

# Agent metadata (mirrors manager.py AGENT_META)
_MM_AGENTS: dict[str, dict[str, str]] = {
    "orchestrator": {"name": "调度官", "icon": "🎯", "desc": "意图分析与任务调度"},
    "retrieval": {"name": "检索专家", "icon": "🔍", "desc": "知识库检索与联网搜索"},
    "vision": {"name": "视觉专家", "icon": "👁️", "desc": "OCR识别与图片分析"},
    "content": {"name": "内容专家", "icon": "✍️", "desc": "图文内容生成"},
    "audio": {"name": "语音专家", "icon": "🔊", "desc": "TTS语音合成"},
}


def _mm_status_html(state: str, message: str = "") -> str:
    """Render a compact status orb."""
    dot_class = {"loading": "", "done": "success", "error": "idle"}.get(state, "idle")
    icon = {"loading": "🤖", "done": "✨", "error": "⚠️"}.get(state, "ℹ️")
    return (
        f'<div class="agent-orb"><span class="orb-dot {dot_class}"></span>'
        f'<span>{icon} {message}</span></div>'
    )


def _mm_intent_label(intent: str) -> str:
    labels = {
        "text_qa": "文本问答",
        "image_text_qa": "图文问答",
        "chart_generation": "图表生成",
    }
    return labels.get(intent, intent)


def _mm_format_sources(sources: list[dict]) -> str:
    if not sources:
        return ""
    parts = ['<div class="mm-sources"><div class="mm-sources-title">📎 信息来源</div>']
    for i, src in enumerate(sources[:5], 1):
        src_type = src.get("type", "unknown")
        type_labels = {"knowledge_base": "📚 知识库", "web_search": "🌐 联网"}
        type_label = type_labels.get(src_type, src_type)
        heading = str(src.get("heading", ""))
        content = str(src.get("content", ""))[:200]
        score = src.get("score", 0)
        score_bar = ""
        if score and isinstance(score, (int, float)):
            pct = min(100, int(score * 100))
            score_bar = f'<div class="mm-score-bar"><div class="mm-score-fill" style="width:{pct}%"></div></div>'
        heading_html = f'<span class="mm-source-heading">{heading}</span>' if heading else ""
        parts.append(
            f'<div class="mm-source-item">'
            f'<div class="mm-source-head">'
            f'<span class="mm-source-type">{type_label}</span>'
            f'{heading_html}'
            f'</div>'
            f'<div class="mm-source-content">{content}</div>'
            f'{score_bar}'
            f'</div>'
        )
    parts.append("</div>")
    return "".join(parts)


def _mm_timeline_html(
    steps: list[dict[str, Any]],
    active_agent: str | None = None,
    loading: bool = False,
) -> str:
    """Render the agent execution timeline as HTML.

    steps: list of {"agent": str, "name": str, "icon": str, "duration": float, "summary": str}
    """
    if not steps and not active_agent:
        return '<div class="mm-timeline-empty">等待任务启动…</div>'

    parts = ['<div class="mm-timeline">']

    # Show completed steps
    for step in steps:
        agent = step.get("agent", "")
        name = step.get("name", agent)
        icon = step.get("icon", "⚙️")
        duration = step.get("duration", 0)
        summary = step.get("summary", "")
        parts.append(
            f'<div class="mm-tl-step done">'
            f'<div class="mm-tl-icon">{icon}</div>'
            f'<div class="mm-tl-body">'
            f'<div class="mm-tl-head">'
            f'<span class="mm-tl-name">{name}</span>'
            f'<span class="mm-tl-time">{duration:.1f}s</span>'
            f'</div>'
            f'<div class="mm-tl-summary">{summary}</div>'
            f'</div>'
            f'<div class="mm-tl-check">✓</div>'
            f'</div>'
        )

    # Show active agent (in-progress)
    if active_agent and active_agent not in [s.get("agent") for s in steps]:
        meta = _MM_AGENTS.get(active_agent, {"name": active_agent, "icon": "⚙️", "desc": ""})
        parts.append(
            f'<div class="mm-tl-step active">'
            f'<div class="mm-tl-icon mm-tl-spin">{meta["icon"]}</div>'
            f'<div class="mm-tl-body">'
            f'<div class="mm-tl-head">'
            f'<span class="mm-tl-name">{meta["name"]}</span>'
            f'<span class="mm-tl-badge">执行中</span>'
            f'</div>'
            f'<div class="mm-tl-summary">{meta["desc"]}</div>'
            f'</div>'
            f'</div>'
        )

    # Show pending agents (predicted based on modalities)
    if loading and steps:
        completed = {s.get("agent") for s in steps}
        if active_agent:
            completed.add(active_agent)
        # Show all possible remaining agents
        for agent_id, meta in _MM_AGENTS.items():
            if agent_id not in completed and agent_id != "orchestrator":
                parts.append(
                    f'<div class="mm-tl-step pending">'
                    f'<div class="mm-tl-icon mm-tl-dim">{meta["icon"]}</div>'
                    f'<div class="mm-tl-body">'
                    f'<div class="mm-tl-head">'
                    f'<span class="mm-tl-name mm-tl-dim">{meta["name"]}</span>'
                    f'</div>'
                    f'</div>'
                    f'</div>'
                )

    parts.append("</div>")
    return "".join(parts)


def _mm_result_stats_html(result: dict[str, Any]) -> str:
    """Render result statistics as a compact stats bar."""
    stats: list[tuple[str, str]] = []
    exec_time = result.get("execution_time", 0)
    if exec_time:
        stats.append(("⏱", f"{exec_time:.1f}s"))
    intent = result.get("intent", "")
    if intent:
        stats.append(("🎯", _mm_intent_label(intent)))
    modalities = result.get("modalities", [])
    if modalities:
        mod_labels = {"text": "文本", "image": "图片", "audio": "语音", "chart": "图表"}
        mod_text = " · ".join(mod_labels.get(m, m) for m in modalities)
        stats.append(("📦", mod_text))
    images = result.get("images", [])
    if images:
        stats.append(("🖼", f"{len(images)}图"))
    charts = result.get("charts", [])
    if charts:
        stats.append(("📊", f"{len(charts)}图表"))
    if result.get("audio_path"):
        stats.append(("🔊", "语音"))
    if result.get("fallback_used"):
        stats.append(("⚠️", "已降级"))
    completeness = result.get("completeness_score", 0)
    if completeness:
        stats.append(("📈", f"充分性{completeness:.0%}"))

    if not stats:
        return ""

    items = "".join(
        f'<span class="mm-stat-item">{icon} {label}</span>'
        for icon, label in stats
    )
    return f'<div class="mm-stats-bar">{items}</div>'


# =============================================================
# H1~H4: 多模态 UI 渲染辅助函数
# =============================================================

def _mm_gallery_with_badges_html(
    gallery_paths: list[str] | None,
    image_origins: list[dict[str, Any]] | None = None,
) -> str:
    """H1: 渲染带来源角标的图片网格（替代 gr.Gallery 默认样式）。

    image_origins: list of {path, origin, source_label, title, relevance_score}
    当 origins 中找不到路径时，兜底为 "AI生成"。
    """
    paths: list[str] = []
    if gallery_paths:
        paths = [p for p in gallery_paths if p]
    if not paths and image_origins:
        paths = [o.get("path") for o in image_origins if o.get("path")]
    if not paths:
        return '<div class="mm-gallery-empty">🖼 暂无生成图片<br><span class="empty-hint">勾选「图片生成」并在提问中要求图文结合即可</span></div>'

    # 构建 path -> meta 映射
    meta_map: dict[str, dict[str, Any]] = {}
    for o in (image_origins or []):
        p = o.get("path", "")
        if p:
            try:
                meta_map[str(Path(p).resolve())] = o
            except Exception:
                meta_map[p] = o

    cards: list[str] = []
    for p in paths:
        origin = "ai_generated"
        label = "AI生成"
        title = ""
        score = None
        try:
            meta = meta_map.get(str(Path(p).resolve()), meta_map.get(p, {}))
        except Exception:
            meta = meta_map.get(p, {})
        if meta:
            origin = meta.get("origin") or origin
            label = meta.get("source_label") or label
            title = meta.get("title") or title
            score = meta.get("relevance_score")
        # origin -> badge class
        cls_map = {"kb": "kb", "knowledge_base": "kb", "web": "web", "user": "web",
                   "ai_generated": "ai", "ai": "ai", "chart": "chart"}
        badge_cls = cls_map.get(origin, "ai")
        score_html = ""
        if isinstance(score, (int, float)) and score > 0:
            score_html = f'<div class="mm-img-score">{float(score):.2f}</div>'
        title_attr = f' title="{_escape_html(title or label)}"' if title else ""
        cards.append(
            f'<div class="mm-image-card">'
            f'<div class="mm-img-badge {badge_cls}">{_escape_html(label)}</div>'
            f'<img src="file={_escape_html(str(p))}"{title_attr} alt="{_escape_html(label)}">'
            f'{score_html}'
            f'</div>'
        )
    return f'<div class="mm-gallery-grid">{"".join(cards)}</div>'


def _mm_storyboard_card_html(storyboard: dict[str, Any] | None) -> str:
    """H2: 渲染视频分镜脚本预览卡片（含 3 个状态徽章 + 确认/跳过按钮占位）。

    注意：真正的 Button 事件绑定在 Gradio 层，此函数只渲染视觉部分。
    """
    if not storyboard or not storyboard.get("shots"):
        status = storyboard.get("status") if storyboard else ""
        if status == "user_skipped":
            return '<div class="mm-storyboard-card"><div class="mm-sb-title">🎬 视频脚本</div><div class="mm-sb-status-pill generating" style="background:rgba(139,92,246,0.1);color:#7c3aed">⏭ 用户已跳过视频生成</div></div>'
        if status == "error":
            err = _escape_html(str(storyboard.get("error", "未知错误")))
            return f'<div class="mm-storyboard-card"><div class="mm-sb-title">🎬 视频脚本</div><div class="mm-sb-status-pill generating" style="background:rgba(239,68,68,0.1);color:#dc2626">❌ 生成失败</div><div style="margin-top:8px;font-size:12px;color:var(--text-muted)">{err}</div></div>'
        return '<div class="mm-gallery-empty">🎬 暂无视频脚本<br><span class="empty-hint">提问中包含「演示/视频」且已生成图文回答时，将自动产出分镜脚本供确认</span></div>'

    sb = storyboard
    status = sb.get("status", "generated")
    status_map = {
        "pending_user_confirm": ("待人工确认", "pending", "background:rgba(245,158,11,0.12);color:#d97706"),
        "generated":           ("已生成（未确认）", "pending", "background:rgba(245,158,11,0.12);color:#d97706"),
        "generating":          ("生成中…", "generating", "background:rgba(59,130,246,0.1);color:#2563eb"),
        "done":                ("已生成", "done", "background:rgba(16,185,129,0.1);color:#059669"),
        "failed":              ("失败", "error", "background:rgba(239,68,68,0.1);color:#dc2626"),
        "error":               ("错误", "error", "background:rgba(239,68,68,0.1);color:#dc2626"),
    }
    label, cls, style = status_map.get(status, status_map["generated"])
    total_dur = int(sb.get("video_duration_sec_total", 0) or 0)
    n_shots = int(sb.get("n_shots") or len(sb.get("shots") or []))
    style_note = _escape_html(sb.get("style_note", ""))

    shots_html_parts = []
    for shot in (sb.get("shots") or []):
        scene_no = shot.get("scene_no", "?")
        title = _escape_html(str(shot.get("title", "") or ""))
        desc = _escape_html(str(shot.get("description", "") or ""))
        narration = _escape_html(str(shot.get("narration", "") or ""))
        dur = int(shot.get("duration_sec", 3) or 3)
        shots_html_parts.append(
            f'<div class="mm-shot-item">'
            f'<div style="display:flex;align-items:center;margin-bottom:6px">'
            f'<span class="mm-shot-no">{scene_no}</span>'
            f'<span class="mm-shot-title">{title or ("分镜" + str(scene_no))}</span>'
            f'</div>'
            f'<div class="mm-shot-desc">{desc or "—"}</div>'
            f"""{(f'''<div class="mm-shot-narration">&#128266; {narration}</div>''' if narration else '')}"""
            f'<div style="margin-top:8px;display:flex;justify-content:space-between;align-items:center">'
            f'<span class="mm-shot-duration">&#9201; {dur}s</span>'
            f"""{(f'''<span class="mm-img-badge kb" style="position:static;opacity:0.75;font-size:10px;padding:2px 6px">图#{int(shot['recommended_image_index'])+1}</span>''' if isinstance(shot.get('recommended_image_index'), int) and shot['recommended_image_index'] is not None else '')}"""
            f'</div>'
            f'</div>'
        )
    shots_html = "".join(shots_html_parts)

    # 状态提示（非 pending 时不显示操作提示）
    actions_hint = ""
    if status in ("pending_user_confirm", "generated"):
        actions_hint = (
            '<div class="mm-sb-actions">'
            '<span class="mm-btn-primary" style="pointer-events:none;opacity:0.9">✅ 请点击下方「确认生成视频」按钮</span>'
            '<span class="mm-btn-secondary" style="pointer-events:none;opacity:0.9">⏭ 或点击「跳过视频生成」</span>'
            '<span class="mm-btn-ghost" style="pointer-events:none">💡 分镜可由大模型调整，重发提问即可重新生成</span>'
            '</div>'
        )
    elif status == "generating":
        actions_hint = (
            '<div class="mm-sb-actions">'
            '<span class="mm-btn-primary" style="pointer-events:none;background:linear-gradient(135deg,#0ea5e9,#06b6d4)">⏳ 视频合成中，请稍候…</span>'
            '</div>'
        )
    elif status == "done":
        final_vid = sb.get("final_video", "")
        actions_hint = (
            '<div class="mm-sb-actions">'
            f'<span class="mm-btn-primary" style="pointer-events:none;background:rgba(16,185,129,0.15);color:#059669;border:1px solid rgba(16,185,129,0.3)">✔ 视频已生成，请切换到「🎬 生成视频」Tab 查看</span>'
            + (f'<span class="mm-btn-ghost" style="pointer-events:none">&#128193; {_escape_html(str(Path(final_vid).name))}</span>' if final_vid else "")
            + '</div>'
        )

    header = (
        f'<div class="mm-sb-header">'
        f'<div class="mm-sb-title">🎬 视频分镜脚本（{n_shots}个镜头 · 共约{total_dur}s）</div>'
        f'<span class="mm-sb-status-pill {cls}" style="{style}">{label}</span>'
        f'</div>'
    )
    meta = ""
    if style_note:
        meta = f'<div style="font-size:12px;color:var(--text-muted);margin-bottom:10px">&#127910; 风格：{style_note}</div>'
    return (
        f'<div class="mm-storyboard-card">'
        f'{header}'
        f'{meta}'
        f'<div class="mm-shot-list">{shots_html}</div>'
        f'{actions_hint}'
        f'</div>'
    )


def _mm_completeness_pills_html(
    text_score: float | None,
    image_score: float | None,
    script_score: float | None,
) -> str:
    """H3: 三维充分性评分徽章条（good/medium/low 三档）。"""
    def _pill(icon: str, label: str, score: float | None) -> str:
        s = float(score) if isinstance(score, (int, float)) else 0.0
        if s >= 0.8:
            cls = "good"
        elif s >= 0.5:
            cls = "medium"
        else:
            cls = "low"
        if s <= 0:
            return ""
        return (
            f'<span class="mm-completeness-pill {cls}">'
            f'<span class="mm-cpill-icon">{icon}</span>'
            f'<span class="mm-cpill-label">{label} {s:.0%}</span>'
            f'</span>'
        )
    pills = "".join([
        _pill("📝", "文字", text_score),
        _pill("🖼", "图片", image_score),
        _pill("🎬", "脚本", script_score),
    ])
    if not pills:
        return ""
    return f'<div class="mm-completeness-bar">{pills}</div>'


def _mm_shimmer_answer() -> str:
    """H4: 回答加载时的 shimmer 骨架（title + 5line）。"""
    return (
        '<div class="mm-shimmer-wrap">'
        '<div class="mm-shimmer mm-shimmer-title"></div>'
        '<div class="mm-shimmer mm-shimmer-line"></div>'
        '<div class="mm-shimmer mm-shimmer-line" style="width:92%"></div>'
        '<div class="mm-shimmer mm-shimmer-line" style="width:84%"></div>'
        '<div class="mm-shimmer mm-shimmer-line" style="width:76%"></div>'
        '<div class="mm-shimmer mm-shimmer-line" style="width:68%"></div>'
        '</div>'
    )


def _mm_shimmer_media(kind: str = "image") -> str:
    """H4: 图片/视频 加载骨架。 kind in {image, video}。"""
    if kind == "video":
        return '<div class="mm-shimmer-wrap"><div class="mm-shimmer mm-shimmer-video"></div></div>'
    return (
        '<div class="mm-shimmer-wrap"><div class="mm-gallery-grid">'
        + '<div class="mm-shimmer mm-shimmer-img"></div>' * 3
        + '</div></div>'
    )


# --------- chat_multiagent（yield 扩展为 10-tuple） ---------
def chat_multiagent(
    message: str,
    history: list,
    images: list | None,
    enable_tts: bool,
    enable_image_gen: bool,
    enable_video_gen: bool,
):
    """Multi-agent multimodal chat — yields 11-tuple:

    (chatbot, sources, status, timeline, gallery, video, audio,
     gallery_badges_html, storyboard_html, completeness_html, pending_sb)
    """
    logger.info("Starting multi-agent chat via ChatService: %s", message[:50])
    # 默认空的 3 个 H* 组件
    _empty_gallery_html = _mm_gallery_with_badges_html(None, None)
    _empty_storyboard_html = _mm_storyboard_card_html(None)
    _empty_completeness_html = _mm_completeness_pills_html(None, None, None)

    if not message.strip():
        yield (history, "", "", _mm_timeline_html([]), None, None, None,
               _empty_gallery_html, _empty_storyboard_html, _empty_completeness_html, {})
        return

    if not DeepSeekClient.is_configured():
        yield (
            history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": "⚠️ DeepSeek API 未配置，请在 .env 中设置 DEEPSEEK_API_KEY。"},
            ],
            "", "", _mm_timeline_html([]), None, None, None,
            _empty_gallery_html, _empty_storyboard_html, _empty_completeness_html, {},
        )
        return

    # Convert uploaded images to file paths
    image_paths: list[str] = []
    if images:
        from config.settings import IMAGE_OUTPUT_DIR
        IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        for i, img in enumerate(images):
            if img is None:
                continue
            if isinstance(img, str):
                image_paths.append(img)
            elif hasattr(img, "name"):
                image_paths.append(img.name)
            else:
                import time as _time
                path = str(IMAGE_OUTPUT_DIR / f"upload_{int(_time.time())}_{i}.png")
                img.save(path)
                image_paths.append(path)

    user_turn = {"role": "user", "content": message.strip()}
    history_with_user = history + [user_turn]

    # State tracking for UI rendering
    steps_timeline: list[dict[str, Any]] = []
    active_agent: str | None = None
    status_text = ""
    sources_html = ""
    audio_path = ""
    image_gallery: list[str] = []
    video_gallery: list[str] = []
    # H* 新增状态
    image_origins: list[dict[str, Any]] = []
    storyboard_data: dict[str, Any] | None = None
    completeness = {"text": 0.0, "image": 0.0, "script": 0.0}
    relevant_images: list[str] = []
    generated_images: list[str] = []

    def _build_pending_sb() -> dict:
        """把 storyboard_data + 关联上下文打包到 State 供按钮回调使用。"""
        if not storyboard_data or not storyboard_data.get("shots"):
            return {}
        status = storyboard_data.get("status", "")
        if status not in ("pending_user_confirm", "generated"):
            return {}
        sb_relevant_images = storyboard_data.get("relevant_images")
        sb_generated_images = storyboard_data.get("generated_images")
        return {
            "question": message.strip(),
            "storyboard": dict(storyboard_data),
            "relevant_images": list(sb_relevant_images if isinstance(sb_relevant_images, list) else relevant_images),
            "generated_images": list(sb_generated_images if isinstance(sb_generated_images, list) else generated_images),
            "image_origins": list(image_origins or []),
        }

    # 开场：shimmer
    yield (
        history_with_user,
        "",
        _mm_status_html("loading", "启动多Agent协作…"),
        _mm_timeline_html(steps_timeline, active_agent=None, loading=True),
        None, None, None,
        _mm_shimmer_media("image"),  # H4: 图片骨架
        _empty_storyboard_html,
        _empty_completeness_html,
        _build_pending_sb(),
    )

    for event in chat_svc.chat_multi_agent(
        message.strip(),
        history,
        images=image_paths if image_paths else None,
        enable_tts=enable_tts,
        enable_image_gen=enable_image_gen,
        enable_video_gen=enable_video_gen,
    ):
        kind = event.get("event")
        data = event.get("data", {})
        # 合并本次事件带来的 H* 增量
        _new_origins = data.get("image_origins")
        if _new_origins:
            image_origins = _new_origins
        _new_story = data.get("storyboard")
        if _new_story:
            storyboard_data = _new_story
        if data.get("completeness_text_score") is not None:
            completeness["text"] = data["completeness_text_score"]
        if data.get("completeness_image_score") is not None:
            completeness["image"] = data["completeness_image_score"]
        if data.get("completeness_script_score") is not None:
            completeness["script"] = data["completeness_script_score"]

        def _g_html(g_paths=None):
            return _mm_gallery_with_badges_html(g_paths or image_gallery, image_origins or None)
        def _s_html(story=None, loading_video=False):
            sb = story or storyboard_data
            if loading_video and sb and sb.get("shots"):
                sb2 = dict(sb); sb2["status"] = "generating"; return _mm_storyboard_card_html(sb2)
            return _mm_storyboard_card_html(sb)
        def _c_html():
            t, i, s = completeness.get("text"), completeness.get("image"), completeness.get("script")
            return _mm_completeness_pills_html(t, i, s)

        if kind == "empty":
            yield (history, "", "", _mm_timeline_html([]), None, None, None,
                   _empty_gallery_html, _empty_storyboard_html, _empty_completeness_html, _build_pending_sb())
            return

        if kind == "error":
            msg = data.get("message", "错误")
            yield (
                history + [
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": f"⚠️ {msg}"},
                ],
                "", "", _mm_timeline_html([]), None, None, None,
                _empty_gallery_html, _empty_storyboard_html, _empty_completeness_html, _build_pending_sb(),
            )
            return

        history_with_user = data.get("history", history_with_user)

        if kind == "agent_step":
            agent_id = data.get("agent", "")
            action = data.get("action", "")
            if action == "start":
                active_agent = agent_id
                agent_meta = _MM_AGENTS.get(agent_id, {})
                icon = agent_meta.get("icon", "⚙️")
                yield (
                    history_with_user, sources_html,
                    _mm_status_html("loading", f'{icon} {data.get("status", "")}工作中…'),
                    _mm_timeline_html(steps_timeline, active_agent=active_agent, loading=True),
                    image_gallery if image_gallery else None,
                    video_gallery[0] if video_gallery else None,
                    audio_path or None,
                    _g_html(), _s_html(), _c_html(), _build_pending_sb(),
                )
            elif action == "done":
                steps_timeline.append({
                    "agent": agent_id,
                    "name": agent_id,
                    "icon": _MM_AGENTS.get(agent_id, {}).get("icon", "⚙️"),
                    "duration": 0,
                    "summary": data.get("message", ""),
                })
                active_agent = None
                yield (
                    history_with_user, sources_html,
                    _mm_status_html("loading", status_text or "协作进行中…"),
                    _mm_timeline_html(steps_timeline, active_agent=None, loading=True),
                    image_gallery if image_gallery else None,
                    video_gallery[0] if video_gallery else None,
                    audio_path or None,
                    _g_html(), _s_html(), _c_html(), _build_pending_sb(),
                )

        elif kind == "storyboard":
            # 收到 storyboard 待确认事件 → 更新 pending_storyboard_state 上下文由 UI 层处理
            storyboard_data = data.get("storyboard") or storyboard_data
            _ta = data.get("text_answer") or ""
            if _ta and len(history_with_user) > 0 and history_with_user[-1].get("role") == "user":
                history_with_user = history_with_user + [{"role": "assistant", "content": _ta}]
            yield (
                history_with_user, sources_html,
                _mm_status_html("loading", "🎬 视频分镜脚本已生成，等待人工确认…"),
                _mm_timeline_html(steps_timeline, active_agent=active_agent, loading=True),
                image_gallery if image_gallery else None,
                video_gallery[0] if video_gallery else None,
                audio_path or None,
                _g_html(data.get("generated_images") or image_gallery),
                _s_html(storyboard_data),  # 显示 pending UI
                _c_html(), _build_pending_sb(),
            )

        elif kind == "status":
            status_text = data.get("status", "")
            gallery = data.get("image_gallery") or image_gallery
            videos = data.get("video_gallery") or video_gallery
            audio = data.get("audio_path") or audio_path
            yield (
                history_with_user, sources_html,
                _mm_status_html("loading", status_text),
                _mm_timeline_html(steps_timeline, active_agent=active_agent, loading=True),
                gallery if gallery else None,
                videos[0] if videos else None,
                audio or None,
                _g_html(gallery), _s_html(), _c_html(), _build_pending_sb(),
            )

        elif kind == "token":
            image_gallery = data.get("image_gallery") or image_gallery
            video_gallery = data.get("video_gallery") or video_gallery
            audio_path = data.get("audio_path") or audio_path
            partial_answer = data.get("partial_answer", "")
            streaming_history = data.get("history", history_with_user)
            yield (
                streaming_history, sources_html,
                _mm_status_html("loading", status_text or "生成中…"),
                _mm_timeline_html(steps_timeline, active_agent=active_agent, loading=True),
                image_gallery if image_gallery else None,
                video_gallery[0] if video_gallery else None,
                audio_path or None,
                _g_html(), _s_html(), _c_html(), _build_pending_sb(),
            )

        elif kind == "image":
            image_gallery = data.get("image_gallery") or image_gallery
            audio_path = data.get("audio_path") or audio_path
            partial_answer = data.get("partial_answer", "")
            yield (
                history_with_user + [{"role": "assistant", "content": partial_answer or "📷 图片已生成"}],
                sources_html,
                _mm_status_html("loading", "图片生成完成"),
                _mm_timeline_html(steps_timeline, active_agent=active_agent, loading=True),
                image_gallery,
                video_gallery[0] if video_gallery else None,
                audio_path or None,
                _g_html(image_gallery), _s_html(), _c_html(), _build_pending_sb(),
            )

        elif kind == "video":
            video_gallery = data.get("video_gallery") or video_gallery
            image_gallery = data.get("image_gallery") or image_gallery
            audio_path = data.get("audio_path") or audio_path
            partial_answer = data.get("partial_answer", "")
            yield (
                history_with_user + [{"role": "assistant", "content": partial_answer or "🎬 视频已生成"}],
                sources_html,
                _mm_status_html("loading", "视频生成完成"),
                _mm_timeline_html(steps_timeline, active_agent=active_agent, loading=True),
                image_gallery if image_gallery else None,
                video_gallery[0] if video_gallery else None,
                audio_path or None,
                _g_html(), _s_html(loading_video=True), _c_html(), _build_pending_sb(),
            )

        elif kind == "audio":
            audio_path = data.get("audio_path", "") or audio_path
            partial_answer = data.get("partial_answer", "")
            image_gallery = data.get("image_gallery") or image_gallery
            video_gallery = data.get("video_gallery") or video_gallery
            yield (
                history_with_user + [{"role": "assistant", "content": partial_answer}],
                sources_html,
                _mm_status_html("loading", "语音合成完成"),
                _mm_timeline_html(steps_timeline, active_agent=active_agent, loading=True),
                image_gallery if image_gallery else None,
                video_gallery[0] if video_gallery else None,
                audio_path,
                _g_html(), _s_html(), _c_html(), _build_pending_sb(),
            )

        elif kind == "sources":
            sources = data.get("sources", [])
            sources_html = _mm_format_sources(sources)
            yield (
                history_with_user, sources_html,
                _mm_status_html("loading", status_text or "检索完成…"),
                _mm_timeline_html(steps_timeline, active_agent=active_agent, loading=True),
                image_gallery if image_gallery else None,
                video_gallery[0] if video_gallery else None,
                audio_path or None,
                _g_html(), _s_html(), _c_html(), _build_pending_sb(),
            )

        elif kind == "done":
            result = data.get("result", {})
            answer = data.get("answer") or result.get("answer", "")

            if result.get("fallback_used"):
                answer += "\n\n> ⚠️ 多Agent模式异常，已降级到单Agent模式"

            # H3: 读取三维充分性评分（如果之前未通过事件拿到）
            for k, state_k in [("text","completeness_text_score"),
                               ("image","completeness_image_score"),
                               ("script","completeness_script_score")]:
                if completeness.get(k, 0) <= 0 and result.get(state_k):
                    completeness[k] = float(result[state_k])
            # H1: image_origins
            if (not image_origins) and result.get("image_origins"):
                image_origins = list(result["image_origins"])
            # H2: storyboard 优先 data.storyboard > result.storyboard
            if (not storyboard_data) and data.get("storyboard"):
                storyboard_data = data["storyboard"]
            if (not storyboard_data) and result.get("video_storyboard"):
                storyboard_data = result["video_storyboard"]
            # 如果脚本已 done 且有 final_video，保证 video_gallery 包含它
            final_vid_from_sb = None
            if isinstance(storyboard_data, dict) and storyboard_data.get("status") == "done" and storyboard_data.get("final_video"):
                final_vid_from_sb = storyboard_data["final_video"]
                if final_vid_from_sb and final_vid_from_sb not in (video_gallery or []):
                    video_gallery = list(video_gallery or []) + [final_vid_from_sb]

            result_steps = result.get("_steps_timeline", steps_timeline)
            timeline_html = _mm_timeline_html(result_steps, active_agent=None, loading=False)

            final_sources = result.get("sources", [])
            if final_sources:
                sources_html = _mm_format_sources(final_sources)

            # Prefer already-merged galleries from ChatService (streaming + final combined)
            svc_images = data.get("image_gallery")
            svc_videos = data.get("video_gallery")
            if svc_images is not None:
                image_gallery = svc_images if isinstance(svc_images, list) else [svc_images]
            else:
                # Fallback to merging from final result manually
                gen_images = result.get("images", [])
                gen_charts = result.get("charts", [])
                all_media = gen_images + gen_charts
                if all_media:
                    image_gallery = all_media
            if svc_videos is not None:
                video_gallery = svc_videos if isinstance(svc_videos, list) else [svc_videos]
            else:
                gen_videos = result.get("videos", [])
                if gen_videos:
                    video_gallery = gen_videos

            final_audio = result.get("audio_path", "") or data.get("audio_path", "") or audio_path

            stats_html = _mm_result_stats_html(result)
            final_status = _mm_status_html("done", "多Agent协作完成")
            if stats_html:
                final_status = stats_html + final_status

            final_history = history_with_user + [{"role": "assistant", "content": answer}]

            yield (
                final_history, sources_html, final_status, timeline_html,
                image_gallery if image_gallery else None,
                video_gallery[0] if video_gallery else None,
                final_audio or None,
                _g_html(image_gallery),
                _s_html(storyboard_data),
                _c_html(), _build_pending_sb(),
            )

    logger.info("Multi-agent chat completed")


def _delete_all_documents() -> tuple:
    logger.info("Deleting all documents via DocumentService")
    result = doc_svc.delete_all()
    refreshed = _after_doc_change()
    return (result.get("message", "已清空知识库"), *refreshed)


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

    logger.info("Searching knowledge via SearchService: %s", query[:50])
    start = time.time()
    try:
        result = search_svc.search(
            query.strip(),
            top_k=int(top_k),
            strategy=strategy,
            rerank=rerank,
            category=category,
            selected_docs=selected_docs if selected_docs else None,
            exclude_test=exclude_test,
        )
        elapsed = round(time.time() - start, 2)

        if result.get("error"):
            raise RuntimeError(result.get("error"))

        chunks = result.get("chunks", [])
        strategy_label = _strategy_label(strategy)
        route_meta = result.get("route_meta") or {}
        if route_meta:
            strategy_label += f' <span class="route-hint" title="{_escape_html(route_meta.get("reason", ""))}">({route_meta.get("confidence", 0):.0%})</span>'
        rerank_label = "已重排" if rerank else "未重排"

        history_entry = {
            "query": query.strip(),
            "strategy": strategy,
            "rerank": rerank,
            "time": datetime.now().strftime("%m-%d %H:%M"),
            "count": len(chunks),
        }
        new_history = [history_entry] + [h for h in history_state if h["query"] != query.strip()]
        new_history = new_history[:10]

        search_result, sources, info, prev_upd, next_upd = _render_search_page(chunks, 1, query.strip())
        strategy_header = (
            f'<div class="search-strategy-bar">'
            f'<span>检索策略：<span class="badge">{strategy_label}</span></span>'
            f'<span>重排：{rerank_label}</span>'
            f'<span>耗时：{elapsed}s</span>'
            f'</div>'
        )
        search_result = strategy_header + search_result
        return search_result, sources, info, chunks, 1, prev_upd, next_upd, new_history, _format_history_html(new_history), query.strip()
    except Exception as e:
        logger.exception("Search failed: %s", e)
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
            '<div class="header-glow" aria-hidden="true"></div>'
            '<div class="header-orb orb-1" aria-hidden="true"></div>'
            '<div class="header-orb orb-2" aria-hidden="true"></div>'
            '<div class="header-content">'
            '<div class="brand-tag">iFlytek Hardware RAG</div>'
            '<h1>硬件说明书智能体</h1>'
            '<p>知识库优先，必要时联网补充。支持经典单Agent（ReAct / Plan-Solve / Reflection）与多模态多Agent协作（图文问答 · 语音播报）双模式。</p>'
            '<div class="header-capabilities">'
            '<span class="capability-tag"><i></i>语义检索</span>'
            '<span class="capability-tag"><i></i>引用溯源</span>'
            '<span class="capability-tag"><i></i>多Agent协作</span>'
            '</div>'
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
                        # Mode toggle: custom segmented control via hidden Radio + HTML
                        agent_mode = gr.Radio(
                            choices=[("single", "single"), ("multi", "multi")],
                            value="single",
                            show_label=False,
                            visible=True,
                            elem_id="agent-mode-radio",
                            elem_classes=["agent-mode-hidden"],
                        )
                        gr.HTML(
                            '<div class="mode-switch-wrap" id="mode-switch">'
                            '<div class="mode-option active" data-mode="single" onclick="switchAgentMode(\'single\')">'
                            '<span class="mode-icon">💬</span><span>经典模式</span>'
                            '<span class="mode-badge">单 Agent</span></div>'
                            '<div class="mode-option" data-mode="multi" onclick="switchAgentMode(\'multi\')">'
                            '<span class="mode-icon">🎨</span><span>多模态</span>'
                            '<span class="mode-badge">多 Agent</span></div>'
                            '</div>'
                        )
                        # Dynamic header (changes based on mode)
                        mm_header = gr.HTML(
                            '<div class="agent-header-dynamic" id="agent-header">'
                            '<div class="agent-title">LangChain 硬件智能体</div>'
                            '<div class="agent-sub">先检索说明书，不足时再联网；回答可溯源到引用片段</div>'
                            '<div class="capability-row">'
                            '<span class="capability-pill text">📝 知识库检索</span>'
                            '<span class="capability-pill web">🌐 联网增强</span>'
                            '<span class="capability-pill text">📎 引用溯源</span>'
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
                            # Image upload card (visible only in multimodal mode)
                            with gr.Column(visible=False, elem_classes=["mm-upload-card"]) as mm_image_upload:
                                gr.HTML(
                                    '<div class="upload-title">'
                                    '<span>📷 上传图片（支持多选）</span>'
                                    '</div>'
                                )
                                mm_image_files = gr.File(
                                    label="",
                                    file_count="multiple",
                                    file_types=["image"],
                                    type="filepath",
                                    container=False,
                                    elem_classes=["mm-file-input"],
                                )
                                gr.HTML('<div class="upload-hint">上传产品截图或实物照片，视觉专家将通过 OCR 识别图片内容辅助回答</div>')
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

                        # Multimodal output area (visible only in multi-agent mode)
                        with gr.Column(visible=False, elem_classes=["mm-output-area"]) as mm_output_area:
                            with gr.Tabs():
                                with gr.TabItem("🖼 图片 / 图表"):
                                    # H1: 优先用 HTML 渲染带来源角标的网格（保留原生Gallery作兜底）
                                    mm_gallery_html = gr.HTML(
                                        '<div class="mm-gallery-empty">🖼 暂无生成图片<br><span class="empty-hint">勾选「图片生成」并在提问中要求图文结合即可</span></div>',
                                        elem_classes=["mm-gallery-html-wrap"],
                                    )
                                    with gr.Accordion("原始 Gallery（兜底视图）", open=False):
                                        mm_gallery = gr.Gallery(
                                            label="",
                                            show_label=False,
                                            columns=3,
                                            height=220,
                                            object_fit="contain",
                                            elem_classes=["mm-output-card"],
                                        )
                                with gr.TabItem("🎬 视频脚本"):
                                    # H2: 分镜预览卡片 + 操作按钮
                                    mm_storyboard_panel = gr.HTML(
                                        '<div class="mm-gallery-empty">🎬 暂无视频脚本<br><span class="empty-hint">提问中包含「演示/视频」且已生成图文回答时，将自动产出分镜脚本供确认</span></div>',
                                    )
                                    with gr.Row(elem_classes=["video-storyboard-actions"]):
                                        mm_btn_confirm_video = gr.Button(
                                            "✅ 确认并生成视频",
                                            variant="primary",
                                            size="sm",
                                        )
                                        mm_btn_skip_video = gr.Button(
                                            "⏭ 跳过视频生成",
                                            variant="secondary",
                                            size="sm",
                                        )
                                with gr.TabItem("🎬 生成视频"):
                                    mm_video = gr.Video(
                                        label="",
                                        show_label=False,
                                        elem_classes=["mm-output-card"],
                                    )
                                with gr.TabItem("🔊 语音播报"):
                                    mm_audio = gr.Audio(
                                        label="",
                                        show_label=False,
                                        type="filepath",
                                        elem_classes=["mm-output-card"],
                                    )
                        # 存储待确认的视频脚本上下文（供 Button 回调使用）
                        mm_pending_storyboard_state = gr.State({})

                    with gr.Column(scale=1, min_width=250, elem_classes=["panel-right"]):
                        # Classic settings (visible in single-agent mode)
                        with gr.Column(elem_classes=["settings-card", "classic-only"]) as classic_settings:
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
                        # Multimodal settings (visible in multi-agent mode)
                        with gr.Column(visible=False, elem_classes=["settings-card", "mm-only"]) as mm_features:
                            gr.HTML(_section("多模态功能"))
                            mm_enable_tts = gr.Checkbox(
                                label="🔊 语音播报 · Qwen3-TTS",
                                value=True,
                                elem_classes=["mm-toggle"],
                            )
                            mm_enable_image_gen = gr.Checkbox(
                                label="📷 图片生成 · Z-Image",
                                value=True,
                                elem_classes=["mm-toggle"],
                            )
                            mm_enable_video_gen = gr.Checkbox(
                                label="🎬 视频生成 · 通义万相",
                                value=True,
                                elem_classes=["mm-toggle"],
                            )
                            # H3: 三维充分性评分徽章（方案C1）
                            gr.HTML(_section("资料充分性评估"))
                            mm_completeness_panel = gr.HTML(
                                '<div class="mm-completeness-bar"></div>',
                            )
                            gr.HTML(_section("Agent 协作状态"))
                            mm_agent_status = gr.HTML(
                                '<div class="agent-orb"><span class="orb-dot idle"></span>'
                                '<span>等待任务…</span></div>'
                            )
                            # 给右侧 panel 也放一个执行轨迹时间线
                            gr.HTML(_section("执行轨迹时间线"))
                            # (实际时间线使用 agent_trace_panel，此处保留占位以统一布局)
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
            agent_mode,
            mm_image_files,
            mm_enable_tts,
            mm_enable_image_gen,
            mm_enable_video_gen,
        ]
        # H* 扩展：chat_outputs 从 7 → 11（追加 gallery_html / storyboard_panel / completeness_panel / pending_storyboard_state）
        chat_outputs = [
            chatbot,                # 0
            chat_sources_panel,     # 1
            chat_status,            # 2  (含 agent orb status)
            agent_trace_panel,      # 3  (timeline trace)
            mm_gallery,             # 4  原生 Gallery（兜底）
            mm_video,               # 5  Video 组件
            mm_audio,               # 6  Audio 组件
            mm_gallery_html,        # 7  H1: 带来源角标的 HTML Grid
            mm_storyboard_panel,    # 8  H2: 分镜脚本预览卡片
            mm_completeness_panel,  # 9  H3: 三维充分性徽章
            mm_pending_storyboard_state,  # 10 State：存储待确认脚本上下文
        ]
        # 默认空值（给 single-agent / clear 场景 pad）
        _DEF_GALLERY_HTML = _mm_gallery_with_badges_html(None, None)
        _DEF_STORYBOARD_HTML = _mm_storyboard_card_html(None)
        _DEF_COMPLETENESS_HTML = _mm_completeness_pills_html(None, None, None)
        _DEF_PENDING_SB: dict = {}

        def _submit_chat(
            msg, hist, cat, strat, tk, rr, docs, ex_test,
            paradigm, enable_web, mode, images, en_tts, en_img, en_video,
        ):
            if mode == "multi":
                # Multi-agent multimodal path（chat_multiagent batch = 11-tuple = chat_outputs 11 项）
                pending_ctx: dict = _DEF_PENDING_SB
                last_storyboard: dict | None = None
                last_relevant: list = []
                last_gen_imgs: list = []
                last_question = msg
                for i, batch in enumerate(
                    chat_multiagent(msg, hist, images, en_tts, en_img, en_video)
                ):
                    # 同步 pending_ctx（由 chat_multiagent 的第 11 项 pending_sb_state 驱动）
                    if len(batch) >= 11 and isinstance(batch[10], dict):
                        if batch[10]:
                            pending_ctx = batch[10]
                    # 11 (chat_outputs) + 1 (chat_input 清空) = 12，严格匹配 outputs 长度
                    if len(batch) >= 11:
                        inp = "" if i == 0 else gr.update()
                        yield (*batch, inp)
                    else:
                        inp = "" if i == 0 else gr.update()
                        # 兼容旧短 batch：pad 到 11 + inp = 12
                        yield (*batch, _DEF_GALLERY_HTML, _DEF_STORYBOARD_HTML,
                               _DEF_COMPLETENESS_HTML, pending_ctx or _DEF_PENDING_SB, inp)
            else:
                # Single-agent path (pad 7 → 11)
                for i, batch in enumerate(
                    chat_with_assistant(msg, hist, cat, strat, tk, rr, docs, ex_test, paradigm, enable_web)
                ):
                    # batch = (chatbot, sources, status, trace) → pad 到 11 + chat_input
                    inp = "" if i == 0 else gr.update()
                    yield (*batch, None, None, None,
                           _DEF_GALLERY_HTML, _DEF_STORYBOARD_HTML,
                           _DEF_COMPLETENESS_HTML, _DEF_PENDING_SB, inp)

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

        def _clear_chat_all():
            result = clear_chat_session()
            # result = (chatbot, sources, status, trace) → 扩展到 11
            return (*result, None, None, None,
                    _DEF_GALLERY_HTML, _DEF_STORYBOARD_HTML,
                    _DEF_COMPLETENESS_HTML, _DEF_PENDING_SB)

        chat_clear_btn.click(_clear_chat_all, outputs=chat_outputs)

        # ============ H2: 视频脚本 确认 / 跳过 按钮回调 ============
        def _handle_confirm_video(
            pending_state: dict,
            hist_chatbot: list,  # 即 chatbot 的 value（历史记录）
            sources_html: str,
            status_html: str,
            trace_html: str,
            gallery_val,
            video_val,
            audio_val,
            gallery_html_val: str,
            storyboard_html_val: str,
            completeness_html_val: str,
        ):
            """用户点击「确认并生成视频」：走轻量 confirm_and_generate_video 流式生成。

            Inputs: 全部是当前 UI 各组件的值（由 click 传入）
            Outputs: 11 outputs + chat_input（共12），与 _submit_chat 一致
            """
            # pending_state 为空的话尝试通过 storyboard 重新触发全流程也没意义，提示即可
            if not pending_state or not pending_state.get("storyboard"):
                sb_fallback = {"shots": [], "status": "error", "error": "未找到待确认的视频脚本，请重新发起提问（并确保问题中含有「演示」或「视频」关键词）。"}
                new_story_html = _mm_storyboard_card_html(sb_fallback)
                yield (hist_chatbot, sources_html, status_html, trace_html,
                       gallery_val, video_val, audio_val,
                       gallery_html_val or _DEF_GALLERY_HTML,
                       new_story_html,
                       completeness_html_val or _DEF_COMPLETENESS_HTML,
                       _DEF_PENDING_SB,
                       gr.update())
                return

            question = str(pending_state.get("question") or "")
            storyboard = dict(pending_state["storyboard"])
            relevant_images = list(pending_state.get("relevant_images") or [])
            generated_images = list(pending_state.get("generated_images") or [])
            # 强制把 status 设置为 confirmed，让 content_agent 生成
            storyboard["status"] = "confirmed"

            # 开场：generating shimmer
            sb_generating = dict(storyboard); sb_generating["status"] = "generating"
            yield (
                hist_chatbot, sources_html,
                _mm_status_html("loading", "🎬 视频合成中（通过分镜逐镜生成）…"),
                trace_html,
                gallery_val, video_val, audio_val,
                gallery_html_val or _mm_gallery_with_badges_html(
                    ([g["name"] if hasattr(g, "name") else g for g in (gallery_val or [])] if isinstance(gallery_val, list) else None) or None,
                    pending_state.get("image_origins"),
                ),
                _mm_storyboard_card_html(sb_generating),
                completeness_html_val or _DEF_COMPLETENESS_HTML,
                _DEF_PENDING_SB,  # 清空 pending 防止重复点击
                gr.update(),
            )
            video_paths_collected: list[str] = []
            last_audio = audio_val
            final_error = ""
            try:
                for ev in chat_svc.confirm_video_and_generate(
                    question,
                    storyboard,
                    relevant_images=relevant_images,
                    generated_images=generated_images,
                ):
                    k = ev.get("event")
                    d = ev.get("data", {})
                    if k == "status":
                        yield (
                            hist_chatbot, sources_html,
                            _mm_status_html("loading", d.get("status") or "视频合成中…"),
                            trace_html,
                            gallery_val,
                            (video_paths_collected[-1] if video_paths_collected else video_val),
                            d.get("audio_path") or last_audio,
                            gallery_html_val or _DEF_GALLERY_HTML,
                            _mm_storyboard_card_html(sb_generating),
                            completeness_html_val or _DEF_COMPLETENESS_HTML,
                            _DEF_PENDING_SB,
                            gr.update(),
                        )
                    elif k == "video":
                        vp = d.get("video_path") or d.get("path")
                        if vp:
                            video_paths_collected.append(vp)
                        sb_done = dict(sb_generating)
                        if vp:
                            sb_done["status"] = "done"
                            sb_done["final_video"] = vp
                        yield (
                            hist_chatbot, sources_html,
                            _mm_status_html("loading", "🎬 单镜视频已合成，继续处理…"),
                            trace_html,
                            gallery_val, vp or video_val,
                            d.get("audio_path") or last_audio,
                            gallery_html_val or _DEF_GALLERY_HTML,
                            _mm_storyboard_card_html(sb_done),
                            completeness_html_val or _DEF_COMPLETENESS_HTML,
                            _DEF_PENDING_SB,
                            gr.update(),
                        )
                    elif k == "audio":
                        last_audio = d.get("audio_path") or last_audio
                    elif k == "error":
                        final_error = str(d.get("message") or d.get("error") or "未知错误")
                    elif k == "done":
                        res = d.get("result") or d
                        final_vp = res.get("video_path") or res.get("path")
                        if final_vp and final_vp not in video_paths_collected:
                            video_paths_collected.append(final_vp)
                        final_sb = dict(storyboard)
                        if not final_error and final_vp:
                            final_sb["status"] = "done"
                            final_sb["final_video"] = final_vp
                        elif final_error:
                            final_sb["status"] = "error"
                            final_sb["error"] = final_error
                        else:
                            final_sb["status"] = "failed"
                            final_sb["error"] = res.get("error") or "未生成视频文件"
                        final_video_show = (final_vp or (video_paths_collected[-1] if video_paths_collected else video_val))
                        yield (
                            hist_chatbot, sources_html,
                            _mm_status_html("done" if final_sb.get("status") == "done" else "loading",
                                            "✔ 视频生成完成" if final_sb.get("status") == "done" else
                                            "❌ 视频生成失败：" + str(final_sb.get("error", "未知原因"))[:32]),
                            trace_html,
                            gallery_val, final_video_show,
                            res.get("audio_path") or last_audio or audio_val,
                            gallery_html_val or _DEF_GALLERY_HTML,
                            _mm_storyboard_card_html(final_sb),
                            completeness_html_val or _DEF_COMPLETENESS_HTML,
                            _DEF_PENDING_SB,
                            gr.update(),
                        )
                        return
            except Exception as _e:
                logger.exception("confirm_and_generate 回调异常")
                sb_err = dict(storyboard)
                sb_err["status"] = "error"
                sb_err["error"] = str(_e)
                yield (
                    hist_chatbot, sources_html,
                    _mm_status_html("loading", f"⚠️ 视频生成异常：{str(_e)[:40]}"),
                    trace_html,
                    gallery_val, video_val, audio_val,
                    gallery_html_val or _DEF_GALLERY_HTML,
                    _mm_storyboard_card_html(sb_err),
                    completeness_html_val or _DEF_COMPLETENESS_HTML,
                    _DEF_PENDING_SB,
                    gr.update(),
                )
                return

        def _handle_skip_video(
            pending_state: dict,
            hist: list,
            sources_html: str,
            status_html: str,
            trace_html: str,
            gallery_val,
            video_val,
            audio_val,
            gallery_html_val: str,
            storyboard_html_val: str,
            completeness_html_val: str,
        ):
            """用户点击「跳过视频生成」：更新 storyboard 状态为 user_skipped，清空 pending。"""
            sb_skip: dict = {"shots": [], "status": "user_skipped"}
            if pending_state and pending_state.get("storyboard"):
                sb_skip = dict(pending_state["storyboard"])
                sb_skip["status"] = "user_skipped"
            return (
                hist, sources_html,
                _mm_status_html("done", "⏭ 已跳过视频生成"),
                trace_html,
                gallery_val, video_val, audio_val,
                gallery_html_val or _DEF_GALLERY_HTML,
                _mm_storyboard_card_html(sb_skip),
                completeness_html_val or _DEF_COMPLETENESS_HTML,
                _DEF_PENDING_SB,  # 清空 pending
                gr.update(),
            )

        # 把当前所有 UI 槽位传入回调，保证流式更新时能把所有值原样回显（除了被修改的字段）
        _confirm_inputs = [
            mm_pending_storyboard_state,
            chatbot,
            chat_sources_panel,
            chat_status,
            agent_trace_panel,
            mm_gallery,
            mm_video,
            mm_audio,
            mm_gallery_html,
            mm_storyboard_panel,
            mm_completeness_panel,
        ]
        _confirm_outputs = [*chat_outputs, chat_input]
        mm_btn_confirm_video.click(
            _handle_confirm_video,
            inputs=_confirm_inputs,
            outputs=_confirm_outputs,
        )
        mm_btn_skip_video.click(
            _handle_skip_video,
            inputs=_confirm_inputs,
            outputs=_confirm_outputs,
        )

        # ============ 同步 pending_storyboard_state： ============
        # 通过一个单独的 change 监听，当 storyboard_panel 的 HTML 内容包含 "待人工确认" 时，
        # 在后端把最近一次 storyboard 注入 State。考虑到 Gradio 的事件机制较繁琐，
        # 我们采用更简单做法：在 chat_multiagent 的 done 事件里把 storyboard 上下文
        # 直接放进 yield 的第 10 个输出（已在 chat_multiagent 中实现的 pending_storyboard_state）。
        # 下面补一个 chat_multiagent 里把 storyboard_data 同步到 state 的小 wrapper：
        # （为保持生成器干净，由 _submit_chat 外层完成；此处为冗余保证 no-op）

        # Mode toggle: show/hide components based on mode
        _header_single = (
            '<div class="agent-header-dynamic">'
            '<div class="agent-title">LangChain 硬件智能体</div>'
            '<div class="agent-sub">先检索说明书，不足时再联网；回答可溯源到引用片段</div>'
            '<div class="capability-row">'
            '<span class="capability-pill text">📝 知识库检索</span>'
            '<span class="capability-pill web">🌐 联网增强</span>'
            '<span class="capability-pill text">📎 引用溯源</span>'
            '</div></div>'
        )
        _header_multi = (
            '<div class="agent-header-dynamic">'
            '<div class="agent-title">多模态多Agent协作系统</div>'
            '<div class="agent-sub">5个专家Agent协作 · 图文问答 · 视频演示 · 语音播报</div>'
            '<div class="capability-row">'
            '<span class="capability-pill text">📝 文本问答</span>'
            '<span class="capability-pill image">🖼 图文结合</span>'
            '<span class="capability-pill video">🎬 视频演示</span>'
            '<span class="capability-pill audio">🔊 语音播报</span>'
            '<span class="capability-pill chart">📊 图表生成</span>'
            '</div></div>'
        )

        def _toggle_mode(mode):
            if mode == "multi":
                return (
                    gr.update(visible=False),   # classic_settings
                    gr.update(visible=True),    # mm_features
                    gr.update(visible=True),    # mm_image_upload (card)
                    gr.update(visible=True),    # mm_output_area
                    gr.update(value=_header_multi),  # mm_header
                )
            return (
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(value=_header_single),
            )

        agent_mode.change(
            _toggle_mode,
            inputs=[agent_mode],
            outputs=[classic_settings, mm_features, mm_image_upload, mm_output_area, mm_header],
        )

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
