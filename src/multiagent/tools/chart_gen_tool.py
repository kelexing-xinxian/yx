"""Chart generation tool using matplotlib.

Creates data visualization charts (bar, line, pie, table) from structured data.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from config.settings import IMAGE_OUTPUT_DIR

logger = logging.getLogger(__name__)

# Chinese font configuration
_CHINESE_FONTS = [
    "SimHei", "Microsoft YaHei", "STSong", "Arial Unicode MS",
    "DejaVu Sans", "sans-serif",
]


def _setup_chinese_font():
    """Configure matplotlib to display Chinese characters."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for font in _CHINESE_FONTS:
            try:
                plt.rcParams["font.sans-serif"] = [font]
                plt.rcParams["axes.unicode_minus"] = False
                break
            except Exception:
                continue
        return plt
    except ImportError:
        logger.warning("matplotlib not installed")
        return None


def generate_chart(
    chart_type: str,
    data: dict[str, Any],
    title: str = "",
    output_path: str | None = None,
) -> dict[str, Any]:
    """Generate a data visualization chart.

    Args:
        chart_type: "bar", "line", "pie", or "table"
        data: Chart data dict with keys:
            - bar/line: {"labels": [...], "values": [...], "xlabel": "", "ylabel": ""}
            - pie: {"labels": [...], "values": [...]}
            - table: {"headers": [...], "rows": [[...], ...]}
        title: Chart title
        output_path: Output file path (auto-generated if None)

    Returns:
        Dict with keys: chart_path, success, error
    """
    plt = _setup_chinese_font()
    if plt is None:
        return {"success": False, "error": "matplotlib not installed", "chart_path": ""}

    import time
    if not output_path:
        IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = str(IMAGE_OUTPUT_DIR / f"chart_{int(time.time())}.png")

    try:
        fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
        fig.patch.set_facecolor("white")

        if chart_type == "bar":
            labels = data.get("labels", [])
            values = data.get("values", [])
            colors = data.get("colors", ["#4e79a7"] * len(labels))
            bars = ax.bar(labels, values, color=colors[:len(labels)], edgecolor="white", linewidth=0.5)
            ax.set_ylabel(data.get("ylabel", ""))
            ax.set_xlabel(data.get("xlabel", ""))
            # Add value labels on bars
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.01,
                        str(val), ha="center", va="bottom", fontsize=9)

        elif chart_type == "line":
            labels = data.get("labels", [])
            values = data.get("values", [])
            ax.plot(labels, values, marker="o", linewidth=2, color="#e15759")
            ax.fill_between(range(len(values)), values, alpha=0.15, color="#e15759")
            ax.set_ylabel(data.get("ylabel", ""))
            ax.set_xlabel(data.get("xlabel", ""))
            ax.grid(True, alpha=0.3)

        elif chart_type == "pie":
            labels = data.get("labels", [])
            values = data.get("values", [])
            colors = data.get("colors", ["#4e79a7", "#f28e2c", "#e15759", "#76b7b2", "#59a14f"])
            ax.pie(values, labels=labels, autopct="%1.1f%%", colors=colors[:len(labels)],
                   startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 1.5})
            ax.axis("equal")

        elif chart_type == "table":
            ax.axis("off")
            headers = data.get("headers", [])
            rows = data.get("rows", [])
            table = ax.table(cellText=rows, colLabels=headers, loc="center",
                             cellLoc="center", colLoc="center")
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1.2, 1.5)
            # Style header
            for j in range(len(headers)):
                table[0, j].set_facecolor("#4e79a7")
                table[0, j].set_text_props(color="white", fontweight="bold")
            # Alternate row colors
            for i in range(1, len(rows) + 1):
                for j in range(len(headers)):
                    if i % 2 == 0:
                        table[i, j].set_facecolor("#f0f0f5")

        else:
            return {"success": False, "error": f"Unknown chart type: {chart_type}", "chart_path": ""}

        if title:
            ax.set_title(title, fontsize=14, fontweight="bold", pad=15)

        plt.tight_layout()
        plt.savefig(output_path, bbox_inches="tight", facecolor="white")
        plt.close()

        logger.info("Chart generated: %s (%s)", output_path, chart_type)
        return {"success": True, "chart_path": output_path, "chart_type": chart_type}

    except Exception as e:
        logger.error("Chart generation failed: %s", e)
        plt.close()
        return {"success": False, "error": str(e), "chart_path": ""}


def generate_chart_from_text(
    text_description: str,
    output_path: str | None = None,
) -> dict[str, Any]:
    """Generate a chart from a natural language description.

    Uses LLM to parse the description into chart data, then generates the chart.
    """
    from src.llm.deepseek_client import DeepSeekClient

    parse_prompt = f"""请将以下描述解析为图表数据，输出严格JSON格式（不要代码块）：

描述：{text_description}

输出格式：
{{
  "chart_type": "bar|line|pie|table",
  "title": "图表标题",
  "data": {{
    "labels": ["标签1", "标签2"],
    "values": [数值1, 数值2],
    "xlabel": "X轴标签",
    "ylabel": "Y轴标签"
  }}
}}

如果是表格数据，data格式为：
{{
  "headers": ["列1", "列2"],
  "rows": [["值1", "值2"], ["值3", "值4"]]
}}"""

    try:
        client = DeepSeekClient()
        messages = [{"role": "user", "content": parse_prompt}]
        response = client.chat(messages, max_tokens=1024)

        import re
        cleaned = re.sub(r"^```(?:json)?\s*", "", response.strip())
        cleaned = re.sub(r"\s*```$", "", cleaned)
        chart_spec = json.loads(cleaned)

        return generate_chart(
            chart_type=chart_spec.get("chart_type", "bar"),
            data=chart_spec.get("data", {}),
            title=chart_spec.get("title", ""),
            output_path=output_path,
        )
    except Exception as e:
        logger.error("Chart from text failed: %s", e)
        return {"success": False, "error": str(e), "chart_path": ""}
