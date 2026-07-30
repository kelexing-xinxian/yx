"""多模态升级前置预检脚本（经验938323：证据驱动，不写空代码）。

验证 9 个关键API/能力的实际返回结构，确保后续方案落地时所有外部依赖都可用：
1. ffmpeg / ffprobe
2. 百度 access_token 获取
3. 百度文搜（实际返回结构是否匹配baidu_search.py假设）
4. 百度图搜（实际返回结构）
5. 百度OCR（实际读一张本地图）
6. DeepSeek LLM chat (deepseek-v4-pro)
7. DeepSeek chat_json（新增封装）
8. DeepSeek VL 图片描述
9. ModelScope TTS (Qwen3-TTS)
10. ModelScope Z-Image-Turbo 图片生成
11. DashScope 百炼 wanx 图片生成（探活接口，不真正生成图片以省额度）
12. DashScope 视频生成（探活task list接口）
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import requests

# 让脚本能直接从 scripts/ 目录独立运行
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from config import settings  # noqa: E402

settings.ensure_dirs()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
)
logger = logging.getLogger("preflight")

results: list[dict[str, Any]] = []


def record(name: str, ok: bool, detail: str, payload: Any = None) -> None:
    status = "✅ PASS" if ok else "⚠️ FAIL"
    short = detail[:180]
    results.append({"name": name, "ok": ok, "detail": detail, "payload": payload})
    print(f"\n{status}  {name}  ---  {short}")
    if payload is not None:
        s = json.dumps(payload, ensure_ascii=False)[:300]
        print(f"     ↳ payload sample: {s}")


# --------------------------------------------------------------------------- #
# 1. ffmpeg / ffprobe
# --------------------------------------------------------------------------- #
try:
    from src.utils.ffmpeg_utils import ensure_ffmpeg_ready

    fp, fpp, desc = ensure_ffmpeg_ready()
    ok = fp is not None
    record("ffmpeg", ok, desc)
except Exception as e:
    record("ffmpeg", False, str(e))


# --------------------------------------------------------------------------- #
# 2. Baidu access token
# --------------------------------------------------------------------------- #
token = ""
try:
    from src.multiagent.tools.baidu_search import _get_baidu_access_token

    token = _get_baidu_access_token()
    record(
        "baidu_token",
        bool(token),
        f"token_len={len(token)}",
        {"token_prefix": token[:10] + "..." if token else ""},
    )
except Exception as e:
    record("baidu_token", False, str(e))


# --------------------------------------------------------------------------- #
# 3. Baidu 文搜
# --------------------------------------------------------------------------- #
try:
    from src.multiagent.tools.baidu_search import baidu_web_search

    t0 = time.time()
    r = baidu_web_search("科大讯飞 Air3 充电方法", num_results=3)
    took = time.time() - t0
    record(
        "baidu_web_search",
        isinstance(r, str) and len(r) > 50,
        f"took={took:.1f}s, len={len(r)}",
        {"sample": r[:300]},
    )
except Exception as e:
    record("baidu_web_search", False, str(e))


# --------------------------------------------------------------------------- #
# 4. Baidu 图搜
# --------------------------------------------------------------------------- #
try:
    from src.multiagent.tools.baidu_image_search import baidu_image_search

    t0 = time.time()
    imgs = baidu_image_search("科大讯飞 Air3 USB-C 接口", num_results=3)
    took = time.time() - t0
    ok = isinstance(imgs, list) and len(imgs) > 0
    record(
        "baidu_image_search",
        ok,
        f"took={took:.1f}s, count={len(imgs)}",
        imgs[0] if imgs else None,
    )
except Exception as e:
    record("baidu_image_search", False, str(e))


# --------------------------------------------------------------------------- #
# 5. Baidu OCR（用现有本地图片：data/media/images/gen_*.png）
# --------------------------------------------------------------------------- #
img_for_ocr = ""
try:
    image_dir = settings.IMAGE_OUTPUT_DIR
    samples = sorted(image_dir.glob("*.png")) + sorted(image_dir.glob("*.jpg"))
    if samples:
        img_for_ocr = str(samples[0])
        from src.multiagent.tools.ocr_tool import ocr_recognize

        t0 = time.time()
        res = ocr_recognize(img_for_ocr)
        took = time.time() - t0
        ok = res.get("success", False) and len(res.get("full_text", "")) > 0
        record(
            "baidu_ocr",
            ok,
            f"took={took:.1f}s, len_text={len(res.get('full_text',''))}, img={Path(img_for_ocr).name}",
            {"full_text_sample": res.get("full_text", "")[:200]},
        )
    else:
        record("baidu_ocr", False, f"没有可用本地图片用于OCR测试，目录={image_dir}")
except Exception as e:
    record("baidu_ocr", False, f"{e} | img={img_for_ocr}")


# --------------------------------------------------------------------------- #
# 6. DeepSeek chat (deepseek-v4-pro)
# --------------------------------------------------------------------------- #
ds_chat_ok = False
try:
    from src.llm.deepseek_client import DeepSeekClient, DeepSeekError

    client = DeepSeekClient()
    if not DeepSeekClient.is_configured():
        record("deepseek_chat", False, "DEEPSEEK_API_KEY 未配置")
    else:
        t0 = time.time()
        msg = [
            {"role": "system", "content": "你是硬件说明书助手，回答简洁。"},
            {"role": "user", "content": "请用一句话解释什么是USB-C PD充电。限制在25字内。"},
        ]
        r = client.chat(msg, max_tokens=150, temperature=0.2)
        took = time.time() - t0
        ds_chat_ok = isinstance(r, str) and len(r) > 5
        record(
            "deepseek_chat_v4_pro",
            ds_chat_ok,
            f"took={took:.1f}s, model={client.model}",
            {"response_sample": r[:150]},
        )
except Exception as e:
    record("deepseek_chat_v4_pro", False, str(e))


# --------------------------------------------------------------------------- #
# 7. DeepSeek chat_json
# --------------------------------------------------------------------------- #
try:
    from src.llm.deepseek_client import DeepSeekClient

    client = DeepSeekClient()
    if not DeepSeekClient.is_configured():
        record("deepseek_chat_json", False, "DEEPSEEK_API_KEY 未配置")
    else:
        t0 = time.time()
        schema = {
            "score": 0.0,
            "image_score": 0.0,
            "missing_keywords": {"image": ["关键词1", "关键词2"]},
            "needs_more": True,
        }
        msgs = [
            {
                "role": "system",
                "content": "评估下面的检索资料是否充分。输出严格JSON。",
            },
            {
                "role": "user",
                "content": (
                    "问题：Air3如何充电？\n资料：只有文字说明，没有任何图片。\n"
                    "请评估text_score和image_score(0~1)，并给出missing_keywords.image（图片缺失点）。"
                ),
            },
        ]
        out = client.chat_json(msgs, schema=schema, max_tokens=500)
        took = time.time() - t0
        ok = isinstance(out, dict) and "score" in out
        record(
            "deepseek_chat_json",
            ok,
            f"took={took:.1f}s",
            out,
        )
except Exception as e:
    record("deepseek_chat_json", False, str(e))


# --------------------------------------------------------------------------- #
# 8. DeepSeek VL 图片描述（同一张图）
# --------------------------------------------------------------------------- #
try:
    from src.llm.deepseek_client import DeepSeekClient

    client = DeepSeekClient()
    if not DeepSeekClient.is_configured():
        record("deepseek_vl_describe", False, "DEEPSEEK_API_KEY 未配置")
    elif not img_for_ocr:
        record("deepseek_vl_describe", False, f"无可用图片: {img_for_ocr}")
    else:
        t0 = time.time()
        desc = client.describe_image(
            img_for_ocr,
            "请用不超过60字描述这张图片的大致内容与主题。",
            max_tokens=150,
        )
        took = time.time() - t0
        ok = len(desc) > 10
        record(
            "deepseek_vl_describe",
            ok,
            f"took={took:.1f}s, img={Path(img_for_ocr).name}",
            {"desc_sample": desc[:200]},
        )
except Exception as e:
    record("deepseek_vl_describe", False, str(e))


# --------------------------------------------------------------------------- #
# 9. ModelScope TTS
# --------------------------------------------------------------------------- #
try:
    from src.multiagent.tools.tts_tool import qwen_tts_synthesize

    if not settings.MODELSCOPE_API_TOKEN:
        record("modelscope_tts", False, "MODELSCOPE_API_TOKEN 未配置")
    else:
        t0 = time.time()
        r = qwen_tts_synthesize("您好，这是产品说明的语音播报测试。", output_path=str(settings.AUDIO_OUTPUT_DIR / "preflight_tts.wav"))
        took = time.time() - t0
        ok = r.get("success") and Path(r.get("audio_path", "")).exists()
        record(
            "modelscope_tts_qwen3",
            ok,
            f"took={took:.1f}s, size_kb={Path(r['audio_path']).stat().st_size//1024 if r.get('audio_path') and Path(r['audio_path']).exists() else 0}",
            {"engine": r.get("engine", "modelscope"), "path": r.get("audio_path","")},
        )
except Exception as e:
    record("modelscope_tts_qwen3", False, str(e))


# --------------------------------------------------------------------------- #
# 10. ModelScope Z-Image-Turbo 生图（为了省额度生成小尺寸缩略图即可）
# --------------------------------------------------------------------------- #
try:
    from src.multiagent.tools.image_gen_tool import _generate_via_modelscope

    if not settings.MODELSCOPE_API_TOKEN:
        record("modelscope_image_z_image", False, "MODELSCOPE_API_TOKEN 未配置")
    else:
        t0 = time.time()
        out_path = str(settings.IMAGE_OUTPUT_DIR / "preflight_z_image.png")
        r = _generate_via_modelscope(
            "产品说明书风格白底图标：一个USB-C充电接口的特写，专业、简洁、清晰",
            None,
            out_path,
        )
        took = time.time() - t0
        ok = r.get("success") and Path(r["image_path"]).exists()
        record(
            "modelscope_z_image_turbo",
            ok,
            f"took={took:.1f}s, size_kb={Path(r['image_path']).stat().st_size//1024 if r.get('image_path') and Path(r['image_path']).exists() else 0}",
            r,
        )
except Exception as e:
    record("modelscope_z_image_turbo", False, str(e))


# --------------------------------------------------------------------------- #
# 11. DashScope wanx 探活（仅调用任务列表接口，不真正生成以省额度）
# --------------------------------------------------------------------------- #
try:
    if not settings.DASHSCOPE_API_KEY or settings.DASHSCOPE_API_KEY == "your_dashscope_key":
        record("dashscope_probe", False, "DASHSCOPE_API_KEY 未配置或占位")
    else:
        t0 = time.time()
        url = "https://dashscope.aliyuncs.com/api/v1/tasks?page_no=1&page_size=1"
        resp = requests.get(
            url,
            headers={"Authorization": f"Bearer {settings.DASHSCOPE_API_KEY}"},
            timeout=15,
        )
        took = time.time() - t0
        ok = 200 <= resp.status_code < 500  # 只要接口可达就算探活通过
        try:
            sample = resp.json()
        except Exception:
            sample = {"status": resp.status_code, "text": resp.text[:200]}
        record(
            "dashscope_task_list_probe",
            ok,
            f"HTTP {resp.status_code}, took={took:.1f}s",
            sample if isinstance(sample, dict) else None,
        )
except Exception as e:
    record("dashscope_probe", False, str(e))


# --------------------------------------------------------------------------- #
# 12. DashScope 视频生成 task 接口探活
# --------------------------------------------------------------------------- #
try:
    if not settings.DASHSCOPE_API_KEY or settings.DASHSCOPE_API_KEY == "your_dashscope_key":
        record("dashscope_video_probe", False, "DASHSCOPE_API_KEY 未配置或占位")
    else:
        t0 = time.time()
        url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/video-generation/video-synthesis"
        # 故意不传必要参数，仅验证400/200是否可达，不真正生成
        resp = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {settings.DASHSCOPE_API_KEY}",
                "Content-Type": "application/json",
                "X-DashScope-Async": "enable",
            },
            json={"model": settings.DASHSCOPE_VIDEO_MODEL, "input": {"prompt": "test"}},
            timeout=15,
        )
        took = time.time() - t0
        ok = resp.status_code < 500
        try:
            data = resp.json()
        except Exception:
            data = {"status": resp.status_code, "text": resp.text[:200]}
        record(
            "dashscope_video_endpoint_probe",
            ok,
            f"HTTP {resp.status_code}, took={took:.1f}s",
            data if isinstance(data, dict) else None,
        )
except Exception as e:
    record("dashscope_video_endpoint_probe", False, str(e))


# --------------------------------------------------------------------------- #
# 汇总报告
# --------------------------------------------------------------------------- #
print("\n" + "=" * 80)
print(f"多模态预检汇总：共 {len(results)} 项")
passed = sum(1 for r in results if r["ok"])
failed = len(results) - passed
print(f"  ✅ PASS: {passed}")
print(f"  ⚠️  FAIL: {failed}")
for r in results:
    if not r["ok"]:
        print(f"     - FAIL {r['name']}: {str(r['detail'])[:150]}")
print("=" * 80)

# 存 JSON 报告
report_path = BASE_DIR / "report" / f"preflight_multimodal_{int(time.time())}.json"
report_path.parent.mkdir(parents=True, exist_ok=True)
with open(report_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"预检报告已保存: {report_path}")

sys.exit(0 if failed == 0 else 2)
