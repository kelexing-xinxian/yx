"""ffmpeg 自动下载 & 路径解析工具（Windows 便携版，无需管理员权限）。

解决：用户机器未装 ffmpeg 时自动下载 Gyan.dev 的 essentials 便携版，
解压到 settings.FFMPEG_DIR，并返回 ffmpeg/ffprobe 可执行路径。
同时兼容 imageio-ffmpeg 附带的 ffmpeg 二进制（pip 已装 imageio-ffmpeg 时优先）。
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import requests

from config.settings import FFMPEG_DIR, FFMPEG_EXE, FFPROBE_EXE, ensure_dirs

logger = logging.getLogger(__name__)

_FFMPEG_GYAN_ESSENTIALS_URL = (
    "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
)


def _imageio_ffmpeg_path() -> Path | None:
    """如果安装了 imageio-ffmpeg，优先用它内置的 ffmpeg（跨平台已验证）。"""
    try:
        import imageio_ffmpeg
        exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
        if exe.exists():
            return exe
    except Exception:
        return None
    return None


def _system_ffmpeg_path(exe_name: str = "ffmpeg") -> Path | None:
    """查找 PATH 中的 ffmpeg/ffprobe。"""
    exe = shutil.which(exe_name)
    return Path(exe) if exe else None


def _download_and_extract_gyan() -> bool:
    """下载 Gyan.dev essentials 便携版并解压到 FFMPEG_DIR。

    解压后目录结构：FFMPEG_DIR/bin/ffmpeg.exe, ffprobe.exe
    """
    ensure_dirs()
    FFMPEG_DIR.mkdir(parents=True, exist_ok=True)
    # 1) 如果已经解压过，跳过
    if FFMPEG_EXE.exists() and FFPROBE_EXE.exists():
        return True

    zip_path = FFMPEG_DIR / "ffmpeg-release-essentials.zip"
    if not zip_path.exists():
        logger.info("Downloading ffmpeg essentials from gyan.dev ...")
        try:
            with requests.get(_FFMPEG_GYAN_ESSENTIALS_URL, stream=True, timeout=15) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", "0"))
                downloaded = 0
                with open(zip_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if total:
                                pct = downloaded * 100 // total
                                if pct % 10 == 0:
                                    logger.info("ffmpeg download: %d%%", pct)
        except Exception as e:
            logger.error("ffmpeg download failed: %s", e)
            if zip_path.exists():
                try:
                    zip_path.unlink()
                except Exception:
                    pass
            return False

    # 2) 解压
    logger.info("Extracting ffmpeg zip -> %s", FFMPEG_DIR)
    try:
        with zipfile.ZipFile(zip_path) as z:
            # 找顶层目录，如 ffmpeg-7.1-essentials_build
            top_dir = None
            for name in z.namelist():
                parts = Path(name).parts
                if len(parts) > 1 and parts[0].lower().startswith("ffmpeg"):
                    top_dir = parts[0]
                    break
            z.extractall(FFMPEG_DIR)

        # 3) 把顶层子目录下的 bin/* 搬到 FFMPEG_DIR/bin/
        if top_dir:
            src_bin = FFMPEG_DIR / top_dir / "bin"
            dst_bin = FFMPEG_DIR / "bin"
            dst_bin.mkdir(parents=True, exist_ok=True)
            for exe in ("ffmpeg.exe", "ffprobe.exe", "ffplay.exe"):
                if (src_bin / exe).exists():
                    try:
                        shutil.move(str(src_bin / exe), str(dst_bin / exe))
                    except Exception as e:
                        logger.warning("move %s failed: %s", exe, e)
                        try:
                            shutil.copy2(str(src_bin / exe), str(dst_bin / exe))
                        except Exception:
                            pass
            # 删除解压后的原始大目录
            try:
                shutil.rmtree(FFMPEG_DIR / top_dir, ignore_errors=True)
            except Exception:
                pass

        # 清理 zip
        try:
            zip_path.unlink()
        except Exception:
            pass
    except Exception as e:
        logger.error("ffmpeg extract failed: %s", e)
        return False

    return FFMPEG_EXE.exists() and FFPROBE_EXE.exists()


def get_ffmpeg_path(auto_install: bool = True) -> Path:
    """获取 ffmpeg 可执行文件路径；找不到时按策略自动安装。

    搜索顺序：FFMPEG_EXE (settings显式) → imageio-ffmpeg → system PATH → gyan.dev下载
    """
    if FFMPEG_EXE and Path(FFMPEG_EXE).exists():
        _inject_ffmpeg_dir_into_path()
        return Path(FFMPEG_EXE)
    p = _imageio_ffmpeg_path()
    if p and p.exists():
        _inject_imageio_into_path(p)
        return p
    p = _system_ffmpeg_path("ffmpeg")
    if p and p.exists():
        return p
    if auto_install and _download_and_extract_gyan() and FFMPEG_EXE.exists():
        _inject_ffmpeg_dir_into_path()
        return Path(FFMPEG_EXE)
    # 最后兜底：抛错给上层（上层会走无音轨/纯图兜底）
    raise RuntimeError(
        "ffmpeg 不可用：请检查网络后重试，或手动安装 ffmpeg 并加入 PATH。"
    )


def get_ffprobe_path(auto_install: bool = True) -> Path:
    if FFPROBE_EXE and Path(FFPROBE_EXE).exists():
        _inject_ffmpeg_dir_into_path()
        return Path(FFPROBE_EXE)
    p = _system_ffmpeg_path("ffprobe")
    if p and p.exists():
        return p
    # imageio-ffmpeg 不带 ffprobe，下载gyan版
    if auto_install and _download_and_extract_gyan() and FFPROBE_EXE.exists():
        _inject_ffmpeg_dir_into_path()
        return Path(FFPROBE_EXE)
    raise RuntimeError("ffprobe 不可用，请安装 ffmpeg（含 ffprobe）。")


def _inject_ffmpeg_dir_into_path() -> None:
    """把 FFMPEG_DIR/bin 加到 os.environ['PATH'] 首部，保证moviepy等能找到。"""
    bin_dir = str((FFMPEG_DIR / "bin").resolve())
    if bin_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


def _inject_imageio_into_path(imageio_exe: Path) -> None:
    d = str(imageio_exe.parent.resolve())
    if d not in os.environ.get("PATH", ""):
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


def ensure_ffmpeg_ready() -> tuple[Path | None, Path | None, str]:
    """快速探测：返回 (ffmpeg_path | None, ffprobe_path | None, status_description)。

    不会抛异常，供 preflight 脚本调用。
    """
    status = []
    fp, fpp = None, None
    try:
        fp = get_ffmpeg_path(auto_install=True)
        status.append(f"ffmpeg={fp}")
    except Exception as e:
        status.append(f"ffmpeg=NOT_AVAILABLE: {e}")
    try:
        fpp = get_ffprobe_path(auto_install=True)
        status.append(f"ffprobe={fpp}")
    except Exception as e:
        status.append(f"ffprobe=NOT_AVAILABLE: {e}")
    # 实际执行 ffmpeg -version 验证
    if fp is not None:
        try:
            out = subprocess.run(
                [str(fp), "-version"], capture_output=True, text=True, timeout=15
            )
            first_line = (out.stdout or "").splitlines()[0] if out.stdout else out.stderr[:100]
            status.append(f"ffmpeg_version={first_line[:120]}")
        except Exception as e:
            status.append(f"ffmpeg_version_check_failed: {e}")
    return fp, fpp, " ; ".join(status)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    fp, fpp, desc = ensure_ffmpeg_ready()
    print(desc)
    print("FFMPEG:", fp)
    print("FFPROBE:", fpp)
    sys.exit(0 if fp and fpp else 1)
