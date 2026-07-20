"""MinerU API client for multi-format document to Markdown conversion.
Supports: retry, connection pooling, progress callbacks, concurrent polling.
"""

from __future__ import annotations

import logging
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config.settings import (
    MINERU_API_BASE,
    MINERU_API_TOKEN,
    MINERU_MODEL_VERSION,
    MINERU_POLL_INTERVAL,
    MINERU_POLL_TIMEOUT,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float], None]


class MinerUError(Exception):
    """Raised when MinerU API operations fail."""


def _create_session(retries: int = 3) -> requests.Session:
    """Create a requests Session with retry strategy."""
    session = requests.Session()
    retry_strategy = Retry(
        total=retries,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST", "PUT"],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=10, pool_maxsize=20)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


class MinerUClient:
    """Client for MinerU v4 extract API with retry & connection pooling."""

    def __init__(
        self,
        api_token: str | None = None,
        api_base: str | None = None,
        model_version: str | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.api_token = api_token or MINERU_API_TOKEN
        self.api_base = (api_base or MINERU_API_BASE).rstrip("/")
        self.model_version = model_version or MINERU_MODEL_VERSION
        self._session = session or _create_session()

        if not self.api_token:
            raise MinerUError("MINERU_API_TOKEN is not set. Configure it in .env")

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_token}",
        }

    def submit_task(
        self,
        url: str,
        model_version: str | None = None,
        *,
        is_ocr: bool = False,
        enable_formula: bool = True,
        enable_table: bool = True,
        language: str = "ch",
        data_id: str | None = None,
    ) -> str:
        """Submit a document parsing task and return task_id."""
        endpoint = f"{self.api_base}/extract/task"
        payload: dict[str, Any] = {
            "url": url,
            "model_version": model_version or self.model_version,
            "is_ocr": is_ocr,
            "enable_formula": enable_formula,
            "enable_table": enable_table,
            "language": language,
        }
        if data_id:
            payload["data_id"] = data_id

        logger.info("Submitting MinerU task for URL: %s", url)
        response = self._session.post(endpoint, headers=self._headers, json=payload, timeout=60)
        response.raise_for_status()
        body = response.json()

        if body.get("code") != 0:
            raise MinerUError(f"MinerU submit failed: {body.get('msg', body)}")

        task_id = body.get("data", {}).get("task_id")
        if not task_id:
            raise MinerUError(f"No task_id in response: {body}")

        logger.info("MinerU task submitted: %s", task_id)
        return task_id

    def get_task_status(self, task_id: str) -> dict[str, Any]:
        """Get current task status."""
        endpoint = f"{self.api_base}/extract/task/{task_id}"
        response = self._session.get(endpoint, headers=self._headers, timeout=60)
        response.raise_for_status()
        body = response.json()

        if body.get("code") != 0:
            raise MinerUError(f"MinerU status query failed: {body.get('msg', body)}")

        return body.get("data", {})

    def poll_task(
        self,
        task_id: str,
        interval: int | None = None,
        timeout: int | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Poll task until done or failed, with progress callback."""
        interval = interval or MINERU_POLL_INTERVAL
        timeout = timeout or MINERU_POLL_TIMEOUT
        deadline = time.time() + timeout
        state_labels = {
            "pending": "等待处理",
            "running": "正在解析",
            "done": "解析完成",
            "failed": "解析失败",
        }

        while time.time() < deadline:
            data = self.get_task_status(task_id)
            state = data.get("state", "")
            progress = 0.3 + (time.time() % 60) / 600  # estimated progress

            label = state_labels.get(state, state)
            logger.info("Task %s state: %s", task_id, state)
            if on_progress:
                on_progress(f"MinerU 解析中: {label}", min(progress, 0.8))

            if state == "done":
                return data
            if state == "failed":
                err_msg = data.get("err_msg", "unknown error")
                raise MinerUError(f"MinerU task failed: {err_msg}")

            time.sleep(interval)

        raise MinerUError(f"MinerU task {task_id} timed out after {timeout}s")

    def download_and_extract(self, zip_url: str, output_dir: Path) -> Path:
        """Download result zip and extract markdown file."""
        output_dir.mkdir(parents=True, exist_ok=True)
        zip_path = output_dir / "result.zip"

        logger.info("Downloading MinerU result from: %s", zip_url)
        response = self._session.get(zip_url, timeout=300)
        response.raise_for_status()
        zip_path.write_bytes(response.content)

        extract_dir = output_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        # Remove zip to save space
        zip_path.unlink(missing_ok=True)

        md_files = sorted(extract_dir.rglob("*.md"), key=lambda p: p.stat().st_size, reverse=True)
        if not md_files:
            raise MinerUError(f"No markdown file found in zip: {zip_path}")

        main_md = md_files[0]

        # Copy to a cleaner location
        target_md = output_dir / f"{output_dir.name}.md"
        import shutil
        shutil.copy2(main_md, target_md)
        logger.info("Extracted markdown: %s", target_md)
        return target_md

    def parse_url_to_markdown(
        self,
        url: str,
        output_dir: Path,
        on_progress: ProgressCallback | None = None,
    ) -> Path:
        """Full pipeline: submit, poll, download, extract markdown."""
        task_id = self.submit_task(url)
        result = self.poll_task(task_id, on_progress=on_progress)
        zip_url = result.get("full_zip_url")
        if not zip_url:
            raise MinerUError(f"No full_zip_url in result: {result}")
        return self.download_and_extract(zip_url, output_dir)

    def upload_and_parse_local_file(
        self,
        file_path: Path,
        *,
        data_id: str | None = None,
        interval: int | None = None,
        timeout: int | None = None,
    ) -> dict[str, Any]:
        """Upload local file via batch API; MinerU auto-submits parse task."""
        endpoint = f"{self.api_base}/file-urls/batch"
        filename = file_path.name
        file_entry: dict[str, str] = {"name": filename}
        if data_id:
            file_entry["data_id"] = data_id

        payload = {
            "files": [file_entry],
            "model_version": self.model_version,
        }

        logger.info("Requesting upload URL for: %s", filename)
        response = self._session.post(endpoint, headers=self._headers, json=payload, timeout=60)
        response.raise_for_status()
        body = response.json()

        if body.get("code") != 0:
            raise MinerUError(f"MinerU file-urls failed: {body.get('msg', body)}")

        data = body.get("data", {})
        batch_id = data.get("batch_id")
        upload_urls = data.get("file_urls", [])
        if not batch_id or not upload_urls:
            raise MinerUError(f"Invalid file-urls response: {body}")

        upload_url = upload_urls[0]
        logger.info("Uploading file to MinerU OSS...")
        with open(file_path, "rb") as f:
            upload_resp = self._session.put(upload_url, data=f, timeout=300)
        if upload_resp.status_code != 200:
            raise MinerUError(f"File upload failed with status {upload_resp.status_code}")

        logger.info("Upload complete. Polling batch %s...", batch_id)
        return self.poll_batch(batch_id, interval=interval, timeout=timeout)

    def poll_batch(
        self,
        batch_id: str,
        interval: int | None = None,
        timeout: int | None = None,
    ) -> dict[str, Any]:
        """Poll batch extract results until done or failed."""
        interval = interval or MINERU_POLL_INTERVAL
        timeout = timeout or MINERU_POLL_TIMEOUT
        deadline = time.time() + timeout
        endpoint = f"{self.api_base}/extract-results/batch/{batch_id}"

        while time.time() < deadline:
            response = self._session.get(endpoint, headers=self._headers, timeout=60)
            response.raise_for_status()
            body = response.json()

            if body.get("code") != 0:
                raise MinerUError(f"MinerU batch query failed: {body.get('msg', body)}")

            results = body.get("data", {}).get("extract_result", [])
            if not results:
                time.sleep(interval)
                continue

            result = results[0]
            state = result.get("state", "")
            logger.info("Batch %s state: %s", batch_id, state)

            if state == "done":
                return result
            if state == "failed":
                raise MinerUError(f"MinerU task failed: {result.get('err_msg', 'unknown error')}")

            time.sleep(interval)

        raise MinerUError(f"MinerU batch {batch_id} timed out after {timeout}s")

    def parse_file_to_markdown(
        self,
        file_path: Path,
        output_dir: Path,
        on_progress: ProgressCallback | None = None,
    ) -> Path:
        """Parse a local file via batch upload API."""
        if not file_path.exists():
            raise MinerUError(f"File not found: {file_path}")

        if on_progress:
            on_progress("上传文件到 MinerU...", 0.1)

        result = self.upload_and_parse_local_file(file_path)
        zip_url = result.get("full_zip_url")
        if not zip_url:
            raise MinerUError(f"No full_zip_url in result: {result}")

        if on_progress:
            on_progress("下载解析结果...", 0.85)

        return self.download_and_extract(zip_url, output_dir)