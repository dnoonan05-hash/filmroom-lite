"""Thread-safe real-time Film Processing Pipeline Status tracker."""

from __future__ import annotations

import threading
import time
from typing import Any


STAGE_TO_PILL: dict[str, str] = {
    "downloading": "download",
    "importing": "download",
    "proxying": "proxy_clip",
    "slicing": "proxy_clip",
    "uploading": "analyze",
    "analyzing": "analyze",
    "cleanup": "cleanup",
}

PILL_DEFS: list[tuple[str, str]] = [
    ("download", "Download"),
    ("proxy_clip", "Proxy / Clip"),
    ("analyze", "AI Analyse"),
    ("cleanup", "Cleanup"),
]


class PipelineTracker:
    """Tracks live stage progress across Veo download/import, proxy/clip ffmpeg work, Gemini AI, and cleanup."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._state: dict[str, Any] = self._blank_state()

    @staticmethod
    def _blank_state() -> dict[str, Any]:
        return {
            "active": False,
            "state": "idle",  # idle | running | completed | failed | cancelled
            "job_type": "",  # veo_selective | veo_auto | gemini_analysis | slice_clips
            "title": "",
            "game_id": None,
            "stage": "idle",  # idle | downloading | importing | proxying | analyzing | slicing | cleanup | completed | failed | cancelled
            "progress_pct": 0,
            "message": "Idle — ready for film processing.",
            "download": {
                "filename": "",
                "bytes_downloaded": 0,
                "total_bytes": 0,
                "speed_bps": 0.0,
                "pct": 0,
            },
            "segments": {"current": 0, "total": 0},
            "clips": {"current": 0, "total": 0},
            "plays_detected": 0,
            "errors": [],
            "error": "",
            "started_at": None,
            "finished_at": None,
            "dismissed": False,
            "retry_payload": None,
            "enabled_pills": ["download", "proxy_clip", "analyze", "cleanup"],
            "completed_pills": [],
            "failed_pill": "",
            "cancel_requested": False,
        }

    def start(
        self,
        job_type: str,
        title: str,
        game_id: int | None = None,
        stage: str = "downloading",
        message: str = "Starting...",
        enabled_pills: list[str] | None = None,
        retry_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._cancel_event.clear()
            st = self._blank_state()
            st["active"] = True
            st["state"] = "running"
            st["job_type"] = job_type
            st["title"] = title
            st["game_id"] = game_id
            st["stage"] = stage
            st["progress_pct"] = 2
            st["message"] = message
            st["started_at"] = time.time()
            st["dismissed"] = False
            st["retry_payload"] = retry_payload
            if enabled_pills is not None:
                st["enabled_pills"] = list(enabled_pills)
            self._state = st
            return self._snapshot_unlocked()

    def request_cancel(self) -> dict[str, Any]:
        """Signal the currently running background job to stop cleanly."""
        with self._lock:
            self._cancel_event.set()
            st = self._state
            if st["active"]:
                st["cancel_requested"] = True
                st["message"] = "Cancelling job — finishing current step & cleaning up..."
            return self._snapshot_unlocked()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def cancel(self, message: str = "Job cancelled by user.") -> dict[str, Any]:
        with self._lock:
            st = self._state
            st["active"] = False
            st["cancel_requested"] = False
            st["state"] = "cancelled"
            st["stage"] = "cancelled"
            st["message"] = message
            st["finished_at"] = time.time()
            st["dismissed"] = False
            return self._snapshot_unlocked()

    def update(
        self,
        *,
        stage: str | None = None,
        progress_pct: int | None = None,
        message: str | None = None,
        game_id: int | None = None,
        title: str | None = None,
        download: dict[str, Any] | None = None,
        segments: tuple[int, int] | None = None,
        clips: tuple[int, int] | None = None,
        plays_detected: int | None = None,
        mark_pill_done: str | None = None,
        add_error: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            st = self._state
            if stage is not None:
                prev_pill = STAGE_TO_PILL.get(st["stage"])
                next_pill = STAGE_TO_PILL.get(stage)
                if prev_pill and next_pill and prev_pill != next_pill and prev_pill not in st["completed_pills"]:
                    st["completed_pills"].append(prev_pill)
                st["stage"] = stage
            if mark_pill_done and mark_pill_done not in st["completed_pills"]:
                st["completed_pills"].append(mark_pill_done)
            if progress_pct is not None:
                st["progress_pct"] = max(0, min(100, int(progress_pct)))
            if message is not None:
                st["message"] = message
            if game_id is not None:
                st["game_id"] = game_id
            if title is not None:
                st["title"] = title
            if download is not None:
                st["download"].update(download)
            if segments is not None:
                st["segments"] = {"current": int(segments[0]), "total": int(segments[1])}
            if clips is not None:
                st["clips"] = {"current": int(clips[0]), "total": int(clips[1])}
            if plays_detected is not None:
                st["plays_detected"] = int(plays_detected)
            if add_error:
                err_str = str(add_error).strip()
                if err_str and err_str not in st["errors"]:
                    st["errors"].append(err_str)
                st["error"] = " | ".join(st["errors"])
            return self._snapshot_unlocked()

    def complete(
        self,
        message: str = "Processing complete.",
        plays_detected: int | None = None,
        errors: list[str] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            st = self._state
            if plays_detected is not None:
                st["plays_detected"] = int(plays_detected)
            if errors:
                for e in errors:
                    s = str(e).strip()
                    if s and s not in st["errors"]:
                        st["errors"].append(s)
            has_errors = len(st["errors"]) > 0
            st["active"] = False
            st["finished_at"] = time.time()
            st["dismissed"] = False
            if has_errors:
                prev_pill = STAGE_TO_PILL.get(st["stage"])
                st["state"] = "failed"
                st["stage"] = "failed"
                st["error"] = " | ".join(st["errors"])
                st["message"] = message or st["error"]
                if not st["failed_pill"]:
                    st["failed_pill"] = prev_pill or (st["enabled_pills"][0] if st["enabled_pills"] else "download")
            else:
                st["state"] = "completed"
                st["stage"] = "completed"
                st["progress_pct"] = 100
                st["message"] = message
                st["completed_pills"] = list(st["enabled_pills"])
            return self._snapshot_unlocked()

    def fail(self, error: str, message: str | None = None) -> dict[str, Any]:
        with self._lock:
            st = self._state
            err_str = str(error).strip() or "Unknown error"
            if err_str not in st["errors"]:
                st["errors"].append(err_str)
            cur_pill = STAGE_TO_PILL.get(st["stage"], "")
            st["failed_pill"] = cur_pill or (st["enabled_pills"][0] if st["enabled_pills"] else "download")
            st["active"] = False
            st["state"] = "failed"
            st["stage"] = "failed"
            st["error"] = " | ".join(st["errors"])
            st["message"] = message or err_str
            st["finished_at"] = time.time()
            st["dismissed"] = False
            return self._snapshot_unlocked()

    def dismiss(self) -> dict[str, Any]:
        with self._lock:
            if not self._state["active"]:
                self._state["dismissed"] = True
            return self._snapshot_unlocked()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_unlocked()

    def _snapshot_unlocked(self) -> dict[str, Any]:
        st = self._state
        now = time.time()
        elapsed = 0.0
        if st["started_at"] is not None:
            end_t = st["finished_at"] if st["finished_at"] is not None else now
            elapsed = max(0.0, round(end_t - st["started_at"], 1))

        active_pill = STAGE_TO_PILL.get(st["stage"], "")
        steps = []
        for pill_id, label in PILL_DEFS:
            if pill_id not in st["enabled_pills"]:
                p_status = "skipped"
            elif st["state"] == "failed" and st["failed_pill"] == pill_id:
                p_status = "failed"
            elif pill_id in st["completed_pills"]:
                p_status = "done"
            elif st["active"] and active_pill == pill_id:
                p_status = "active"
            else:
                p_status = "pending"
            steps.append({"id": pill_id, "label": label, "status": p_status})

        return {
            "active": st["active"],
            "state": st["state"],
            "job_type": st["job_type"],
            "title": st["title"],
            "game_id": st["game_id"],
            "stage": st["stage"],
            "progress_pct": st["progress_pct"],
            "message": st["message"],
            "download": dict(st["download"]),
            "segments": dict(st["segments"]),
            "clips": dict(st["clips"]),
            "plays_detected": st["plays_detected"],
            "errors": list(st["errors"]),
            "error": st["error"],
            "elapsed_sec": elapsed,
            "dismissed": st["dismissed"],
            "cancel_requested": st.get("cancel_requested", False),
            "retry_payload": st["retry_payload"],
            "steps": steps,
        }
