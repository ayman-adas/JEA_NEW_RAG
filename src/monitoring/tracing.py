import time
import uuid
from typing import Any, Dict, List, Optional


class TraceRecorder:
    """Structured per-request trace across pipeline stages."""

    def __init__(self, request_id: Optional[str] = None) -> None:
        self.request_id = request_id or RequestTracer.generate_request_id()
        self.started_at = time.perf_counter()
        self.stages: List[Dict[str, Any]] = []

    def record(self, stage: str, duration_ms: Optional[float] = None, **meta: Any) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "stage": stage,
            "offset_ms": round((time.perf_counter() - self.started_at) * 1000.0, 1),
        }
        if duration_ms is not None:
            entry["duration_ms"] = round(float(duration_ms), 1)
        if meta:
            entry["meta"] = meta
        self.stages.append(entry)
        return entry

    def finish(self, **summary: Any) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "total_ms": round((time.perf_counter() - self.started_at) * 1000.0, 1),
            "stages": list(self.stages),
            **summary,
        }


class RequestTracer:
    """Tracks unique request context and request IDs across all pipeline stages."""

    @staticmethod
    def generate_request_id() -> str:
        timestamp = time.strftime("%Y%m%d")
        unique_hash = uuid.uuid4().hex[:6]
        return f"{timestamp}-{unique_hash}"

    @staticmethod
    def start_trace(request_id: Optional[str] = None) -> TraceRecorder:
        return TraceRecorder(request_id=request_id)
