from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Dict, List, Optional
from uuid import uuid4


@dataclass
class SessionState:
    session_id: str
    created_at: str
    messages: List[Dict[str, str]] = field(default_factory=list)
    last_assistant_reply: str = ""
    candidate_config: Optional[Dict[str, Any]] = None
    validated_config: Optional[Dict[str, Any]] = None
    validation_errors: List[str] = field(default_factory=list)
    validation_questions: List[str] = field(default_factory=list)
    oc_config: Optional[Dict[str, Any]] = None
    oc_result: Optional[Dict[str, Any]] = None
    trial_engine: Any = None
    trial_history: List[Dict[str, Any]] = field(default_factory=list)
    trial_done: bool = False
    final_result: Optional[Dict[str, Any]] = None
    stage: str = "workflow"
    chat_messages: List[Dict[str, Any]] = field(default_factory=list)
    protocol_raw_config: Optional[Dict[str, Any]] = None
    protocol_path: Optional[str] = None
    experiment_records: List[Dict[str, Any]] = field(default_factory=list)
    record_seq: int = 0


_STORE: Dict[str, SessionState] = {}
_LOCK = RLock()


def create_session() -> SessionState:
    sid = str(uuid4())
    state = SessionState(
        session_id=sid,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    with _LOCK:
        _STORE[sid] = state
    return state


def get_session(session_id: str) -> Optional[SessionState]:
    with _LOCK:
        return _STORE.get(session_id)


def get_or_create_session(session_id: Optional[str]) -> SessionState:
    if session_id:
        existing = get_session(session_id)
        if existing is not None:
            return existing
    return create_session()
