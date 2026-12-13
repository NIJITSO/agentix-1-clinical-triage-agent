"""Live progress events for a running triage workflow.

The workflow nodes push short messages to a queue. The API streams the queue
to the browser, so the user sees what the agent is doing while it works.

The sink is stored in a context variable, so one run never sees the events of
another run.
"""

import contextvars
from datetime import datetime, timezone
from typing import Any, Optional

from langgraph.errors import GraphInterrupt

NODE_LABELS: dict[str, str] = {
    "intake_node": "Read the patient record (TOOL_06)",
    "safety_gate_node": "Run the safety checks (TOOL_02, red flags)",
    "orchestrator_node": "Choose the next step",
    "nlp_node": "Extract symptoms from the notes (TOOL_01)",
    "rag_node": "Search the triage protocols (TOOL_04)",
    "risk_node": "Score the clinical risk (TOOL_05)",
    "image_node": "Read the medical image (TOOL_03)",
    "follow_up_question_node": "Check for a follow-up question",
    "report_node": "Write the triage report (TOOL_07)",
    "verify_node": "Check every report statement",
    "human_validation_node": "Wait for the clinician decision",
    "documentation_node": "Save the validated record (TOOL_06)",
}

_progress_sink: contextvars.ContextVar[Optional[Any]] = contextvars.ContextVar(
    "triage_progress_sink", default=None
)


def bind_progress_sink(sink: Any) -> contextvars.Token:
    """Route progress events of the current context to this queue."""
    return _progress_sink.set(sink)


def unbind_progress_sink(token: contextvars.Token) -> None:
    reset = getattr(_progress_sink, "reset", None)
    if reset is not None:
        reset(token)


def node_label(node: str) -> str:
    return NODE_LABELS.get(node, node.replace("_", " "))


def emit_progress(
    message: str,
    status: str = "info",
    node: Optional[str] = None,
    event_type: str = "stage",
) -> None:
    """Push one event to the active stream. Never raises."""
    sink = _progress_sink.get()
    if sink is None:
        return
    try:
        sink.put_nowait(
            {
                "type": event_type,
                "message": message,
                "node": node,
                "status": status,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
    except Exception:
        # A closed or full queue must never break a clinical run.
        return


def wrap_node(name: str, node_fn: Any) -> Any:
    """Wrap a graph node so the stream shows when it starts, ends or pauses."""

    async def wrapped(state: Any) -> Any:
        emit_progress(f"Start: {node_label(name)}", status="running", node=name)
        try:
            result = await node_fn(state)
        except GraphInterrupt:
            emit_progress(f"Paused at: {node_label(name)}", status="paused", node=name)
            raise
        except Exception as exc:
            emit_progress(
                f"Failed: {node_label(name)}: {exc}", status="failed", node=name
            )
            raise
        emit_progress(f"Done: {node_label(name)}", status="done", node=name)
        return result

    return wrapped
