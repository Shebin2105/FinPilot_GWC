"""Keep transient tool exchanges well-formed before executing any part of a batch."""

from langchain_core.messages import AIMessage, BaseMessage

from app.agents.guardrails import make_error
from app.core.config import Settings
from app.models.schemas import ResearchError


def append_tool_turn(
    messages: list[BaseMessage], response: AIMessage, role: str, config: Settings,
) -> ResearchError | None:
    """Reject ambiguous batches atomically and keep the provider message intact for replay."""
    calls = response.tool_calls
    # Small batches still pass through individual scope checks and the per-call
    # budget guard. Avoid expanding pathological batches into many tool messages.
    maximum = config.agent_tool_limit if role == "briefing" else config.specialist_tool_limit
    if len(calls) > max(8, maximum):
        return make_error(role, "tool_limit_reached", "Oversized tool batch discarded before execution", config=config)
    identifiers = [call.get("id") for call in calls]
    if response.response_metadata.get("finish_reason") == "length":
        return make_error(role, "output_truncated", "Tool selection reached its completion limit", config=config)
    if (
        response.invalid_tool_calls
        or any(not identifier or not identifier.strip() for identifier in identifiers)
        or len(set(identifiers)) != len(identifiers)
        or any(not call["name"].strip() or not isinstance(call["args"], dict) for call in calls)
    ):
        return make_error(role, "malformed_output", "Invalid tool arguments or ambiguous tool call IDs", config=config)
    if calls:
        # Includes provider-specific reasoning metadata. This list is local to this
        # research loop and must never be copied to workflow state or report context.
        messages.append(response)
    return None
