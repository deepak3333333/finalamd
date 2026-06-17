from typing import TypedDict, List, Dict, Any, Annotated
import operator

class AgentState(TypedDict):
    """
    Shared state for the Telecom SON Copilot LangGraph workflow.
    """
    query: str                       # Original user query
    session_id: str                  # Unique session ID
    messages: Annotated[List[Dict[str, str]], operator.add]  # Appending chat history
    history: List[Dict[str, str]]    # Retrieved conversation memory profile
    next_agent: str                  # Next node determined by supervisor
    agent_outputs: Dict[str, str]    # Accumulator of results from each agent node
    retrieved_context: str           # Context from RAG search
    discovered_features: List[Dict[str, Any]] # Newly detected features
    intermediate_steps: List[str]    # Sequence of agents visited (for visual routing logs)
    final_response: str              # Final formatted answer compiled by supervisor
    guardrail_flagged: bool          # Flag indicating if guardrails intercepted query/response
    guardrail_reason: str            # Reason for guardrail trigger
    guardrail_action: str            # Action taken (e.g. Blocked, Clean, Redacted)
