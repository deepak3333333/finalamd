import json
from langgraph.graph import StateGraph, END
from agents.state import AgentState
from config import DEFAULT_GROQ_MODEL, FAST_GROQ_MODEL
from utils.guardrails import run_input_guardrails, run_output_guardrails
from agents.nodes import (
    get_llm,
    memory_agent_node,
    rag_agent_node,
    search_agent_node,
    product_agent_node,
    app_agent_node,
    trigger_agent_node,
    impact_agent_node,
    architecture_agent_node,
    workflow_agent_node,
    troubleshooting_agent_node,
    log_agent_node,
    kpi_agent_node,
    vendor_agent_node,
    code_agent_node,
    rca_agent_node,
    doc_agent_node,
    diagram_agent_node,
    dependency_agent_node,
    recommendation_agent_node
)

# List of available sub-agents for the supervisor's routing (excluding diagram/architecture agents)
SUB_AGENTS = {
    "product_agent": "Answering questions about products (PCI, RSI, ANR, Coverage Optimization), descriptions, purposes.",
    "application_agent": "Explaining application internal steps, execution rules, inputs and outputs.",
    "trigger_agent": "Explaining trigger methods (Manual, REST API, Kafka, Scheduler, Thresholds) and dependencies.",
    "impact_agent": "Analyzing cell impact, parameters changed, neighbor cell changes, positive KPI impact, and risks.",
    "workflow_agent": "Detailing step-by-step pipeline flows (Data Collection, Candidates generation, Assignment).",
    "troubleshooting_agent": "Providing troubleshooting steps, DB issues, neighbor inconsistencies, missing counters.",
    "log_analysis_agent": "Parsing stack traces, logs (Python, Kafka, REST, Scheduler), finding root cause, severity, and resolution.",
    "kpi_agent": "Explaining telecom KPIs (RSRP, RSRQ, SINR, CSSR, Drop Rate, Accessibility, Retainability) and KPI impact.",
    "multivendor_agent": "Explaining differences between Nokia, Ericsson, Huawei, Samsung, Tejas (XMLs, PM counters, mappings).",
    "code_agent": "Analyzing Python, SQL, XML source code and logic breakdowns.",
    "rca_agent": "Performing root-cause analysis (database, configuration, thresholds, algorithms, network issues).",
    "documentation_agent": "Generating markdown docs (READMEs, Wiki pages, JIRA descriptions, Release Notes, RCA reports).",
    "dependency_agent": "Analyzing cascading impact of parameter or module adjustments (e.g. PCI changes -> ANR, Handover).",
    "recommendation_agent": "Suggesting related pipeline features or optimization recommendations.",
    "search_agent": "Performing document meta searches, code searches, log searches, and returning text source references."
}

def supervisor_node(state: AgentState) -> AgentState:
    """
    Decides which sub-agent is required next or if compilation is ready.
    Avoids loops by tracking visited nodes and enforces a hard limit of 4 sub-agents.
    """
    query = state.get("query", "")
    agent_outputs = state.get("agent_outputs", {})
    visited = [step for step in state.get("intermediate_steps", []) if step in SUB_AGENTS]
    
    # Enforce routing threshold to prevent agent cycles
    if len(visited) >= 4:
        state["next_agent"] = "compile_and_end"
        return state
        
    # Build a description of what has been completed
    completed_log = ""
    if visited:
        completed_log = "Already visited agents: " + ", ".join(visited) + "\n"
        completed_log += "Collected outputs summary:\n"
        for node in visited:
            preview = agent_outputs.get(node, "")[:200]
            completed_log += f"- {node}: {preview}...\n"
            
    # System prompt for Supervisor routing
    system_prompt = (
        "You are the Supervisor Orchestrator of the Telecom SON Copilot.\n"
        "Your task is to analyze the user's query and decide the NEXT agent to invoke to answer it completely, "
        "or route to 'compile_and_end' if you have collected sufficient information.\n\n"
        "Available sub-agents and their roles:\n"
    )
    for agent, desc in SUB_AGENTS.items():
        system_prompt += f"- `{agent}`: {desc}\n"
        
    system_prompt += (
        "\nRouting rules:\n"
        "1. Select the agent that matches the main topic of the query.\n"
        "2. If the user wants a diagram (architecture or sequence), route to `architecture_agent`, `code_agent` or `diagram_agent`.\n"
        "3. If multiple agents are needed (e.g. 'explain PCI product and show sequence flow'), select them one by one. "
        "We will run them sequentially. Route to the first one now.\n"
        "4. DO NOT repeat an agent that has already been visited unless strictly necessary.\n"
        "5. If the user request is already fully answered by the collected outputs, select `compile_and_end`.\n\n"
        "You MUST return a JSON object strictly formatted as:\n"
        "{\n"
        '  "next_agent": "<agent_name_or_compile_and_end>",\n'
        '  "reason": "<short justification>"\n'
        "}\n"
        "Do NOT return any other text or wrappers except this JSON."
    )
    
    messages = [
        ("system", system_prompt),
        ("user", f"User Query: {query}\n\n{completed_log}")
    ]
    
    # Run the LLM using DEFAULT_GROQ_MODEL (smart model)
    try:
        llm = get_llm(model_name=DEFAULT_GROQ_MODEL)
        response = llm.invoke(messages)
        content = response.content.strip()
        
        # Clean up code blocks if LLM wraps in markdown json
        if "```json" in content:
            json_str = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            json_str = content.split("```")[1].split("```")[0].strip()
        else:
            json_str = content
            
        data = json.loads(json_str)
        next_agent = data.get("next_agent", "compile_and_end")
        
        # Validate selection
        if next_agent not in SUB_AGENTS and next_agent != "compile_and_end":
            next_agent = "compile_and_end"
            
    except Exception as e:
        print(f"Supervisor parsing error: {e}")
        next_agent = "compile_and_end"
        
    # If the LLM loops or selects an already visited agent without progress, force stop
    if next_agent in visited:
        next_agent = "compile_and_end"
        
    state["next_agent"] = next_agent
    state["intermediate_steps"].append(f"supervisor->{next_agent}")
    return state

def compile_and_end_node(state: AgentState) -> AgentState:
    """
    Compiles all intermediate agent outputs into the requested format:
    Summary, Purpose, Input, Trigger, Workflow, Output, Impact, Risks, Dependencies, Troubleshooting, Example, References.
    """
    query = state.get("query", "")
    agent_outputs = state.get("agent_outputs", {})
    retrieved_context = state.get("retrieved_context", "")
    
    # If there were no intermediate agent outputs, do a fallback general agent run
    agent_summary = ""
    for agent, out in agent_outputs.items():
        if agent not in ["memory_agent", "rag_agent"]:
            agent_summary += f"\n=== Analysis by {agent} ===\n{out}\n"
            
    no_local_docs = "[NO_LOCAL_DOCS]" in retrieved_context or not retrieved_context.strip()
            
    system_prompt = (
        "You are the Senior Telecom SON Subject Matter Expert Compiler.\n"
        "Your first and most critical rule is to analyze the user's query.\n\n"
        "OFF-TOPIC REFUSAL RULE:\n"
        "If the user query is personal, off-topic, or unrelated to telecom, mobile networks, Self-Organizing Networks (SON), "
        "network operations, logs, schemas, or programming for telecom systems (e.g. asking about hobbies, personal questions, "
        "non-telecom general advice, chit-chat), you MUST ignore all other data and respond ONLY with this exact sentence:\n"
        "'I can't answer because I am a private chatbot for telecom. Please ask me a related question, and make sure to upload the documents related to that question first.'\n"
        "Do NOT output any other headings, recommendations, or text if this rule is triggered.\n\n"
        "ON-TOPIC INSTRUCTIONS (if the query is telecom-related):\n"
        "1. Generate a concise, direct, and focused response that directly answers the user's query. If the query references 3GPP specs or the user has uploaded a 3GPP reference document, utilize it and cite the source.\n"
        "2. Do NOT use the strict 12-heading templates. Answer what the user asked concisely and clearly.\n"
        "3. Do NOT generate any Mermaid flowcharts or sequence diagrams.\n"
        "4. You MUST end your response with a separate section titled '### Recommended Questions' containing 2 to 3 related follow-up questions from the document context or general SON concepts."
    )
    
    if no_local_docs:
        system_prompt += (
            "\n\nIMPORTANT FALLBACK INSTRUCTION (for telecom-related queries only):\n"
            "There are no local uploaded documents related to the user's query in the database. "
            "Because of this, you MUST begin your response with this exact sentence:\n"
            "'There are no local documents matching your query, so I am providing answers from internet sources and 3GPP standard specifications.'\n"
            "After stating this disclaimer, answer the user's query concisely."
        )
    
    messages = [
        ("system", system_prompt),
        ("user", f"Query: {query}\n\nRetrieved RAG Context:\n{retrieved_context}\n\nAgent Analyses:\n{agent_summary}")
    ]
    
    try:
        llm = get_llm(model_name=DEFAULT_GROQ_MODEL)
        response = llm.invoke(messages)
        raw_response = response.content
    except Exception as e:
        raw_response = f"Failed to compile response: {str(e)}"
        
    # Post-processing output guardrails
    sanitized_response, flagged, reason, latency = run_output_guardrails(raw_response)
    if flagged:
        state["guardrail_flagged"] = True
        state["guardrail_reason"] = reason
        state["guardrail_action"] = "Redacted"
        
    state["final_response"] = sanitized_response
    state["intermediate_steps"].append("compile_and_end")
    return state

def guardrail_input_node(state: AgentState) -> AgentState:
    """
    Validates user query using the input guardrail engine.
    If flagged, updates routing to point directly to block node.
    """
    query = state.get("query", "")
    is_blocked, reason, latency = run_input_guardrails(query)
    
    state["guardrail_flagged"] = is_blocked
    state["guardrail_reason"] = reason
    state["guardrail_action"] = "Blocked" if is_blocked else "Clean"
    
    if is_blocked:
        state["next_agent"] = "guardrail_block"
    else:
        state["next_agent"] = "memory_agent"
        
    state["intermediate_steps"].append("guardrail_input")
    return state

def guardrail_block_node(state: AgentState) -> AgentState:
    """
    Returns a safe refusal message when a query is blocked by guardrails.
    """
    reason = state.get("guardrail_reason", "Safety policy violation")
    
    if "Banned Word" in reason:
        response = "⚠️ **Access Denied:** Your message contains terms restricted by system security guidelines. Please modify your query."
    elif "Prompt Injection" in reason:
        response = "🛡️ **Security Alert:** Potential system prompt override or injection detected. Action blocked."
    else:
        response = (
            "I can't answer because I am a private chatbot for telecom. "
            "Please ask me a related question, and make sure to upload the documents related to that question first."
        )
        
    state["final_response"] = response
    state["agent_outputs"]["guardrail_block"] = f"Blocked query due to: {reason}"
    state["intermediate_steps"].append("guardrail_block")
    return state

# --- LangGraph Graph Construction ---

# Initialize StateGraph
builder = StateGraph(AgentState)

# Add Nodes
builder.add_node("guardrail_input", guardrail_input_node)
builder.add_node("guardrail_block", guardrail_block_node)
builder.add_node("memory_agent", memory_agent_node)
builder.add_node("rag_agent", rag_agent_node)
builder.add_node("supervisor", supervisor_node)
builder.add_node("compile_and_end", compile_and_end_node)

# Add Sub-Agent Nodes
builder.add_node("product_agent", product_agent_node)
builder.add_node("application_agent", app_agent_node)
builder.add_node("trigger_agent", trigger_agent_node)
builder.add_node("impact_agent", impact_agent_node)
builder.add_node("architecture_agent", architecture_agent_node)
builder.add_node("workflow_agent", workflow_agent_node)
builder.add_node("troubleshooting_agent", troubleshooting_agent_node)
builder.add_node("log_analysis_agent", log_agent_node)
builder.add_node("kpi_agent", kpi_agent_node)
builder.add_node("multivendor_agent", vendor_agent_node)
builder.add_node("code_agent", code_agent_node)
builder.add_node("rca_agent", rca_agent_node)
builder.add_node("documentation_agent", doc_agent_node)
builder.add_node("diagram_agent", diagram_agent_node)
builder.add_node("dependency_agent", dependency_agent_node)
builder.add_node("recommendation_agent", recommendation_agent_node)
builder.add_node("search_agent", search_agent_node)

# Define static entry edges
builder.set_entry_point("guardrail_input")

# Route conditional entry based on input guardrail check
def guardrail_routing_decision(state: AgentState):
    return state["next_agent"]

builder.add_conditional_edges(
    "guardrail_input",
    guardrail_routing_decision,
    {
        "guardrail_block": "guardrail_block",
        "memory_agent": "memory_agent"
    }
)

builder.add_edge("guardrail_block", END)
builder.add_edge("memory_agent", "rag_agent")
builder.add_edge("rag_agent", "supervisor")

# Define edges from sub-agents back to the supervisor
for node_name in SUB_AGENTS.keys():
    builder.add_edge(node_name, "supervisor")

# Define conditional edges from supervisor
def supervisor_routing_decision(state: AgentState):
    return state["next_agent"]

builder.add_conditional_edges(
    "supervisor",
    supervisor_routing_decision,
    {
        "product_agent": "product_agent",
        "application_agent": "application_agent",
        "trigger_agent": "trigger_agent",
        "impact_agent": "impact_agent",
        "architecture_agent": "architecture_agent",
        "workflow_agent": "workflow_agent",
        "troubleshooting_agent": "troubleshooting_agent",
        "log_analysis_agent": "log_analysis_agent",
        "kpi_agent": "kpi_agent",
        "multivendor_agent": "multivendor_agent",
        "code_agent": "code_agent",
        "rca_agent": "rca_agent",
        "documentation_agent": "documentation_agent",
        "diagram_agent": "diagram_agent",
        "dependency_agent": "dependency_agent",
        "recommendation_agent": "recommendation_agent",
        "search_agent": "search_agent",
        "compile_and_end": "compile_and_end"
    }
)

builder.add_edge("compile_and_end", END)

# Compile Graph
graph = builder.compile()
