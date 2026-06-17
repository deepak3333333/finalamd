import os
import json
from datetime import datetime
from langchain_groq import ChatGroq
from agents.state import AgentState
from config import DEFAULT_GROQ_MODEL, FAST_GROQ_MODEL, get_groq_api_key
from database import (
    get_memory_context, 
    add_discovered_feature, 
    get_discovered_features,
    get_db_connection
)
from vector_db import query_vector_db

def get_llm(model_name=DEFAULT_GROQ_MODEL, custom_key=None):
    """Instantiates a ChatGroq LLM wrapper with safety fallbacks."""
    api_key = custom_key or get_groq_api_key()
    if not api_key:
        # Return a dummy model mock for validation or missing-key safety
        class MockLLM:
            def invoke(self, messages, *args, **kwargs):
                class MockResponse:
                    content = (
                        "**[API KEY REQUIRED]** Groq API Key was not found. "
                        "Please configure a valid `GROQ_API_KEY` in the application sidebar or your environment variables."
                    )
                return MockResponse()
        return MockLLM()
    
    return ChatGroq(
        groq_api_key=api_key,
        model_name=model_name,
        temperature=0.1,
        max_tokens=4096
    )

def run_agent_llm(agent_name, system_prompt, state, model_name=FAST_GROQ_MODEL):
    """Generic helper to execute a sub-agent node via the Groq LLM."""
    query = state.get("query", "")
    history = state.get("history", [])
    retrieved_context = state.get("retrieved_context", "")
    agent_outputs = state.get("agent_outputs", {})
    
    # Compile messages
    messages = [
        {"role": "system", "content": system_prompt}
    ]
    
    # Add history summaries if present
    if history:
        history_summary = "Conversational memory profile:\n"
        for h in history:
            history_summary += f"- Project: {h.get('current_project', '')}\n"
            history_summary += f"- Customer Settings: {json.dumps(h.get('customer_settings', {}))}\n"
            history_summary += f"- Common FAQs: {json.dumps(h.get('faqs', []))}\n"
            history_summary += f"- Common Issues: {json.dumps(h.get('common_issues', []))}\n"
        messages.append({"role": "system", "content": history_summary})
        
    # Add RAG context if present
    if retrieved_context:
        messages.append({
            "role": "system",
            "content": f"The following relevant knowledge base content has been retrieved:\n---\n{retrieved_context}\n---"
        })
        
    # Add previous agents' outputs to context if any exist
    if agent_outputs:
        past_work = "Here is what other specialized agents have analyzed so far for this query:\n"
        for node, output in agent_outputs.items():
            if node != agent_name:
                past_work += f"\n--- Output of {node} ---\n{output}\n"
        messages.append({"role": "system", "content": past_work})
        
    # Append the main user query
    messages.append({"role": "user", "content": query})
    
    # Call the LLM
    try:
        llm = get_llm(model_name)
        # Langchain ChatGroq expects Langchain schemas or lists of tuples, but raw dicts work with standard Langchain runnables. 
        # Convert to tuple lists (role, content) for compatibility.
        formatted_messages = [(m["role"], m["content"]) for m in messages]
        response = llm.invoke(formatted_messages)
        res_content = response.content
    except Exception as e:
        res_content = f"Error executing agent {agent_name}: {str(e)}"
        
    # Update state
    state["agent_outputs"][agent_name] = res_content
    state["intermediate_steps"].append(agent_name)
    return state

# --- Individual Agents implementation ---

def memory_agent_node(state: AgentState) -> AgentState:
    """Loads the conversational profile from the database and updates state."""
    session_id = state.get("session_id", "default")
    profile = get_memory_context(session_id)
    state["history"] = [profile]
    
    log_text = f"Loaded memory profile for session '{session_id}'. Current project: '{profile.get('current_project', 'N/A')}'."
    state["agent_outputs"]["memory_agent"] = log_text
    state["intermediate_steps"].append("memory_agent")
    return state

def rag_agent_node(state: AgentState) -> AgentState:
    """Queries ChromaDB to retrieve domain context for the query."""
    query = state.get("query", "")
    # Retrieve top 6 matches
    matches = query_vector_db(query, top_k=6)
    
    # Filter by similarity threshold
    threshold = 0.25
    valid_matches = [m for m in matches if m["score"] >= threshold]
    
    context_blocks = []
    for match in valid_matches:
        meta = match["metadata"]
        context_blocks.append(
            f"Source: {meta.get('filename')} (v{meta.get('version')}, chunk {meta.get('chunk_index')})\n"
            f"Similarity Score: {match['score']:.4f}\n"
            f"Content:\n{match['text']}\n"
        )
        
    if valid_matches:
        merged_context = "\n=========================================\n".join(context_blocks)
        log_text = f"Retrieved {len(valid_matches)} relevant local document snippets (score >= {threshold})."
    else:
        merged_context = "[NO_LOCAL_DOCS]"
        log_text = f"No relevant local documents found (similarity score below threshold {threshold})."
        
    state["retrieved_context"] = merged_context
    state["agent_outputs"]["rag_agent"] = log_text
    state["intermediate_steps"].append("rag_agent")
    return state

def search_agent_node(state: AgentState) -> AgentState:
    """Keyword search on metadata/files and returns list of source files."""
    query = state.get("query", "")
    # Query matching documents directly in SQLite
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, filename, version, uploaded_at FROM documents")
    docs = [dict(r) for r in cursor.fetchall()]
    conn.close()
    
    # Filter docs by keyword matching filename
    matching_docs = []
    keywords = [k.lower() for k in query.split() if len(k) > 3]
    for d in docs:
        for k in keywords:
            if k in d["filename"].lower():
                matching_docs.append(d)
                break
                
    # Also fetch vector matches
    matches = query_vector_db(query, top_k=3)
    
    # Build search report
    report = "### Search Agent References Report\n\n"
    if matching_docs:
        report += "**Matching Filenames in DB:**\n"
        for md in matching_docs:
            report += f"- `{md['filename']}` (Version {md['version']}, Uploaded {md['uploaded_at']})\n"
    else:
        report += "No files directly matched query keywords in filenames.\n"
        
    if matches:
        report += "\n**Top Semantic Matching Snippets:**\n"
        for m in matches:
            meta = m["metadata"]
            report += f"- **{meta.get('filename')}** (v{meta.get('version')}, chunk {meta.get('chunk_index')}) - Score: {m['score']:.2f}\n"
            report += f"  > *Snippet preview:* {m['text'][:150]}...\n"
            
    state["agent_outputs"]["search_agent"] = report
    state["intermediate_steps"].append("search_agent")
    return state

def product_agent_node(state: AgentState) -> AgentState:
    prompt = (
        "You are a Telecom SON Product Expert. Explain the features, purpose, technologies, and "
        "benefits of SON products (such as PCI Optimization, RSI Optimization, ANR, and Coverage Optimization). "
        "You MUST structure your response strictly using the following headings:\n"
        "- Summary\n"
        "- Purpose\n"
        "- Supported Technology\n"
        "- Benefits\n"
        "- Dependencies"
    )
    return run_agent_llm("product_agent", prompt, state)

def app_agent_node(state: AgentState) -> AgentState:
    prompt = (
        "You are a Telecom SON Application Expert. Explain the details of SON application algorithms, "
        "inputs, processing flows, outputs, and risks. "
        "You MUST structure your response strictly using the following headings:\n"
        "- Application Name\n"
        "- Purpose\n"
        "- Input Data\n"
        "- Processing Steps\n"
        "- Output\n"
        "- Impact\n"
        "- Risks"
    )
    return run_agent_llm("application_agent", prompt, state)

def trigger_agent_node(state: AgentState) -> AgentState:
    prompt = (
        "You are a Telecom SON Triggering Agent. Explain how the application is triggered: "
        "Manual trigger, REST API, Scheduler, Kafka event, or Threshold event. "
        "Detail the triggering parameters, flow, and dependencies."
    )
    return run_agent_llm("trigger_agent", prompt, state)

def impact_agent_node(state: AgentState) -> AgentState:
    prompt = (
        "You are a Telecom SON Impact Analysis Agent. Explain what happens if this application is triggered. "
        "Detail cell effects, neighbor cell conflicts, parameters changed, positive KPI impacts, and negative risks."
    )
    return run_agent_llm("impact_agent", prompt, state)

def architecture_agent_node(state: AgentState) -> AgentState:
    prompt = (
        "You are a Telecom SON Systems Architect. Explain the system architecture layers: "
        "UI, API, Scheduler, Database, Kafka, Redis, and SON Engine.\n"
        "You MUST generate a Mermaid flowchart representing this architecture inside a standard "
        "```mermaid code block. Describe the components after the diagram.\n"
        "CRITICAL MERMAID FLOWCHART RULES:\n"
        "1. Do NOT use '->' for arrows in flowcharts. Always use '-->' instead.\n"
        "2. Quote node labels containing parentheses or spaces, e.g. Node1[\"Database (SQLite)\"] instead of Node1[Database (SQLite)]."
    )
    return run_agent_llm("architecture_agent", prompt, state)

def workflow_agent_node(state: AgentState) -> AgentState:
    prompt = (
        "You are a Telecom SON Workflow Agent. Detail the step-by-step pipeline execution workflows "
        "(e.g., Scheduler -> Data Collection -> Candidate Generation -> Validation -> Parameter Assignment -> Report Generation). "
        "Detail what happens in each phase."
    )
    return run_agent_llm("workflow_agent", prompt, state)

def troubleshooting_agent_node(state: AgentState) -> AgentState:
    prompt = (
        "You are a Telecom SON Troubleshooting Agent. Diagnose failure reasons, root causes, and "
        "recovery actions. Address issues like database locks, missing PM file parse errors, neighbor inconsistencies, "
        "and threshold mismatches."
    )
    return run_agent_llm("troubleshooting_agent", prompt, state)

def log_agent_node(state: AgentState) -> AgentState:
    prompt = (
        "You are a Telecom SON Log Analysis Agent. Review and interpret python exception logs, stack traces, "
        "Kafka queue logs, REST status codes, and scheduler runs. You MUST format your response as:\n"
        "- Root Cause\n"
        "- Severity\n"
        "- Resolution"
    )
    return run_agent_llm("log_analysis_agent", prompt, state)

def kpi_agent_node(state: AgentState) -> AgentState:
    prompt = (
        "You are a Telecom SON KPI Expert. Define and explain parameters like RSRP, RSRQ, SINR, CSSR, Drop Rate, "
        "Accessibility, and Retainability. Explain how optimization applications impact these metrics."
    )
    return run_agent_llm("kpi_agent", prompt, state)

def vendor_agent_node(state: AgentState) -> AgentState:
    prompt = (
        "You are a Telecom SON Multi-Vendor Integration Specialist. Compare implementation differences "
        "between vendor systems (Nokia, Ericsson, Huawei, Samsung, Tejas). "
        "Detail differences in PM parser files, XML schema structures, counters, and column mappings."
    )
    return run_agent_llm("multivendor_agent", prompt, state)

def code_agent_node(state: AgentState) -> AgentState:
    prompt = (
        "You are a Telecom SON Code Analyst. Read and explain the uploaded Python scripts, SQL files, or "
        "XML schemas. Detail the Purpose, Classes, Functions, Inputs, Outputs, and execution flow.\n"
        "Generate a Mermaid sequence diagram representing the code flow inside a ```mermaid code block.\n"
        "CRITICAL MERMAID SEQUENCE RULES:\n"
        "1. For sequence diagrams, use valid sequence arrows like '->' or '-->'.\n"
        "2. Quote participant names containing special characters, parentheses, or spaces."
    )
    return run_agent_llm("code_agent", prompt, state)

def rca_agent_node(state: AgentState) -> AgentState:
    prompt = (
        "You are a Telecom SON RCA (Root-Cause Analysis) Agent. Identify and diagnose issues "
        "classifying them into: Configuration issue, Database issue, Threshold issue, Algorithm issue, or Network issue. "
        "Explain step-by-step diagnostic findings."
    )
    return run_agent_llm("rca_agent", prompt, state)

def doc_agent_node(state: AgentState) -> AgentState:
    prompt = (
        "You are a Telecom SON Technical Documentation Writer. Generate professional outputs based on user demand: "
        "README text, Wiki articles, JIRA ticket briefs, Release Notes, or detailed Root Cause Analysis (RCA) reports."
    )
    return run_agent_llm("documentation_agent", prompt, state)

def diagram_agent_node(state: AgentState) -> AgentState:
    prompt = (
        "You are a Telecom SON Mermaid Diagram Agent. Generate clear, structured sequence diagrams in Mermaid format "
        "depicting communications (e.g. User -> API -> Scheduler -> SON Engine -> DB -> Cells).\n"
        "You MUST output the code strictly within a ```mermaid code block.\n"
        "CRITICAL MERMAID SEQUENCE RULES:\n"
        "1. For sequence diagrams, use valid sequence arrows like '->' or '-->'.\n"
        "2. Quote participant names containing special characters, parentheses, or spaces."
    )
    return run_agent_llm("diagram_agent", prompt, state)

def dependency_agent_node(state: AgentState) -> AgentState:
    prompt = (
        "You are a Telecom SON Dependency Agent. Analyze how tweaking one element (e.g., PCI) triggers ripples "
        "in other modules (such as ANR, Handover, KPIs, Neighbor Database, Scheduler). Detail impact directions."
    )
    return run_agent_llm("dependency_agent", prompt, state)

def recommendation_agent_node(state: AgentState) -> AgentState:
    prompt = (
        "You are a Telecom SON Recommendation Agent. Recommend related optimization features or pipeline runs "
        "(e.g., PCI Optimization -> ANR -> MRO -> MLB) based on the user's issue, outlining rationales and flow paths."
    )
    return run_agent_llm("recommendation_agent", prompt, state)

# --- Feature Discovery Ingestion Engine ---

def run_feature_discovery(doc_id, text_content, custom_key=None):
    """
    Parses document text using a specialized prompt to extract new products,
    APIs, workflows, parameter types, alarms, and register them to SQLite.
    Runs synchronously during file upload.
    """
    prompt = (
        "You are a Telecom SON Feature Discovery Agent. Read the document text and extract any newly defined "
        "telecom products, APIs, workflows, parameters, alarms, KPIs, and dependencies.\n\n"
        "You MUST return a JSON list of objects. Each object must contain:\n"
        '- "type": one of ["product", "api", "workflow", "parameter", "alarm", "kpi", "dependency"]\n'
        '- "name": name of the element (e.g. "Coverage Optimization" or "RSRP Threshold")\n'
        '- "description": clear summary of what it is\n'
        '- "details": JSON object containing custom attributes (e.g. parameters affected, api route, trigger logic)\n\n'
        "Respond ONLY with the JSON code block wrapped in ```json ... ```. If nothing is found, return `[]`."
    )
    
    llm = get_llm(model_name=DEFAULT_GROQ_MODEL, custom_key=custom_key)
    
    # Truncate text content if extremely long to avoid context blowouts
    trimmed_text = text_content[:15000]
    
    messages = [
        ("system", prompt),
        ("user", f"Document text:\n\n{trimmed_text}")
    ]
    
    discovered_items = []
    try:
        response = llm.invoke(messages)
        content = response.content.strip()
        
        # Extract json block
        if "```json" in content:
            json_str = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            json_str = content.split("```")[1].split("```")[0].strip()
        else:
            json_str = content
            
        discovered_items = json.loads(json_str)
        
        # Save each to SQLite
        for item in discovered_items:
            add_discovered_feature(
                doc_id=doc_id,
                feature_type=item.get("type", "unknown"),
                name=item.get("name", "N/A"),
                description=item.get("description", ""),
                details_json=item.get("details", {})
            )
    except Exception as e:
        print(f"Error in Feature Discovery: {e}")
        
    return discovered_items
