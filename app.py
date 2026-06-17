import os
import hashlib
import json
import streamlit as st
import pandas as pd
from datetime import datetime
from pathlib import Path

# Set up page configurations
st.set_page_config(
    page_title="Telecom SON Copilot",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom css for a premium modern dark theme
st.markdown("""
<style>
    /* Global Styles */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f1f5f9;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.95);
        border-right: 1px solid rgba(99, 102, 241, 0.2);
    }
    
    /* Custom Card */
    .son-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        backdrop-filter: blur(10px);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .son-card:hover {
        transform: translateY(-2px);
        border-color: rgba(6, 182, 212, 0.4);
    }
    
    /* Titles and Headers */
    .main-title {
        background: linear-gradient(to right, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.8rem;
        margin-bottom: 0.5rem;
        letter-spacing: -0.025em;
    }
    .subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Expander styling */
    .stHeader {
        background-color: transparent !important;
    }
    .streamlit-expanderHeader {
        background-color: rgba(30, 41, 59, 0.5) !important;
        border: 1px solid rgba(99, 102, 241, 0.15) !important;
        border-radius: 8px !important;
    }
    
    /* Metrics */
    div[data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
        color: #38bdf8;
    }
</style>
""", unsafe_allow_html=True)

# Imports from project modules
from config import UPLOADS_DIR, DEFAULT_GROQ_MODEL, FAST_GROQ_MODEL, get_groq_api_key
from database import (
    add_document,
    get_all_documents,
    get_discovered_features,
    get_memory_context,
    save_memory_context,
    add_chat_message,
    get_chat_history,
    get_guardrail_settings,
    save_guardrail_settings,
    get_guardrail_violations,
    get_guardrail_metrics
)
from vector_db import add_document_to_vector_db
from agents.nodes import run_feature_discovery
from agents.supervisor import graph

# Ensure Groq API Key is configured from config defaults
st.session_state["groq_api_key"] = get_groq_api_key()

# Sidebar Settings
with st.sidebar:
    # Session Details
    st.markdown("### 👤 User Session Info")
    session_id = st.text_input("Session ID", value="bsnl_operations_01")
    
    st.markdown("---")
    # System Status Indicators
    st.markdown("### 🌐 System Connection Status")
    if st.session_state["groq_api_key"]:
        st.markdown("🟢 **Groq API Connected**")
    else:
        st.markdown("🔴 **Groq API Disconnected** (Configure GROQ_API_KEY in environment)")
        
    st.markdown("🟢 **SQLite Database Online**")
    st.markdown("🟢 **ChromaDB Vector Store Connected**")

# Seeding Logic
def seed_database_if_empty():
    """Seed the database with default SON configurations (PCI, RSI, ANR) on first launch."""
    docs = get_all_documents()
    if len(docs) > 0:
        return
        
    # Define default seed texts
    seeds = [
        {
            "filename": "PCI_Optimization_Specification.txt",
            "content": (
                "SON Product: PCI Optimization (Physical Cell Identifier Optimization)\n"
                "Purpose: Physical Cell Identifier (PCI) conflicts, such as collision and confusion, "
                "lead to increased handover failures and high drop rates in LTE and 5G networks. "
                "The PCI Optimization application automatically plans and reassigns PCIs to cells to "
                "ensure zero collisions and confusion.\n"
                "Supported Technology: 4G LTE, 5G NR (New Radio).\n"
                "Benefits: Decreased connection drop rates, higher data throughput, reduced handover latency, "
                "and optimized physical layer synchronization.\n"
                "Dependencies: Neighbor Relation Database (NRD), Handover Statistics, and cell configuration tables.\n"
                "Trigger Workflow: Triggered via REST API or Scheduler. The pipeline executes: "
                "Data Collection -> Candidate Generation -> Conflict Validation -> Parameter Assignment -> Report Generation.\n"
                "Troubleshooting: If PCI reassignment fails, verify database locks or neighbor table inconsistencies. "
                "A common alarm is 'PCI Conflict Detected' severity Major."
            )
        },
        {
            "filename": "RSI_Optimization_Specification.txt",
            "content": (
                "SON Product: RSI Optimization (Root Sequence Index Optimization)\n"
                "Purpose: Root Sequence Index (RSI) is used for allocating preamble sequences "
                "in random access channels (RACH). Preamble collisions cause call setup failures and high RACH congestion. "
                "RSI Optimization computes optimal sequence ranges based on cell locations and distance matrices.\n"
                "Supported Technology: 4G LTE, 5G NR.\n"
                "Benefits: Decreased RACH congestion, high call setup success rate (CSSR), reduced latency during attach.\n"
                "Dependencies: Physical Cell Identifier (PCI) mapping, distance logs, and cell coordinates database.\n"
                "Workflow: Daily Scheduler runs calculation -> Candidate RSI generation -> Distance-bound validation -> "
                "XML configuration export -> Core Engine Commit.\n"
                "Troubleshooting: Ensure PM files contain complete RACH attempt counts. Verify cell latitudes and longitudes."
            )
        },
        {
            "filename": "ANR_Optimization_Specification.txt",
            "content": (
                "SON Product: ANR (Automatic Neighbor Relation)\n"
                "Purpose: ANR automatically manages neighbor cell relations. It detects missing neighbor cells "
                "by analyzing User Equipment (UE) measurement reports and automatically inserts them, "
                "while pruning redundant or stale neighbors. This eliminates manual configuration errors.\n"
                "Supported Technology: 3G, 4G LTE, 5G NR.\n"
                "Benefits: Zero manual neighbor database maintenance, reduced handover drops, improved Accessibility and Retainability KPIs.\n"
                "Dependencies: UE Measurement Reports (MR), RSRP/RSRQ parameters, and Handover logs.\n"
                "Trigger Method: Threshold event (when handover drops cross 2% threshold) or Kafka stream event."
            )
        }
    ]
    
    with st.spinner("Seeding default Telecom SON specifications (PCI, RSI, ANR)..."):
        for seed in seeds:
            file_path = UPLOADS_DIR / seed["filename"]
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(seed["content"])
                
            file_hash = hashlib.sha256(seed["content"].encode("utf-8")).hexdigest()
            doc_id, version, exists = add_document(seed["filename"], "TXT", str(file_path), file_hash)
            
            if not exists:
                add_document_to_vector_db(doc_id, seed["filename"], str(file_path), version)
                # Run feature discovery
                run_feature_discovery(doc_id, seed["content"], custom_key=st.session_state["groq_api_key"])

# Seed database
seed_database_if_empty()

def sanitize_mermaid(code: str) -> str:
    """Sanitizes LLM-generated Mermaid code to prevent parsing/syntax errors."""
    lines = code.strip().split("\n")
    if not lines:
        return ""
        
    is_flowchart = any(line.strip().startswith(("graph", "flowchart")) for line in lines[:2])
    
    sanitized_lines = []
    import re
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
            
        if is_flowchart:
            # Convert single arrow '->' to '-->' in flowcharts to satisfy grammar rules
            line = re.sub(r'(?<!-)->(?!-)', '-->', line)
            
            # Auto-quote labels containing parentheses to prevent parsing issues
            line = re.sub(r'(\w+)\s*\[([^"\'].*?[\(\)].*?)\]', r'\1["\2"]', line)
            line = re.sub(r'(\w+)\s*\(([^"\'].*?[\(\)].*?)\)', r'\1("\2")', line)
            
        sanitized_lines.append(line)
        
    return "\n".join(sanitized_lines)

# Custom Mermaid Diagram Renderer Component
def render_mermaid_diagram(code: str):
    """Embeds Mermaid JS diagram natively inside Streamlit with nice scrollbars."""
    sanitized = sanitize_mermaid(code)
    escaped_code = sanitized.replace("`", "\\`").replace("${", "\\${")
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
        <script>
            mermaid.initialize({{
                startOnLoad: true,
                theme: 'dark',
                themeVariables: {{
                    background: '#1e293b',
                    primaryColor: '#6366f1',
                    primaryTextColor: '#f1f5f9',
                    lineColor: '#38bdf8'
                }}
            }});
        </script>
        <style>
            body {{
                background-color: transparent;
                margin: 0;
                padding: 0;
                display: flex;
                justify-content: center;
                align-items: center;
                overflow: auto;
            }}
            .mermaid-container {{
                background: #1e293b;
                border: 1px solid rgba(99, 102, 241, 0.3);
                border-radius: 12px;
                padding: 20px;
                width: 95%;
                min-width: 300px;
                box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);
            }}
        </style>
    </head>
    <body>
        <div class="mermaid-container">
            <div class="mermaid">
                {sanitized}
            </div>
        </div>
    </body>
    </html>
    """
    import streamlit.components.v1 as components
    components.html(html_content, height=450, scrolling=True)

# Main Title Area
st.markdown('<div class="main-title">📡 Telecom SON Copilot</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Multi-Agent Self-Organizing Networks Assistant powered by LangGraph, SQLite, and ChromaDB</div>', unsafe_allow_html=True)

# Main tabs
tab_chat, tab_upload, tab_features, tab_sandbox, tab_guardrails = st.tabs([
    "💬 Copilot Chat", 
    "📂 Ingestion Hub", 
    "💡 Discovered Features", 
    "📋 Diagnostics Sandbox",
    "🛡️ Guardrails Manager"
])

# --- TAB 1: COPILOT CHAT ---
with tab_chat:
    st.markdown("### Chat with Telecom SON Subject Matter Expert")
    
    # Initialize chat memory in session state
    if "messages" not in st.session_state:
        st.session_state["messages"] = get_chat_history(session_id)
        
    # If session history is empty, insert a welcome message
    if not st.session_state["messages"]:
        welcome_txt = "Hello! I am your Telecom SON Copilot. Ask me anything about SON products (PCI, RSI, ANR), applications, workflows, logs, vendor differences, architecture, or dependencies."
        st.session_state["messages"] = [{"role": "assistant", "content": welcome_txt, "agent_trail": []}]
        add_chat_message(session_id, "assistant", welcome_txt)
        
    # Global controls at the top of the chat
    col_clear, _ = st.columns([2.5, 7.5])
    with col_clear:
        if st.button("🗑️ Clear Chat History", type="secondary", use_container_width=True, help="Clear this conversation from memory and database"):
            st.session_state["messages"] = []
            from database import rewrite_chat_history
            rewrite_chat_history(session_id, [])
            st.rerun()
            
    st.markdown("---")
    
    # Track edit index and resolve active query
    edited_index = st.session_state.get("editing_index", -1)
    
    # Render messages with interactive Edit & Delete buttons
    for idx, msg in enumerate(st.session_state["messages"]):
        role = msg["role"]
        content = msg["content"]
        trail = msg.get("agent_trail", [])
        
        if role == "user":
            with st.chat_message("user"):
                if edited_index == idx:
                    # Edit mode
                    new_val = st.text_area("Edit your query:", value=content, key=f"edit_val_{idx}", height=80)
                    col_save, col_cancel = st.columns([1.5, 1.5])
                    with col_save:
                        if st.button("⚡ Resubmit", key=f"save_edit_{idx}", type="primary"):
                            truncated_msgs = st.session_state["messages"][:idx]
                            st.session_state["messages"] = truncated_msgs
                            st.session_state["editing_index"] = -1
                            st.session_state["pending_query"] = new_val
                            from database import rewrite_chat_history
                            rewrite_chat_history(session_id, truncated_msgs)
                            st.rerun()
                    with col_cancel:
                        if st.button("Cancel", key=f"cancel_edit_{idx}"):
                            st.session_state["editing_index"] = -1
                            st.rerun()
                else:
                    # Normal display mode
                    st.markdown(content)
                    
                    # Small controls row
                    col_spacer, col_edit, col_del = st.columns([8, 1, 1])
                    with col_edit:
                        if st.button("✏️", key=f"btn_edit_{idx}", help="Edit and resubmit from here"):
                            st.session_state["editing_index"] = idx
                            st.rerun()
                    with col_del:
                        if st.button("🗑️", key=f"btn_del_{idx}", help="Delete this message and response"):
                            updated_msgs = list(st.session_state["messages"])
                            if idx + 1 < len(updated_msgs) and updated_msgs[idx+1]["role"] == "assistant":
                                updated_msgs.pop(idx+1)
                            updated_msgs.pop(idx)
                            st.session_state["messages"] = updated_msgs
                            from database import rewrite_chat_history
                            rewrite_chat_history(session_id, updated_msgs)
                            st.rerun()
                            
        elif role == "assistant":
            with st.chat_message("assistant"):
                st.markdown(content)
                        
                # Small delete control for assistant
                col_spacer, col_del = st.columns([9, 1])
                with col_del:
                    if st.button("🗑️", key=f"btn_del_ast_{idx}", help="Delete this response"):
                        updated_msgs = list(st.session_state["messages"])
                        updated_msgs.pop(idx)
                        st.session_state["messages"] = updated_msgs
                        from database import rewrite_chat_history
                        rewrite_chat_history(session_id, updated_msgs)
                        st.rerun()

    # User chat input
    user_query = st.chat_input("Ask about PCI parameters, multi-vendor counters, troubleshooting, or code...")
    
    # Resolve pending query (from edited resubmit) or new query
    active_query = st.session_state.get("pending_query", None)
    if user_query:
        active_query = user_query
        
    if active_query:
        # Consume pending query from state
        if "pending_query" in st.session_state:
            del st.session_state["pending_query"]
            
        # Display user message
        st.session_state["messages"].append({"role": "user", "content": active_query})
        add_chat_message(session_id, "user", active_query)
        
        # Call LangGraph Multi-Agent system
        with st.spinner("Supervisor Routing & Merging Agent Answers..."):
            try:
                inputs = {
                    "query": active_query,
                    "session_id": session_id,
                    "messages": [],
                    "history": [],
                    "next_agent": "",
                    "agent_outputs": {},
                    "retrieved_context": "",
                    "discovered_features": [],
                    "intermediate_steps": [],
                    "final_response": "",
                    "guardrail_flagged": False,
                    "guardrail_reason": "",
                    "guardrail_action": ""
                }
                
                # Run the compiled LangGraph pipeline
                res = graph.invoke(inputs)
                
                final_response = res.get("final_response", "Failed to compile response.")
                steps = res.get("intermediate_steps", [])
                agent_outputs = res.get("agent_outputs", {})
                
                # Display agent outputs in expanders for debugging/transparency
                with st.expander("🛠️ Intermediate Agent Computations Log", expanded=False):
                    for agent_name, out in agent_outputs.items():
                        if agent_name not in ["memory_agent", "rag_agent"]:
                            st.markdown(f"**Agent: `{agent_name}`**")
                            st.markdown(out)
                            st.markdown("---")
                            
                # Save response to state and db
                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": final_response,
                    "agent_trail": steps
                })
                add_chat_message(session_id, "assistant", final_response, agent_trail=steps)
                st.rerun()
                
            except Exception as e:
                st.error(f"Error executing agent pipeline: {str(e)}")

# --- TAB 2: INGESTION HUB ---
with tab_upload:
    st.markdown("### 📂 Incremental Knowledge Base Ingestion")
    st.markdown(
        "Upload files to ingest them into the ChromaDB vector database and relational catalog. "
        "The system **automatically versions duplicate filenames**, embeds new chunks, preserves historic vectors, "
        "and runs feature discovery to extract new definitions in real-time."
    )
    
    col_upload, col_status = st.columns([1, 1])
    
    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload Telecom SON documents, logs, XMLs, code scripts, or Confluence exports",
            type=["pdf", "docx", "txt", "md", "xml", "py", "sql", "log", "html"]
        )
        
        if uploaded_file is not None:
            # Check for Groq API key (warn if not set, since Feature Discovery runs via LLM)
            if not st.session_state["groq_api_key"]:
                st.warning("⚠️ No Groq API Key set. Upload will embed document chunks into RAG, but Feature Discovery cannot run.")
                
            file_bytes = uploaded_file.read()
            filename = uploaded_file.name
            file_type = filename.split(".")[-1].upper()
            
            # Save file locally
            file_path = UPLOADS_DIR / filename
            with open(file_path, "wb") as f:
                f.write(file_bytes)
                
            # Compute hash
            file_hash = hashlib.sha256(file_bytes).hexdigest()
            
            # Button to trigger index
            if st.button(f"⚡ Ingest {filename}", type="primary"):
                with st.spinner(f"Reading and vectorizing {filename}..."):
                    doc_id, version, exists = add_document(filename, file_type, str(file_path), file_hash)
                    
                    if exists:
                        st.info(f"ℹ️ Content matching this file hash has already been ingested as Version {version}. Ingestion skipped.")
                    else:
                        # Add to vector DB
                        num_chunks = add_document_to_vector_db(doc_id, filename, str(file_path), version)
                        st.success(f"✅ Embedded {num_chunks} chunks into persistent vector DB as Version {version}!")
                        
                        # Read text for Feature Discovery
                        from utils.document_loaders import extract_text_from_file
                        text_content = extract_text_from_file(str(file_path))
                        
                        # Run Feature Discovery
                        if st.session_state["groq_api_key"]:
                            with st.spinner("Extracting products, parameters, dependencies and alarms..."):
                                disc_items = run_feature_discovery(
                                    doc_id, text_content, 
                                    custom_key=st.session_state["groq_api_key"]
                                )
                                if disc_items:
                                    st.toast(f"🎉 Discovered {len(disc_items)} new SON parameters/products!")
                                    st.write(f"**Newly Discovered Features ({len(disc_items)}):**")
                                    st.dataframe(pd.DataFrame([{
                                        "Type": i.get("type"),
                                        "Name": i.get("name"),
                                        "Description": i.get("description")
                                    } for i in disc_items]))
                                else:
                                    st.info("Feature discovery ran but found no new SON declarations.")
                        st.rerun()
                        
    with col_status:
        st.markdown("#### 📂 Current Ingestion Status")
        docs = get_all_documents()
        if docs:
            df_docs = pd.DataFrame(docs)
            df_docs["uploaded_at"] = pd.to_datetime(df_docs["uploaded_at"]).dt.strftime('%Y-%m-%d %H:%M:%S')
            st.dataframe(
                df_docs[["id", "filename", "file_type", "version", "uploaded_at"]],
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No documents uploaded yet.")

# --- TAB 3: DISCOVERED FEATURES ---
with tab_features:
    st.markdown("### 💡 Discovered Features Catalog")
    st.markdown("Below is the real-time searchable index of all SON products, parameters, APIs, workflows, alarms, KPIs, and dependencies extracted from ingested documentation.")
    
    col_filters, col_search = st.columns([1, 2])
    with col_filters:
        feat_filter = st.selectbox(
            "Filter by Type",
            options=["All", "product", "api", "workflow", "parameter", "alarm", "kpi", "dependency"]
        )
    with col_search:
        search_query = st.text_input("Search catalog by keyword", placeholder="e.g. Coverage, PCI...")
        
    # Fetch features
    filter_val = None if feat_filter == "All" else feat_filter
    search_val = None if search_query.strip() == "" else search_query.strip()
    
    features = get_discovered_features(feature_type=filter_val, search_query=search_val)
    
    if features:
        # Display as cards
        for f in features:
            with st.container():
                st.markdown(f"""
                <div class="son-card">
                    <span style="background-color: #6366f1; color: white; padding: 2px 8px; border-radius: 4px; font-size: 0.8rem; font-weight: 500; text-transform: uppercase;">
                        {f['feature_type']}
                    </span>
                    <h4 style="margin-top: 8px; margin-bottom: 4px; color: #38bdf8;">{f['name']}</h4>
                    <p style="color: #cbd5e1; font-size: 0.95rem;">{f['description']}</p>
                    <div style="font-size: 0.8rem; color: #94a3b8; margin-top: 10px;">
                        <span>📄 Source: <b>{f['filename']}</b></span>
                        <span style="margin-left: 15px;">📅 Detected at: {pd.to_datetime(f['discovered_at']).strftime('%Y-%m-%d')}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Show custom attributes if they exist
                if f.get('details'):
                    with st.expander("Show Details Metadata"):
                        st.json(f['details'])
    else:
        st.info("No discovered features match the selected filters.")

# --- TAB 4: DIAGNOSTICS SANDBOX ---
with tab_sandbox:
    st.markdown("### 📋 Log-to-Code Diagnostics Sandbox")
    st.markdown(
        "Upload a network log file/paste trace and upload the related Python code. "
        "The system will diagnose the exact exception, explain the root cause, and write the corrected code."
    )
    
    col_sandbox_left, col_sandbox_right = st.columns([1, 1])
    
    # Left column: Log file/text upload
    with col_sandbox_left:
        st.markdown("#### 📂 Ingest Log / Trace")
        uploaded_log_file = st.file_uploader(
            "Upload Log file (.log, .txt, .xml)",
            type=["log", "txt", "xml"],
            key="sandbox_log_uploader"
        )
        
        default_log_val = ""
        if uploaded_log_file is not None:
            try:
                default_log_val = uploaded_log_file.read().decode("utf-8", errors="replace")
            except Exception as e:
                st.error(f"Error reading log file: {e}")
            
        log_content = st.text_area(
            "Log content / Stack trace:",
            value=default_log_val,
            height=180,
            key="sandbox_log_content"
        )
        
    # Right column: Python code upload
    with col_sandbox_right:
        st.markdown("#### 💻 Ingest Related Python Code")
        uploaded_code_file = st.file_uploader(
            "Upload Python source file (.py)",
            type=["py"],
            key="sandbox_code_uploader"
        )
        
        default_code_val = ""
        if uploaded_code_file is not None:
            try:
                default_code_val = uploaded_code_file.read().decode("utf-8", errors="replace")
            except Exception as e:
                st.error(f"Error reading code file: {e}")
            
        code_content = st.text_area(
            "Python Source Code:",
            value=default_code_val,
            height=180,
            key="sandbox_code_content"
        )
        
    st.markdown("---")
    
    if st.button("🛠️ Run Code Diagnostics & Fix Error", type="primary", use_container_width=True):
        if not log_content.strip():
            st.error("Please provide log content.")
        elif not code_content.strip():
            st.error("Please provide related Python code.")
        elif not st.session_state["groq_api_key"]:
            st.error("Groq API Key is required. Please set it in the sidebar.")
        else:
            with st.spinner("Troubleshooting code error..."):
                try:
                    from agents.nodes import get_llm
                    
                    system_prompt = (
                        "You are a Telecom SON Code Troubleshooter and Senior Software Engineer.\n"
                        "You are given a log file/stack trace and the corresponding Python code. "
                        "Analyze the log output to find the exact line and operation that failed, "
                        "and inspect the Python code to identify the bug.\n\n"
                        "Provide a clean diagnostic report formatted strictly as:\n\n"
                        "### 🔍 Identified Error\n"
                        "[State the exact exception type, message, and line number where it failed]\n\n"
                        "### 💡 Root Cause Analysis\n"
                        "[Explain why the code failed (e.g. key missing, out of bounds, type mismatch)]\n\n"
                        "### 🛠️ Step-by-Step Resolution\n"
                        "[Explain how to fix it in the code]\n\n"
                        "### 💻 Corrected Code Snippet\n"
                        "Provide the fully corrected python code block inside standard ```python ... ``` formatting."
                    )
                    
                    messages = [
                        ("system", system_prompt),
                        ("user", f"Log/Stack trace:\n{log_content}\n\nRelated Python Code:\n{code_content}")
                    ]
                    
                    llm = get_llm(model_name=DEFAULT_GROQ_MODEL)
                    response = llm.invoke(messages)
                    
                    st.markdown(response.content)
                    
                except Exception as e:
                    st.error(f"Diagnostics failed: {e}")

# --- TAB 5: GUARDRAILS MANAGER ---
with tab_guardrails:
    st.markdown("### 🛡️ Configurable Chatbot Guardrails Manager")
    st.markdown(
        "Manage input validation firewalls and output sanitization policies. "
        "Monitor security logs, blocked prompts, and compliance metrics in real-time."
    )
    
    # Load settings from SQLite
    g_settings = get_guardrail_settings()
    
    # Settings form
    with st.form("guardrails_config_form"):
        col_in, col_out = st.columns([1, 1])
        
        with col_in:
            st.markdown("#### 📥 Pre-processing Input Guardrails")
            input_off_topic = st.toggle(
                "Enable Off-Topic Semantic Filter",
                value=(g_settings.get("input_off_topic", "true") == "true"),
                help="Classifies query topic using a fast LLM model to block off-topic queries."
            )
            input_toxicity = st.toggle(
                "Enable Toxicity & Safety Filters",
                value=(g_settings.get("input_toxicity", "true") == "true"),
                help="Blocks queries containing abusive language or violations."
            )
            input_injection = st.toggle(
                "Enable Prompt Injection Protection",
                value=(g_settings.get("input_injection", "true") == "true"),
                help="Blocks attempts to override system prompts or instructions."
            )
            
        with col_out:
            st.markdown("#### 📤 Post-processing Output Guardrails")
            output_pii = st.toggle(
                "Enable PII Redactor / Scrubbing",
                value=(g_settings.get("output_pii", "true") == "true"),
                help="Masks emails, phone numbers, IP addresses, and MAC addresses in assistant responses."
            )
            output_mermaid = st.toggle(
                "Enable Mermaid Diagram Syntax Repair",
                value=(g_settings.get("output_mermaid", "true") == "true"),
                help="Validates and auto-fixes layout and syntax errors in generated Mermaid diagrams."
            )
            
        st.markdown("---")
        st.markdown("#### 📝 Custom Banned Words & Phrases")
        banned_words_input = st.text_area(
            "Restricted terms list (comma separated)",
            value=g_settings.get("banned_words", ""),
            placeholder="e.g. secret, bypass, override",
            help="Queries containing these phrases will be blocked instantly."
        )
        
        btn_save = st.form_submit_button("💾 Save Guardrails Configuration", type="primary")
        if btn_save:
            updated_settings = {
                "input_off_topic": "true" if input_off_topic else "false",
                "input_toxicity": "true" if input_toxicity else "false",
                "input_injection": "true" if input_injection else "false",
                "output_pii": "true" if output_pii else "false",
                "output_mermaid": "true" if output_mermaid else "false",
                "banned_words": banned_words_input
            }
            save_guardrail_settings(updated_settings)
            st.success("✅ Guardrails configuration saved successfully!")
            st.rerun()
            
    st.markdown("---")
    
    # Metrics Dashboard
    st.markdown("#### 📊 Security & Latency Dashboard")
    metrics = get_guardrail_metrics()
    violations = get_guardrail_violations()
    
    # Calculate total scans: user chat inputs + blocked inputs
    user_chat_count = len([m for m in get_chat_history(session_id) if m['role'] == 'user'])
    total_scans = user_chat_count + metrics['total_violations']
    
    col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
    with col_stat1:
        st.metric(label="🔍 Total Scans Performed", value=total_scans)
    with col_stat2:
        st.metric(
            label="🛡️ Blocked Violations", 
            value=metrics['total_violations'],
            delta=f"{metrics['total_violations']} blocked" if metrics['total_violations'] > 0 else "0",
            delta_color="inverse"
        )
    with col_stat3:
        # Filter post-processing redactions
        redacted_count = len([v for v in violations if "Redacted" in v['action_taken'] or "Scrubbed" in v['action_taken']])
        st.metric(label="🧹 PII Scrubbed Outputs", value=redacted_count)
    with col_stat4:
        st.metric(label="⚡ Avg Scanner Latency", value=f"{metrics['avg_latency_ms']} ms")
        
    st.markdown("---")
    
    # Violations Logs List
    st.markdown("#### 📜 Incident Logs")
    if violations:
        df_violations = pd.DataFrame(violations)
        df_violations["timestamp"] = pd.to_datetime(df_violations["timestamp"]).dt.strftime('%Y-%m-%d %H:%M:%S')
        st.dataframe(
            df_violations[["timestamp", "query", "rule_violated", "action_taken", "latency_ms"]],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("🟢 No security violations logged yet.")
