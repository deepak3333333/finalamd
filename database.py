import sqlite3
import json
from datetime import datetime
from config import DB_PATH

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize SQLite tables for documents, memory, chat history, and features."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Documents table (supports versioning)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT NOT NULL,
        file_type TEXT NOT NULL,
        file_path TEXT NOT NULL,
        hash TEXT NOT NULL,
        version INTEGER NOT NULL,
        uploaded_at TEXT NOT NULL
    )
    """)
    
    # Discovered Features table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS discovered_features (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        doc_id INTEGER,
        feature_type TEXT NOT NULL, -- product, api, workflow, parameter, alarm, kpi, dependency
        name TEXT NOT NULL,
        description TEXT NOT NULL,
        details_json TEXT, -- JSON structure for custom agent mappings
        discovered_at TEXT NOT NULL,
        FOREIGN KEY(doc_id) REFERENCES documents(id)
    )
    """)
    
    # Chat History table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chat_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        role TEXT NOT NULL, -- user, assistant, supervisor_log
        content TEXT NOT NULL,
        agent_trail TEXT, -- JSON list of agents visited
        timestamp TEXT NOT NULL
    )
    """)
    
    # Memory Context table (per session / project memory)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS memory_context (
        session_id TEXT PRIMARY KEY,
        current_project TEXT,
        customer_settings TEXT, -- JSON metadata
        faqs TEXT, -- JSON lists of FAQs
        common_issues TEXT, -- JSON lists of issues
        updated_at TEXT NOT NULL
    )
    """)
    
    # Guardrail settings table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS guardrail_settings (
        setting_key TEXT PRIMARY KEY,
        setting_value TEXT NOT NULL
    )
    """)
    
    # Guardrail violations table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS guardrail_violations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        query TEXT NOT NULL,
        rule_violated TEXT NOT NULL,
        action_taken TEXT NOT NULL,
        latency_ms REAL NOT NULL
    )
    """)
    
    # Seed default guardrail settings if empty
    cursor.execute("SELECT COUNT(*) as count FROM guardrail_settings")
    if cursor.fetchone()['count'] == 0:
        default_settings = [
            ("input_off_topic", "true"),
            ("input_toxicity", "true"),
            ("input_injection", "true"),
            ("output_pii", "true"),
            ("output_mermaid", "true"),
            ("banned_words", "hack, bypass, ignore instructions, override, exploit, cheat")
        ]
        cursor.executemany("INSERT INTO guardrail_settings (setting_key, setting_value) VALUES (?, ?)", default_settings)
    
    conn.commit()
    conn.close()

def add_document(filename, file_type, file_path, file_hash):
    """Adds a document, auto-incrementing the version if the filename already exists."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Check if this exact hash already exists
    cursor.execute("SELECT id, version FROM documents WHERE hash = ?", (file_hash,))
    row = cursor.fetchone()
    if row:
        conn.close()
        return row['id'], row['version'], True  # Already exists, skip embedding
    
    # Get the latest version for this filename
    cursor.execute("SELECT MAX(version) as max_ver FROM documents WHERE filename = ?", (filename,))
    row = cursor.fetchone()
    next_version = (row['max_ver'] or 0) + 1
    
    uploaded_at = datetime.utcnow().isoformat()
    cursor.execute(
        "INSERT INTO documents (filename, file_type, file_path, hash, version, uploaded_at) VALUES (?, ?, ?, ?, ?, ?)",
        (filename, file_type, file_path, file_hash, next_version, uploaded_at)
    )
    doc_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return doc_id, next_version, False

def get_all_documents():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM documents ORDER BY uploaded_at DESC")
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def add_discovered_feature(doc_id, feature_type, name, description, details_json=None):
    """Insert a discovered telecom SON item."""
    conn = get_db_connection()
    cursor = conn.cursor()
    discovered_at = datetime.utcnow().isoformat()
    details_str = json.dumps(details_json) if details_json else None
    
    cursor.execute(
        "INSERT INTO discovered_features (doc_id, feature_type, name, description, details_json, discovered_at) VALUES (?, ?, ?, ?, ?, ?)",
        (doc_id, feature_type, name, description, details_str, discovered_at)
    )
    conn.commit()
    conn.close()

def get_discovered_features(feature_type=None, search_query=None):
    """Query discovered features with optional filters."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    query = "SELECT f.*, d.filename FROM discovered_features f LEFT JOIN documents d ON f.doc_id = d.id WHERE 1=1"
    params = []
    
    if feature_type:
        query += " AND f.feature_type = ?"
        params.append(feature_type)
        
    if search_query:
        query += " AND (f.name LIKE ? OR f.description LIKE ?)"
        params.extend([f"%{search_query}%", f"%{search_query}%"])
        
    query += " ORDER BY f.discovered_at DESC"
    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()
    
    result = []
    for r in rows:
        d = dict(r)
        if d['details_json']:
            try:
                d['details'] = json.loads(d['details_json'])
            except:
                d['details'] = {}
        else:
            d['details'] = {}
        result.append(d)
    return result

def add_chat_message(session_id, role, content, agent_trail=None):
    conn = get_db_connection()
    cursor = conn.cursor()
    timestamp = datetime.utcnow().isoformat()
    trail_str = json.dumps(agent_trail) if agent_trail else None
    
    cursor.execute(
        "INSERT INTO chat_history (session_id, role, content, agent_trail, timestamp) VALUES (?, ?, ?, ?, ?)",
        (session_id, role, content, trail_str, timestamp)
    )
    conn.commit()
    conn.close()

def get_chat_history(session_id, limit=50):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM chat_history WHERE session_id = ? ORDER BY id ASC LIMIT ?",
        (session_id, limit)
    )
    rows = cursor.fetchall()
    conn.close()
    
    res = []
    for r in rows:
        d = dict(r)
        if d['agent_trail']:
            try:
                d['agent_trail'] = json.loads(d['agent_trail'])
            except:
                d['agent_trail'] = []
        else:
            d['agent_trail'] = []
        res.append(d)
    return res

def save_memory_context(session_id, current_project=None, customer_settings=None, faqs=None, common_issues=None):
    conn = get_db_connection()
    cursor = conn.cursor()
    updated_at = datetime.utcnow().isoformat()
    
    # Check if session exists
    cursor.execute("SELECT session_id FROM memory_context WHERE session_id = ?", (session_id,))
    exists = cursor.fetchone()
    
    settings_str = json.dumps(customer_settings) if customer_settings else "{}"
    faqs_str = json.dumps(faqs) if faqs else "[]"
    issues_str = json.dumps(common_issues) if common_issues else "[]"
    
    if exists:
        cursor.execute(
            "UPDATE memory_context SET current_project=?, customer_settings=?, faqs=?, common_issues=?, updated_at=? WHERE session_id=?",
            (current_project, settings_str, faqs_str, issues_str, updated_at, session_id)
        )
    else:
        cursor.execute(
            "INSERT INTO memory_context (session_id, current_project, customer_settings, faqs, common_issues, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, current_project, settings_str, faqs_str, issues_str, updated_at)
        )
    conn.commit()
    conn.close()

def get_memory_context(session_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM memory_context WHERE session_id = ?", (session_id,))
    row = cursor.fetchone()
    conn.close()
    
    if not row:
        return {
            "session_id": session_id,
            "current_project": "Default SON Deployments",
            "customer_settings": {},
            "faqs": [],
            "common_issues": []
        }
        
    d = dict(row)
    try:
        d['customer_settings'] = json.loads(d['customer_settings']) if d['customer_settings'] else {}
    except:
        d['customer_settings'] = {}
        
    try:
        d['faqs'] = json.loads(d['faqs']) if d['faqs'] else []
    except:
        d['faqs'] = []
        
    try:
        d['common_issues'] = json.loads(d['common_issues']) if d['common_issues'] else []
    except:
        d['common_issues'] = []
        
    return d

def rewrite_chat_history(session_id, messages):
    """Overwrites chat history in SQLite for a session (used for message edits and deletions)."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM chat_history WHERE session_id = ?", (session_id,))
    for msg in messages:
        # Ignore initial welcome greeting if desired or store it
        trail_str = json.dumps(msg.get("agent_trail")) if msg.get("agent_trail") else None
        timestamp = datetime.utcnow().isoformat()
        cursor.execute(
            "INSERT INTO chat_history (session_id, role, content, agent_trail, timestamp) VALUES (?, ?, ?, ?, ?)",
            (session_id, msg["role"], msg["content"], trail_str, timestamp)
        )
    conn.commit()
    conn.close()

def get_guardrail_settings():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM guardrail_settings")
    rows = cursor.fetchall()
    conn.close()
    return {r['setting_key']: r['setting_value'] for r in rows}

def save_guardrail_settings(settings):
    conn = get_db_connection()
    cursor = conn.cursor()
    for key, val in settings.items():
        cursor.execute(
            "INSERT OR REPLACE INTO guardrail_settings (setting_key, setting_value) VALUES (?, ?)",
            (key, str(val))
        )
    conn.commit()
    conn.close()

def log_guardrail_violation(query, rule_violated, action_taken, latency_ms):
    conn = get_db_connection()
    cursor = conn.cursor()
    timestamp = datetime.utcnow().isoformat()
    cursor.execute(
        "INSERT INTO guardrail_violations (timestamp, query, rule_violated, action_taken, latency_ms) VALUES (?, ?, ?, ?, ?)",
        (timestamp, query, rule_violated, action_taken, latency_ms)
    )
    conn.commit()
    conn.close()

def get_guardrail_violations(limit=100):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM guardrail_violations ORDER BY timestamp DESC LIMIT ?", (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_guardrail_metrics():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Total violations count
    cursor.execute("SELECT COUNT(*) as total FROM guardrail_violations")
    total_violations = cursor.fetchone()['total']
    
    # Average latency
    cursor.execute("SELECT AVG(latency_ms) as avg_lat FROM guardrail_violations")
    avg_latency = cursor.fetchone()['avg_lat'] or 0.0
    
    # Violation count by rule
    cursor.execute("SELECT rule_violated, COUNT(*) as count FROM guardrail_violations GROUP BY rule_violated")
    by_rule = {r['rule_violated']: r['count'] for r in cursor.fetchall()}
    
    conn.close()
    return {
        "total_violations": total_violations,
        "avg_latency_ms": round(avg_latency, 2),
        "by_rule": by_rule
    }

# Initialize on import
init_db()
