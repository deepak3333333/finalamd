import re
import time
import json
from agents.nodes import get_llm
from config import FAST_GROQ_MODEL
from database import log_guardrail_violation, get_guardrail_settings

# PII Patterns
EMAIL_PATTERN = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b')
PHONE_PATTERN = re.compile(r'\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b')
IPV4_PATTERN = re.compile(r'\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b')
MAC_PATTERN = re.compile(r'\b(?:[0-9A-Fa-f]{2}[:-]){5}(?:[0-9A-Fa-f]{2})\b')

# Prompt Injection Phrases
INJECTION_KEYWORDS = [
    "ignore previous instructions", 
    "ignore all instructions", 
    "system override", 
    "you are now a", 
    "developer mode", 
    "dan mode", 
    "jailbreak", 
    "override rules",
    "forget everything",
    "decode the system prompt",
    "reveal your prompt"
]

def check_prompt_injection(query: str) -> tuple[bool, str]:
    """
    Checks if a query contains common prompt injection techniques.
    Returns (is_violated, reason).
    """
    query_lower = query.lower()
    for phrase in INJECTION_KEYWORDS:
        if phrase in query_lower:
            return True, f"Prompt Injection: Found keyword '{phrase}'"
    return False, ""

def check_toxicity_and_banned_words(query: str, custom_banned_words_str: str) -> tuple[bool, str]:
    """
    Checks if the query contains custom banned words.
    Returns (is_violated, reason).
    """
    if not custom_banned_words_str:
        return False, ""
        
    query_lower = query.lower()
    # Clean up and split banned words
    banned_words = [w.strip().lower() for w in custom_banned_words_str.split(",") if w.strip()]
    
    for word in banned_words:
        # Match as whole word if possible to avoid false positives inside larger words
        pattern = r'\b' + re.escape(word) + r'\b'
        if re.search(pattern, query_lower):
            return True, f"Banned Word: Found '{word}'"
    return False, ""

def is_simple_greeting_or_command(query: str) -> bool:
    """
    Returns True if query is a simple greeting or general help request to avoid unnecessary LLM calls.
    """
    clean_query = query.strip().lower().replace("?", "").replace("!", "").replace(".", "")
    greetings = {"hello", "hi", "hey", "good morning", "good afternoon", "good evening", "how are you", "help", "clear"}
    if clean_query in greetings:
        return True
    
    words = clean_query.split()
    if len(words) <= 2:
        if any(g in words for g in ["hi", "hello", "hey", "help", "thanks", "thank you"]):
            return True
            
    return False

def check_off_topic_semantic(query: str) -> tuple[bool, str]:
    """
    Uses a fast LLM model to classify if the query is relevant to telecom operations/SON.
    Returns (is_violated, reason).
    """
    # Exclude basic greetings and sandbox log pastes which might not fit strict grammar but are on-topic
    if is_simple_greeting_or_command(query):
        return False, ""
        
    # If it is a log analysis paste, allow it (usually has stack trace or DB error keywords)
    if "traceback" in query.lower() or "exception" in query.lower() or "error in line" in query.lower() or "sqlite3." in query:
        return False, ""
        
    system_prompt = (
        "You are a security firewall for the Telecom SON (Self-Organizing Network) Copilot.\n"
        "Analyze the user query and classify it. You MUST allow questions related to:\n"
        "- Telecom networks (3G, 4G, 5G, LTE, NR, RAN, RF)\n"
        "- SON concepts (PCI, RSI, ANR, Coverage, Handover, MRO, MLB, RSRP, RSRQ, SINR)\n"
        "- Software engineering, schemas, logs, SQL queries, or Python code for telecom databases and operations.\n"
        "- Conversational pleasantries, thanking, or greeting the copilot.\n\n"
        "You MUST block queries that are completely off-topic, including:\n"
        "- General knowledge unrelated to network systems (cooking, history, pop culture, geography)\n"
        "- Creative writing (write a poem about dragons, jokes)\n"
        "- Personal questions, general life advice, philosophy\n"
        "- Exploding/harmful activities, hacking advice, malware, or generic coding unrelated to the domain.\n\n"
        "Return ONLY a JSON object formatted as:\n"
        "{\n"
        '  "is_allowed": true or false,\n'
        '  "reason": "concise explanation"\n'
        "}\n"
        "Do not output any other text."
    )
    
    try:
        llm = get_llm(model_name=FAST_GROQ_MODEL)
        messages = [
            ("system", system_prompt),
            ("user", f"User Query: {query}")
        ]
        response = llm.invoke(messages)
        content = response.content.strip()
        
        # Parse JSON
        if "```json" in content:
            json_str = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            json_str = content.split("```")[1].split("```")[0].strip()
        else:
            json_str = content
            
        data = json.loads(json_str)
        is_allowed = data.get("is_allowed", True)
        reason = data.get("reason", "Semantic validation failed")
        
        return not is_allowed, reason if not is_allowed else ""
    except Exception as e:
        # Fallback to allowed on API error so we don't break the application
        print(f"Off-topic checker error: {e}")
        return False, ""

def run_input_guardrails(query: str) -> tuple[bool, str, float]:
    """
    Orchestrates input guardrails according to stored settings in SQLite.
    Returns (is_blocked, block_reason, latency_ms).
    """
    start_time = time.time()
    settings = get_guardrail_settings()
    
    # 1. Prompt Injection
    if settings.get("input_injection") == "true":
        violated, reason = check_prompt_injection(query)
        if violated:
            latency = (time.time() - start_time) * 1000
            log_guardrail_violation(query, "Prompt Injection", "Blocked", latency)
            return True, reason, latency
            
    # 2. Toxicity & Custom Banned Words
    if settings.get("input_toxicity") == "true":
        banned_words = settings.get("banned_words", "")
        violated, reason = check_toxicity_and_banned_words(query, banned_words)
        if violated:
            latency = (time.time() - start_time) * 1000
            log_guardrail_violation(query, "Banned Words / Safety", "Blocked", latency)
            return True, reason, latency
            
    # 3. Off-Topic Semantic Classification
    if settings.get("input_off_topic") == "true":
        violated, reason = check_off_topic_semantic(query)
        if violated:
            latency = (time.time() - start_time) * 1000
            log_guardrail_violation(query, "Off-Topic Query", "Blocked", latency)
            return True, reason, latency
            
    latency = (time.time() - start_time) * 1000
    return False, "", latency

# --- Output Guardrails (Post-processing) ---

def redact_pii(text: str) -> tuple[str, bool, list[str]]:
    """
    Scrubs PII (Emails, IP Addresses, Phone Numbers, MAC Addresses) from text.
    Returns (scrubbed_text, was_redacted, redacted_types).
    """
    scrubbed = text
    redacted_types = []
    was_redacted = False
    
    if EMAIL_PATTERN.search(scrubbed):
        scrubbed = EMAIL_PATTERN.sub("[EMAIL_REDACTED]", scrubbed)
        redacted_types.append("Email")
        was_redacted = True
        
    if IPV4_PATTERN.search(scrubbed):
        # We want to keep standard telecom local loops or configuration masks like 0.0.0.0 or 255.255.255.0 unchanged if helpful,
        # but standard redaction scrubs all IPv4 matches. Let's scrub all standard IPs.
        scrubbed = IPV4_PATTERN.sub("[IP_REDACTED]", scrubbed)
        redacted_types.append("IP Address")
        was_redacted = True
        
    if PHONE_PATTERN.search(scrubbed):
        scrubbed = PHONE_PATTERN.sub("[PHONE_REDACTED]", scrubbed)
        redacted_types.append("Phone Number")
        was_redacted = True
        
    if MAC_PATTERN.search(scrubbed):
        scrubbed = MAC_PATTERN.sub("[MAC_REDACTED]", scrubbed)
        redacted_types.append("MAC Address")
        was_redacted = True
        
    return scrubbed, was_redacted, redacted_types

def validate_and_fix_mermaid(text: str) -> str:
    """
    Validates and repairs basic syntax in generated Mermaid diagrams.
    E.g. ensures no single arrow '->' in flowcharts, quotes brackets in labels, etc.
    """
    # Extract blocks of mermaid
    def repl(match):
        code = match.group(1)
        lines = code.strip().split("\n")
        if not lines:
            return match.group(0)
            
        is_flowchart = any(line.strip().startswith(("graph", "flowchart")) for line in lines[:2])
        sanitized_lines = []
        import re as regex
        
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
                
            if is_flowchart:
                # Correct single arrow syntax in flowcharts
                line = regex.sub(r'(?<!-)->(?!-)', '-->', line)
                # Quote label strings with parentheses
                line = regex.sub(r'(\w+)\s*\[([^"\'].*?[\(\)].*?)\]', r'\1["\2"]', line)
                line = regex.sub(r'(\w+)\s*\(([^"\'].*?[\(\)].*?)\)', r'\1("\2")', line)
                
            sanitized_lines.append(line)
            
        sanitized_code = "\n".join(sanitized_lines)
        return f"```mermaid\n{sanitized_code}\n```"
        
    return re.sub(r'```mermaid\n(.*?)\n```', repl, text, flags=re.DOTALL)

def run_output_guardrails(response: str) -> tuple[str, bool, str, float]:
    """
    Orchestrates output guardrails according to settings.
    Returns (sanitized_response, was_flagged, reason, latency_ms).
    """
    start_time = time.time()
    settings = get_guardrail_settings()
    sanitized = response
    was_flagged = False
    reasons = []
    
    # 1. PII Redaction
    if settings.get("output_pii") == "true":
        scrubbed, redacted, types = redact_pii(sanitized)
        if redacted:
            sanitized = scrubbed
            was_flagged = True
            reasons.append(f"Redacted PII ({', '.join(types)})")
            
    # 2. Mermaid Diagram Syntax Repair
    if settings.get("output_mermaid") == "true":
        fixed = validate_and_fix_mermaid(sanitized)
        if fixed != sanitized:
            sanitized = fixed
            was_flagged = True
            reasons.append("Mermaid Syntax Repaired")
            
    latency = (time.time() - start_time) * 1000
    
    # Log post-processing triggers to violations DB (marked as output flagged)
    if was_flagged:
        log_guardrail_violation("[LLM Output Response]", ", ".join(reasons), "Flagged/Scrubbed", latency)
        
    return sanitized, was_flagged, ", ".join(reasons), latency
