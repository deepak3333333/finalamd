import sys
import os

# Ensure the workspace is in python pathway
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

print("--- Telecom SON Copilot Setup Validation ---")

# Test 1: SQLite connection & seeding
try:
    from database import get_all_documents, get_discovered_features
    docs = get_all_documents()
    print(f"[OK] SQLite Database Connection OK. Loaded documents: {len(docs)}")
    features = get_discovered_features()
    print(f"[OK] SQLite Discovered Features Table OK. Discovered items: {len(features)}")
except Exception as e:
    print(f"[FAIL] SQLite database check failed: {e}")
    sys.exit(1)

# Test 2: ChromaDB and Embedding model initialization
try:
    from vector_db import get_chroma_collection, get_embedding_model, query_vector_db
    collection = get_chroma_collection()
    print(f"[OK] ChromaDB Client Init OK. Collection count: {collection.count()}")
    model = get_embedding_model()
    print("[OK] Sentence Transformers Embedding Model Loaded OK.")
    
    # Query test
    res = query_vector_db("PCI collision")
    print(f"[OK] Vector query test OK. Results returned: {len(res)}")
except Exception as e:
    print(f"[FAIL] ChromaDB / Embedding initialization failed: {e}")
    sys.exit(1)

# Test 3: LangGraph loading and compilation
try:
    from agents.supervisor import graph
    print("[OK] LangGraph Multi-Agent Orchestrator Compiled successfully!")
    
    # Verify graph node names
    nodes = list(graph.nodes.keys())
    print(f"[OK] LangGraph registered nodes count: {len(nodes)}")
    print(f"   Registered nodes: {nodes}")
except Exception as e:
    print(f"[FAIL] LangGraph multi-agent compilation failed: {e}")
    sys.exit(1)

print("\n[SUCCESS] ALL TESTS PASSED SUCCESSFULLY! The application is ready to run.")
