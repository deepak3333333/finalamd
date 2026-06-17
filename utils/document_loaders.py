import os
import pypdf
import docx
from bs4 import BeautifulSoup
import xml.etree.ElementTree as ET

def load_text_file(file_path):
    """Safely loads plain text files (TXT, MD, PY, SQL, LOG) with fallback encodings."""
    encodings = ["utf-8", "latin-1", "utf-16", "cp1252"]
    for encoding in encodings:
        try:
            with open(file_path, "r", encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    # If all fail, read as bytes and replace errors
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()

def load_pdf(file_path):
    """Loads text from PDF files using pypdf."""
    reader = pypdf.PdfReader(file_path)
    text = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text.append(page_text)
    return "\n\n".join(text)

def load_docx(file_path):
    """Loads text from Microsoft Word documents using python-docx."""
    doc = docx.Document(file_path)
    text = []
    for para in doc.paragraphs:
        if para.text:
            text.append(para.text)
    for table in doc.tables:
        for row in table.rows:
            row_text = [cell.text for cell in row.cells if cell.text]
            if row_text:
                text.append(" | ".join(row_text))
    return "\n".join(text)

def load_html(file_path):
    """Loads and strips HTML content from Confluence exports or web pages."""
    html_content = load_text_file(file_path)
    soup = BeautifulSoup(html_content, "html.parser")
    # Remove script and style elements
    for script in soup(["script", "style"]):
        script.decompose()
    # Return text
    return soup.get_text(separator="\n")

def load_xml(file_path):
    """Loads XML documents and returns a formatted text representation."""
    try:
        tree = ET.parse(file_path)
        root = tree.getroot()
        
        def recurse_xml(node, depth=0):
            indent = "  " * depth
            text = f"{indent}<{node.tag}"
            for k, v in node.attrib.items():
                text += f' {k}="{v}"'
            
            node_text = (node.text or "").strip()
            children = list(node)
            
            if not children and not node_text:
                return text + " />\n"
            
            text += ">"
            if node_text:
                text += f" {node_text} "
            else:
                text += "\n"
                
            for child in children:
                text += recurse_xml(child, depth + 1)
                
            text += f"{indent if not node_text else ''}</{node.tag}>\n"
            return text
            
        return recurse_xml(root)
    except Exception as e:
        # Fallback to plain text load if XML parser fails
        return f"[XML Parse Error: {str(e)}]\n\n" + load_text_file(file_path)

def extract_text_from_file(file_path):
    """Main function that routes to appropriate document loader based on file extension."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found at: {file_path}")
        
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext == ".pdf":
        return load_pdf(file_path)
    elif ext in [".docx", ".doc"]:
        return load_docx(file_path)
    elif ext in [".html", ".htm"]:
        return load_html(file_path)
    elif ext == ".xml":
        return load_xml(file_path)
    elif ext in [".txt", ".md", ".py", ".sql", ".log", ".json", ".conf", ".ini", ".csv"]:
        return load_text_file(file_path)
    else:
        # Fallback for unknown file extensions (try as plain text)
        return load_text_file(file_path)
