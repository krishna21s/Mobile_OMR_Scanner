import docx
import sys

def read_docx(file_path):
    doc = docx.Document(file_path)
    with open('doc_structure_utf8.txt', 'w', encoding='utf-8') as f:
        for i, p in enumerate(doc.paragraphs):
            if p.text.strip():
                f.write(f"[{i}] {p.style.name}: {p.text.strip()[:100]}\n")

if __name__ == "__main__":
    read_docx(sys.argv[1])
