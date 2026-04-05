import docx
import sys

def read_docx(file_path):
    doc = docx.Document(file_path)
    with open('doc_impl_section.txt', 'w', encoding='utf-8') as f:
        for i, p in enumerate(doc.paragraphs[70:116]):
            f.write(f"[{i+70}] {p.style.name}: {p.text}\n")

if __name__ == "__main__":
    read_docx(sys.argv[1])
