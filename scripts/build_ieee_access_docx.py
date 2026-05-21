import argparse
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
XML_NS = "http://www.w3.org/XML/1998/namespace"
ET.register_namespace("w", W_NS)


def qn(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


def parse_article(path: Path) -> tuple[dict[str, str], list[dict[str, object]]]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    metadata: dict[str, str] = {}
    sections: list[dict[str, object]] = []

    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            idx += 1
            continue
        if line.startswith("## "):
            break
        if ":" not in line:
            raise ValueError(f"Invalid metadata line: {line}")
        key, value = line.split(":", 1)
        metadata[key.strip()] = value.strip()
        idx += 1

    current_h1 = None
    current_h2 = None
    paragraph_lines: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph_lines, current_h1, current_h2
        if not paragraph_lines:
            return
        paragraph = " ".join(line.strip() for line in paragraph_lines).strip()
        if paragraph:
            if current_h1 is None:
                raise ValueError("Paragraph found before first section heading")
            sections.append(
                {
                    "level": "p",
                    "h1": current_h1,
                    "h2": current_h2,
                    "text": paragraph,
                }
            )
        paragraph_lines = []

    while idx < len(lines):
        raw = lines[idx]
        line = raw.strip()
        if not line:
            flush_paragraph()
            idx += 1
            continue
        if line.startswith("## "):
            flush_paragraph()
            current_h1 = line[3:].strip()
            current_h2 = None
            sections.append({"level": "h1", "text": current_h1})
        elif line.startswith("### "):
            flush_paragraph()
            if current_h1 is None:
                raise ValueError("Subsection found before section heading")
            current_h2 = line[4:].strip()
            sections.append({"level": "h2", "h1": current_h1, "text": current_h2})
        else:
            paragraph_lines.append(raw)
        idx += 1

    flush_paragraph()
    return metadata, sections


def add_paragraph(body: ET.Element, style: str, text: str) -> None:
    paragraph = ET.SubElement(body, qn("p"))
    p_pr = ET.SubElement(paragraph, qn("pPr"))
    p_style = ET.SubElement(p_pr, qn("pStyle"))
    p_style.set(qn("val"), style)

    run = ET.SubElement(paragraph, qn("r"))
    run_props = ET.SubElement(run, qn("rPr"))
    no_proof = ET.SubElement(run_props, qn("noProof"))
    no_proof.set(qn("val"), "true")

    text_node = ET.SubElement(run, qn("t"))
    text_node.set(f"{{{XML_NS}}}space", "preserve")
    text_node.text = text


def build_document_xml(template_xml: bytes, metadata: dict[str, str], sections: list[dict[str, object]]) -> bytes:
    root = ET.fromstring(template_xml)
    body = root.find(qn("body"))
    if body is None:
        raise ValueError("Template document.xml is missing w:body")

    sect_pr = None
    if len(body) and body[-1].tag == qn("sectPr"):
        sect_pr = body[-1]

    for child in list(body):
        body.remove(child)

    add_paragraph(body, "DOP", f"Date of preparation {metadata.get('Date', 'March 28, 2026')}.")
    add_paragraph(body, "DOI", f"Digital Object Identifier {metadata.get('DOI', 'To be assigned')}")
    add_paragraph(body, "PaperTitle", metadata["Title"])
    add_paragraph(body, "AU", metadata["Authors"])

    affiliation_items = []
    for key, value in metadata.items():
        match = re.fullmatch(r"Affiliation\s+(\d+)", key)
        if match:
            affiliation_items.append((int(match.group(1)), value))
    for _, value in sorted(affiliation_items):
        add_paragraph(body, "PI", value)

    if "Corresponding" in metadata:
        add_paragraph(body, "PI", metadata["Corresponding"])
    if "Footnote" in metadata:
        add_paragraph(body, "FootnoteText", metadata["Footnote"])

    add_paragraph(body, "Abstract", f"ABSTRACT {metadata['Abstract']}")
    add_paragraph(body, "IT", f"INDEX TERMS {metadata['Index Terms']}")

    seen_h2: dict[str, int] = {}
    for item in sections:
        if item["level"] == "h1":
            style = "H1ListNoSpace" if item["text"] == "INTRODUCTION" else "H1ListSpace"
            add_paragraph(body, style, str(item["text"]))
        elif item["level"] == "h2":
            h1 = str(item["h1"])
            count = seen_h2.get(h1, 0)
            style = "H2First" if count == 0 else "H2Cont"
            add_paragraph(body, style, str(item["text"]))
            seen_h2[h1] = count + 1
        else:
            add_paragraph(body, "PARA", str(item["text"]))

    if sect_pr is not None:
        body.append(sect_pr)

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def build_docx(template_path: Path, article_path: Path, output_path: Path) -> None:
    metadata, sections = parse_article(article_path)
    required = ["Title", "Authors", "Abstract", "Index Terms"]
    missing = [field for field in required if field not in metadata]
    if missing:
        raise ValueError(f"Missing required metadata fields: {', '.join(missing)}")

    with zipfile.ZipFile(template_path, "r") as src:
        template_xml = src.read("word/document.xml")
        document_xml = build_document_xml(template_xml, metadata, sections)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as dst:
            for info in src.infolist():
                data = document_xml if info.filename == "word/document.xml" else src.read(info.filename)
                dst.writestr(info, data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an IEEE Access style DOCX from ARTICLE.md")
    parser.add_argument("--template", type=Path, required=True, help="Path to the IEEE Access DOCX template")
    parser.add_argument("--article", type=Path, required=True, help="Path to the manuscript markdown file")
    parser.add_argument("--output", type=Path, required=True, help="Path to the generated DOCX file")
    args = parser.parse_args()

    build_docx(args.template, args.article, args.output)
    print(f"Generated {args.output}")


if __name__ == "__main__":
    main()
