"""Derive publication identity and heading locators."""
import json
from hashlib import sha256

from phase1.publication.alignment import FIGURE_TYPES, HEADING, active_lines
from phase1.publication.heading_text import heading_navigation_text


def publication_version(document_id, source_version, markdown, blocks, figures):
    records = [{key: value for key, value in block.items() if key != "published_version"} for block in blocks]
    bound = {str(block["id"]): block.get("page") for block in blocks if block.get("type") in FIGURE_TYPES}
    source_figures = {key: figure for key, figure in figures.items()
                      if key in bound and bound[key] is not None and bound[key] == figure.get("page")}
    data = json.dumps([document_id, source_version, markdown, records, source_figures],
                      sort_keys=True, ensure_ascii=False)
    return sha256(data.encode("utf-8")).hexdigest()[:16]


def markdown_headings(markdown, source_version, version):
    return [
        {"id": f"heading-{index + 1}", "level": len(match[1]), "text": match[2].strip(),
         "line": index + 1, "source_version": source_version, "published_version": version}
        for index, line in active_lines(markdown.splitlines())
        if (match := HEADING.fullmatch(line))
    ]


def canonical_headings(markdown, blocks, source_version, version):
    headings = markdown_headings(markdown, source_version, version)
    titles = {(row["text"], row["level"]) for row in headings}
    for block in blocks:
        if block.get("heading_provenance") == "source_positioned_text":
            title = (heading_navigation_text(block), block["level"])
            if title in titles:
                continue
            headings.append({
                "id": block["id"], "text": title[0], "level": title[1], "line": block.get("markdown_line"),
                "page": block["page"], "bbox": block["bbox"], "source_version": source_version,
                "published_version": version,
            })
            titles.add(title)
    return headings
