"""Independent source and ranking checks for Slice 6 qualification only."""

from __future__ import annotations

import csv
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
from math import log2
from pathlib import Path
import re
from statistics import mean
from unicodedata import normalize

from pypdf import PdfReader

SCORER_VERSION = "2.0"

KS = (1, 3, 5, 10)
_HIT = re.compile(r"^(`{3,})text\n(.*?)\n\1$", re.M | re.S)


def normalized(value: str) -> str:
    return " ".join(normalize("NFKC", value).split())


def wire(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()


def _fraction(value):
    try:
        return Fraction(str(value).replace(",", ""))
    except (ValueError, ZeroDivisionError, TypeError):
        return None


def _paragraphs(text):
    return re.split(r'(?<=[.!?])\s+(?=[A-Z“"\[])', normalized(text))


def ir_metrics(grades: list[int], judged: list[int]) -> dict | None:
    """One distinct judged unit per rank, zero gain for missing or duplicate units."""
    if not judged:
        return None
    ideal = sorted(judged, reverse=True)
    first = next((i for i, grade in enumerate(grades, 1) if grade), None)
    metrics = {"MRR": 1 / first if first else 0.0}
    for k in KS:
        observed = grades[:k]
        found = sum(grade > 0 for grade in observed)
        def dcg(values):
            return sum((2**grade - 1) / log2(i + 2) for i, grade in enumerate(values))
        metrics.update({
            f"Precision@{k}": found / k, f"Recall@{k}": found / len(judged),
            f"nDCG@{k}": dcg(observed) / dcg(ideal[:k]),
        })
    return {name: round(value, 6) for name, value in metrics.items()}


def rank_result(hits, documents, evidence, records, source_pages=None):
    """Score candidate hits emitted by the retriever, never executor source selections."""
    doc_rank = list(dict.fromkeys(hit.document_id for hit in hits))
    distinct = list(dict.fromkeys((hit.document_id, hit.input_id) for hit in hits))
    earned = set()
    evidence_rank = []
    for document_id, input_id in distinct:
        record = records.get((document_id, input_id))
        possible = []
        if record:
            for i, j in enumerate(evidence):
                if (i in earned or document_id != j["document_id"] or j["page"] not in record.page_refs
                        or record.evidence_type != j["evidence_type"]):
                    continue
                # Historical judgments supply anchors. Blind judgments supply a detached
                # source sentence, checked word for word at the frozen page.
                if source_pages is not None:
                    text = source_pages.get((document_id, input_id), {}).get(j["page"], "")
                else:
                    text = record.text
                text = normalized(text).casefold()
                probes = [j["sentence"]] if "sentence" in j else j["anchors"]
                if probes and all(re.search(r"(?<!\w)" + re.escape(normalized(probe).casefold()) + r"(?!\w)", text)
                                  for probe in probes):
                    possible.append((j["grade"], -i))
        grade, index = max(possible, default=(0, 0))
        if grade:
            earned.add(-index)
        evidence_rank.append({"document_id": document_id, "input_id": input_id, "grade": grade,
                              "judgment": -index if grade else None})
    return {
        "document_ranking": doc_rank, "evidence_ranking": evidence_rank,
        "document_ir": ir_metrics([documents.get(doc, 0) for doc in doc_rank], list(documents.values())),
        "evidence_ir": ir_metrics([item["grade"] for item in evidence_rank], [j["grade"] for j in evidence]),
    }


def candidate_source_pages(commits, pointers, canonical, records):
    """Bind ranked input text to its original physical pages in the admitted manifest."""
    pages_by_input = {}
    for document, artifact in canonical.items():
        retained = commits.canonical_publication(pointers[document])
        if retained is None:
            raise ValueError(f"No retained artifact for {document}")
        for entry in json.loads(retained.manifest)["inputs"]:
            key = document, entry["id"]
            record = records.get(key)
            if record is None:
                continue
            pages: dict[int, list[str]] = {}
            for span in entry["source"]["spans"]:
                block = artifact["blocks"].get(str(span["block_id"]))
                if not block or block.get("status") != "evidence":
                    continue
                content = block.get("content") or ""
                ranges = block.get("source_spans") or [{"page": block.get("page"), "start": 0, "end": len(content)}]
                for physical in ranges:
                    start = max(span["start"], physical["start"])
                    end = min(span["end"], physical["end"])
                    if start < end and physical["page"] in record.page_refs:
                        pages.setdefault(physical["page"], []).append(content[start:end])
            pages_by_input[key] = {page: "\n".join(parts) for page, parts in pages.items()}
            # A typed serialization may be the exact indexed evidence even when
            # cell grids have no text offsets, provided its input has one page.
            if len(record.page_refs) == 1 and record.evidence_type != "narrative":
                pages_by_input[key] = {record.page_refs[0]: record.text}
    return pages_by_input


def read_pdf_pages(path: Path) -> dict[int, tuple[str, str]]:
    """Read the untouched source using a different library from Poppler ingestion."""
    return {i: (normalized(page.extract_text()), normalized(page.extract_text(extraction_mode="layout")))
            for i, page in enumerate(PdfReader(path).pages, 1)}


def read_csv_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = tuple(reader.fieldnames or ())
        rows = {}
        while True:
            source_row = reader.line_num + 1
            row = next(reader, None)
            if row is None:
                return header, rows
            rows[source_row] = row


def audit_passage(part, pointer, artifact, pages):
    c = part.citation
    if not pointer or not artifact or (c.publication_id, c.source_version, c.published_version, c.artifact_sha256) != (
        pointer.publication_id, pointer.source_version, pointer.published_version, pointer.canonical_digest,
    ):
        return "publication_mismatch"
    location = c.model_dump(mode="json", exclude={"citation_id"})
    expected_id = sha256(json.dumps([pointer.workspace_id, location], sort_keys=True).encode()).hexdigest()
    if c.citation_id != expected_id:
        return "citation_identity_mismatch"
    block = artifact["blocks"].get(c.block_id)
    if not block or block.get("status") != "evidence" or sha256(part.text.encode()).hexdigest() != c.passage_sha256:
        return "canonical_digest_or_block_mismatch"
    if c.start is not None and c.end is not None:
        ranges = block.get("source_spans")
        physically_bound = (block.get("page") == c.page if ranges is None else any(
            span["page"] == c.page and span["start"] <= c.start < c.end <= span["end"] for span in ranges
        ))
        content = block.get("content") or ""
        if (not physically_bound or not 0 <= c.start < c.end <= len(content) or content[c.start:c.end] != part.text):
            return "canonical_span_mismatch"
    elif c.row_index is not None and c.cell_coordinates:
        # A printed table need not serialize into the same string as canonical rows.
        # Score a table row conservatively by all coordinates and the original row.
        rows = block.get("rows") or []
        selected = [row for i, row in enumerate(rows, 1)
                    if (row.get("row number", i) if isinstance(row, dict) else i) == c.row_index]
        if len(selected) != 1 or any((r, p) != (c.row_index, c.page) for r, _, p in c.cell_coordinates):
            return "canonical_grid_locator_mismatch"
        raw = selected[0]
        cells = raw["cells"] if isinstance(raw, dict) else raw
        if any(not 1 <= col <= len(cells) for _, col, _ in c.cell_coordinates):
            return "canonical_grid_locator_mismatch"
        values = [cells[col-1] for _, col, _ in c.cell_coordinates]
        sequence = normalized(" ".join(str(v.get("text", v.get("content", ""))) if isinstance(v, dict) else str(v)
                                       for v in values))
        if sequence and any(sequence in text for text in pages.get(c.page, ())):
            return None
        return "original_grid_row_unverified"
    else:
        return "missing_source_span"
    if not any(normalized(part.text) in text for text in pages.get(c.page, ())):
        return "original_passage_missing"
    return None


def _structured_display(sr):
    """Parse deterministic output independently, using labels and exact tokens."""
    label = f"{sr.operation} on {json.dumps(sr.document_id, ensure_ascii=False)}"
    counts = f"Scanned {sr.scanned_rows} rows. Matched {sr.matched_rows} rows."
    unit = sr.unit
    if unit == "%" and sr.source_kind == "dataset" and getattr(sr.execution_plan, "op", "delta") == "delta":
        unit = "(fraction of 1, source format percent)"
    if sr.operation == "schema":
        cols = ", ".join(sr.selected_columns)
        return f"{label} columns: {cols}. Source version {sr.source_version}, published version {sr.published_version}."
    if sr.operation == "select":
        rows = "\n".join(json.dumps(row, ensure_ascii=False) for row in sr.rows)
        page = f"{label}. {counts} Showing {len(sr.rows)} rows on this page."
        if sr.has_more:
            page += " More rows are available via the returned cursor."
        if not rows:
            return page
        fence = "`" * max(3, max((len(r) for r in re.findall(r"`+", rows)), default=0) + 1)
        return f"{page}\n{fence}text\n{rows}\n{fence}"
    if sr.operation == "group_by":
        groups = sr.groups[:50]
        values = "\n".join(
            json.dumps({"group": group.group_key, "value": group.value, "unit": unit}, ensure_ascii=False)
            for group in groups
        )
        summary = f"{label}. {counts} Showing {len(groups)} of {len(sr.groups)} groups."
        if not values:
            return summary
        fence = "`" * max(3, max((len(r) for r in re.findall(r"`+", values)), default=0) + 1)
        return f"{summary}\n{fence}text\n{values}\n{fence}"
    return f"{label} = {sr.scalar_value}{' ' + unit if unit else ''}. {counts}"


def _selection_digest(selected, used):
    digest = sha256()
    for index, row in selected:
        cells = []
        for name in used:
            raw_value = row[name]
            if not raw_value:
                cells.append(["text", True, None, None])
            else:
                numeric = _fraction(raw_value)
                kind = "number" if numeric is not None else "text"
                display = str(Decimal(raw_value)) if kind == "number" else raw_value
                cells.append([kind, False, display, None])
        digest.update(sha256(wire([None, index, None, [], cells])).digest())
    return digest.hexdigest()


def audit_scalar(result, expected, pointer, original, column_ids):
    if not expected or not pointer or original is None or result.execution_plan is None:
        return False
    if (result.document_id, result.operation, result.unit, result.complete) != (
        expected["document_id"], expected["operation"], expected["unit"], True,
    ) or result.status != "supported":
        return False
    header, raw = original
    if len(header) != len(column_ids):
        return False
    selectors = dict(zip(header, column_ids, strict=True))
    plan = result.execution_plan
    if not hasattr(plan, "predicates") or plan.document_id != pointer.document_id or plan.operation != result.operation:
        return False
    column = expected["column"]
    condition = expected["where"]
    target = selectors.get(column) if column else None
    if plan.target_column != target:
        return False
    actual_filters = [(p.column, p.op, p.value) for p in plan.predicates]
    if actual_filters != ([(selectors.get(condition[0]), "eq", condition[1])] if condition else []):
        return False
    if plan.group_by_columns or plan.select_columns or plan.cursor or plan.sort_keys:
        return False
    selected = [(i, row) for i, row in raw.items() if not condition or row[condition[0]] == condition[1]]
    if expected["rows"] is not None and [i for i, _ in selected] != expected["rows"]:
        return False
    values = []
    for _, row in selected:
        if column and row[column] not in {"", "NA"}:
            value = _fraction(row[column])
            if value is None:
                return False
            values.append(value)
    if result.operation == "count":
        value = Fraction(len(selected) if column is None else len(values))
    elif values and result.operation in {"sum", "avg", "min", "max"}:
        value = {"sum": sum(values), "avg": sum(values) / len(values),
                 "min": min(values), "max": max(values)}[result.operation]
    else:
        return False
    if (_fraction(result.scalar_value) != value or _fraction(expected["value"]) != value
            or not result.exact_ratio or _fraction(result.exact_ratio[0]) is None
            or not _fraction(result.exact_ratio[1])
            or _fraction(result.exact_ratio[0]) / _fraction(result.exact_ratio[1]) != value):
        return False
    if len(result.lineage) != 1:
        return False
    proof = result.lineage[0]
    if (proof.document_id, proof.workspace_id, proof.publication_id, proof.artifact_id, proof.source_version,
        proof.published_version, proof.sheet_id) != (
        pointer.document_id, pointer.workspace_id, pointer.publication_id, pointer.dataset_artifact_id,
        pointer.source_version, pointer.published_version, plan.sheet_id,
    ):
        return False
    if (proof.scanned_rows, result.scanned_rows, result.expected_total_rows,
        proof.matched_rows, result.matched_rows) != (len(raw), len(raw), len(raw), len(selected), len(selected)):
        return False
    if (proof.plan_digest != sha256(wire(plan.model_dump(mode="json", exclude={"cursor"}))).hexdigest()
            or result.plan_digest != sha256(wire(plan.model_dump(mode="json"))).hexdigest()):
        return False
    used = [name for name in header if name == column or (condition and name == condition[0])]
    if tuple(selectors[name] for name in used) != proof.column_ids:
        return False
    return proof.selection_sha256 == _selection_digest(selected, used)


def audit_schema(result, pointer, original, column_ids):
    """Independently verify zero-row-scan schema output against original headers and pointer lineage."""
    if pointer is None or original is None:
        return False
    header, _rows = original
    plan = result.execution_plan
    if (
        plan is None
        or plan.document_id != pointer.document_id
        or plan.operation != "schema"
        or result.operation != "schema"
        or result.scanned_rows != 0
        or result.matched_rows != 0
        or len(result.lineage) != 1
        or len(header) != len(column_ids)
    ):
        return False
    lineage = result.lineage[0]
    if (
        lineage.workspace_id,
        lineage.document_id,
        lineage.publication_id,
        lineage.source_version,
        lineage.published_version,
        lineage.artifact_id,
    ) != (
        pointer.workspace_id,
        pointer.document_id,
        pointer.publication_id,
        pointer.source_version,
        pointer.published_version,
        pointer.dataset_artifact_id,
    ):
        return False
    return (
        tuple(result.selected_columns) == tuple(header)
        and tuple(lineage.column_ids) == tuple(column_ids)
    )


def audit_selection(result, expected, pointer, original, column_ids):
    if not expected or pointer is None or original is None:
        return False
    header, rows = original
    plan = result.execution_plan
    if (plan is None or result.document_id != expected["document_id"]
            or plan.document_id != pointer.document_id or plan.operation != "select"
            or not hasattr(plan, "predicates") or len(result.lineage) != 1
            or len(header) != len(column_ids)):
        return False
    selectors = dict(zip(header, column_ids, strict=True))
    condition = expected.get("where")
    conditions = (
        [tuple(condition)] if condition and isinstance(condition[0], str)
        else [tuple(pair) for pair in condition] if condition
        else []
    )
    if any(col not in selectors for col, _ in conditions):
        return False
    expected_filters = [(selectors[col], "eq", val) for col, val in conditions]
    if [(p.column, p.op, p.value) for p in plan.predicates] != expected_filters:
        return False
    select_cols = expected.get("select_columns")
    if select_cols:
        if any(col not in selectors for col in select_cols):
            return False
        if tuple(plan.select_columns) != tuple(selectors[col] for col in select_cols):
            return False
    elif plan.select_columns:
        return False
    sort_by = expected.get("sort_by")
    if sort_by:
        if any(col not in selectors for col, _ in sort_by):
            return False
        if [(k.column, k.order) for k in plan.sort_keys] != [(selectors[col], order) for col, order in sort_by]:
            return False
    elif plan.sort_keys:
        return False

    scanned_selected = [
        (i, row) for i, row in rows.items()
        if all(row[col] == val for col, val in conditions)
    ]
    selected = scanned_selected
    if sort_by:
        def sort_key(item):
            idx, row = item
            parts = []
            for col, order in sort_by:
                num = _fraction(row[col])
                val = (0, num) if num is not None else (1, str(row[col]).casefold())
                parts.append(val)
            return parts[0] if len(parts) == 1 else tuple(parts), idx
        reverse = len(sort_by) == 1 and sort_by[0][1] == "desc"
        selected = sorted(scanned_selected, key=lambda item: (sort_key(item)[0], -item[0] if reverse else item[0]), reverse=reverse)
    limit = expected.get("limit")
    if limit is not None:
        if plan.limit != limit:
            return False
        page = selected[:limit]
    else:
        page = selected[:plan.limit]

    projected_names = list(select_cols) if select_cols else list(header)
    expected_rows = [{col: row[col] for col in projected_names} for _, row in page]
    if expected.get("rows") is not None and [i for i, _ in page] != expected["rows"]:
        return False
    used_names = [
        name for name in header
        if (not select_cols or name in select_cols)
        or any(name == col for col, _ in conditions)
        or (sort_by and any(name == c for c, _ in sort_by))
    ]
    proof = result.lineage[0]
    return (
        result.complete and result.status == "supported"
        and list(result.rows) == expected_rows
        and [c.row_number for c in result.row_citations] == [i for i, _ in page]
        and result.scanned_rows == proof.scanned_rows == len(rows)
        and result.matched_rows == proof.matched_rows == len(selected)
        and result.has_more == (len(selected) > len(page))
        and bool(result.next_cursor) == result.has_more
        and proof.plan_digest == sha256(wire(plan.model_dump(mode="json", exclude={"cursor"}))).hexdigest()
        and proof.column_ids == tuple(selectors[name] for name in used_names)
        and proof.selection_sha256 == (_selection_digest(scanned_selected, used_names) if scanned_selected else sha256(b"").hexdigest())
        and (proof.publication_id, proof.artifact_id, proof.source_version, proof.published_version) == (
            pointer.publication_id, pointer.dataset_artifact_id, pointer.source_version, pointer.published_version,
        )
    )


def audit_groups(result, expected, pointer, original, column_ids):
    if not expected or pointer is None or original is None:
        return False
    header, rows = original
    plan = result.execution_plan
    if (plan is None or result.document_id != expected["document_id"]
            or plan.document_id != pointer.document_id or plan.operation != "group_by"
            or not hasattr(plan, "predicates") or len(result.lineage) != 1
            or len(header) != len(column_ids)):
        return False
    selectors = dict(zip(header, column_ids, strict=True))
    group_cols = expected.get("group_by_columns", ())
    target_col = expected.get("target_column")
    condition = expected.get("where")
    if (not group_cols or any(c not in selectors for c in group_cols)
            or (target_col and target_col not in selectors)
            or (condition and condition[0] not in selectors)):
        return False
    if tuple(plan.group_by_columns) != tuple(selectors[c] for c in group_cols):
        return False
    if plan.target_column != (selectors[target_col] if target_col else None):
        return False
    expected_filters = [(selectors[condition[0]], "eq", condition[1])] if condition else []
    if [(p.column, p.op, p.value) for p in plan.predicates] != expected_filters:
        return False
    scanned_selected = [(i, row) for i, row in rows.items() if not condition or row[condition[0]] == condition[1]]
    buckets = {}
    for _, row in scanned_selected:
        gkey = tuple(row[c] or None for c in group_cols)
        acc = buckets.setdefault(gkey, [0, Fraction(0)])
        acc[0] += 1
        if target_col and row[target_col] not in {"", "NA"}:
            val = _fraction(row[target_col])
            if val is None:
                return False
            acc[1] += val
    expected_groups = [
        (gkey, str(acc[1] if target_col else acc[0]), acc[0])
        for gkey, acc in sorted(buckets.items(), key=lambda item: item[0])
    ]
    if expected.get("groups") is not None and expected_groups != expected["groups"]:
        return False
    used_names = [
        name for name in header
        if name in group_cols or name == target_col or (condition and name == condition[0])
    ]
    proof = result.lineage[0]
    return (
        result.complete and result.status == "supported"
        and result.unit == expected.get("unit")
        and [(g.group_key, g.value, g.count) for g in result.groups] == expected_groups
        and result.scanned_rows == proof.scanned_rows == len(rows)
        and result.matched_rows == proof.matched_rows == len(scanned_selected)
        and proof.plan_digest == sha256(wire(plan.model_dump(mode="json", exclude={"cursor"}))).hexdigest()
        and proof.column_ids == tuple(selectors[name] for name in used_names)
        and proof.selection_sha256 == (_selection_digest(scanned_selected, used_names) if scanned_selected else sha256(b"").hexdigest())
        and (proof.publication_id, proof.artifact_id, proof.source_version, proof.published_version) == (
            pointer.publication_id, pointer.dataset_artifact_id, pointer.source_version, pointer.published_version,
        )
    )


def audit_empty_selection(result, expected, pointer, original, column_ids):
    if not expected or expected["rows"] or pointer is None or original is None:
        return False
    header, rows = original
    column, value = expected["where"]
    plan = result.execution_plan
    if (plan is None or result.document_id != expected["document_id"]
            or plan.document_id != pointer.document_id or plan.operation != "select"
            or not hasattr(plan, "predicates") or len(result.lineage) != 1
            or column not in header or len(header) != len(column_ids) or plan.select_columns):
        return False
    column_id = column_ids[header.index(column)]
    proof = result.lineage[0]
    return (
        [(p.column, p.op, p.value) for p in plan.predicates] == [(column_id, "eq", value)]
        and not any(row[column] == value for row in rows.values())
        and result.complete and result.status == "supported" and not result.rows and not result.row_citations
        and result.scanned_rows == proof.scanned_rows == len(rows)
        and result.matched_rows == proof.matched_rows == 0 and not result.has_more and not result.next_cursor
        and proof.plan_digest == sha256(wire(plan.model_dump(mode="json", exclude={"cursor"}))).hexdigest()
        and proof.column_ids == tuple(column_ids)
        and proof.selection_sha256 == sha256(b"").hexdigest()
        and (proof.publication_id, proof.artifact_id, proof.source_version, proof.published_version) == (
            pointer.publication_id, pointer.dataset_artifact_id, pointer.source_version, pointer.published_version,
        )
    )


def score_answer(case, result, pointers, canonical, pdf_pages, csv_rows, schemas):
    """Score complete typed answers and cross-verify every surfaced citation."""
    claims, evidence, compared = result.claims, result.claim_evidence, {}
    notes = []
    citations = {c.citation_id: c for c in result.citations}
    candidate_failures = {}
    for ev in (*result.evidence, *evidence):
        for part in ev.passages:
            key = part.citation.citation_id
            if key not in compared:
                document = part.citation.document_id
                compared[key] = audit_passage(part, pointers.get(document), canonical.get(document),
                                              pdf_pages.get(document, {}))
    for reason in compared.values():
        if reason:
            candidate_failures[reason] = candidate_failures.get(reason, 0) + 1
    if len(citations) != len(result.citations):
        notes.append("duplicate_citation")
    if {cid for c in claims for cid in c.citation_ids} != citations.keys():
        notes.append("extraneous_or_missing_citations")
    expected_ids = case.get("expected_claims", [])
    expected_by_req: dict[str, set[tuple[str, int, str]]] = {}
    excluded_by_req: dict[str, set[tuple[str, int, str]]] = {}
    for j in (*case["evidence_judgments"], *case.get("expected_sentences", [])):
        if "sentence" not in j:
            continue
        rid = j.get("requirement_id") or (expected_ids[0] if len(expected_ids) == 1 else None)
        if rid is not None:
            expected_by_req.setdefault(rid, set()).update(
                (j["document_id"], j["page"], s) for s in _paragraphs(j["sentence"])
            )
    for rid, ex_list in (case.get("excluded_sentences") or {}).items():
        for j in ex_list:
            excluded_by_req.setdefault(rid, set()).update(
                (j["document_id"], j["page"], s) for s in _paragraphs(j["sentence"])
            )
    if len(expected_by_req) > 1:
        for rid in expected_by_req:
            for other_rid, other_sents in expected_by_req.items():
                if other_rid != rid:
                    excluded_by_req.setdefault(rid, set()).update(other_sents - expected_by_req[rid])

    found_sentences = set()
    found_by_req: dict[str, set[tuple[str, int, str]]] = {}
    proved = []
    for claim in claims:
        if claim.kind == "calculation":
            structured = [sr for sr in result.structured_results if sr.requirement_id == claim.requirement_id]
            if (len(structured) != 1 or claim.citation_ids or claim.evidence_keys
                    or claim.structured_digests != (structured[0].result_digest,)):
                notes.append("unbound_calculation")
                continue
            sr = structured[0]
            if (not audit_scalar(sr, case.get("expected_scalar"), pointers.get(sr.document_id),
                                 csv_rows.get(sr.document_id), schemas.get(sr.document_id, ()))
                    or claim.text != _structured_display(sr) or result.rendered_answer.count(claim.text) != 1):
                notes.append("typed_value_operand_unit_or_lineage_mismatch")
                continue
        elif claim.kind == "selection":
            matches = [sr for sr in result.structured_results if sr.requirement_id == claim.requirement_id]
            if len(matches) != 1:
                notes.append("unbound_selection")
                continue
            sr = matches[0]
            display = _structured_display(sr)
            if sr.operation == "group_by":
                verified = audit_groups(sr, case.get("expected_groups"), pointers.get(sr.document_id),
                                        csv_rows.get(sr.document_id), schemas.get(sr.document_id, ()))
            elif sr.operation == "schema":
                verified = audit_schema(sr, pointers.get(sr.document_id),
                                        csv_rows.get(sr.document_id), schemas.get(sr.document_id, ()))
            else:
                verified = audit_selection(sr, case.get("expected_selection"), pointers.get(sr.document_id),
                                           csv_rows.get(sr.document_id), schemas.get(sr.document_id, ()))
            if (claim.structured_digests != (sr.result_digest,) or claim.citation_ids or claim.evidence_keys
                    or not display or claim.text != display or result.rendered_answer.count(display) != 1
                    or not verified):
                notes.append("selection_value_or_lineage_mismatch")
                continue
        elif claim.kind == "excerpt":
            scoped = [ev for ev in evidence if ev.requirement_id == claim.requirement_id
                      and f"{ev.document_id}:{ev.evidence_id}" in claim.evidence_keys]
            parts = [p for ev in scoped for p in ev.passages]
            bindings = {p.citation.citation_id: p.citation for p in parts}
            if (tuple(f"{ev.document_id}:{ev.evidence_id}" for ev in scoped) != claim.evidence_keys
                    or not parts or claim.structured_digests or set(claim.citation_ids) != bindings.keys()
                    or any(citations.get(key) != value or compared.get(key) for key, value in bindings.items())):
                notes.append("citation_binding_or_original_mismatch")
                continue
            expected_blocks = [f"Source {p.citation.document_id}, page {p.citation.page}\n{p.text}" for p in parts]
            title, _, body = claim.text.partition("\n")
            matches = list(_HIT.finditer(body))
            if (title != "Verified source excerpts" or [m[2] for m in matches] != expected_blocks
                    or _HIT.sub("", body).strip() or claim.text not in result.rendered_answer):
                notes.append("fabricated_or_altered_excerpt")
                continue
            primary_parts = [p for p in parts if p.role == "primary"] or parts
            claim_sents = {
                (p.citation.document_id, p.citation.page, normalized(sentence))
                for p in primary_parts for sentence in _paragraphs(p.text)
            }
            if excluded_by_req.get(claim.requirement_id, set()) & claim_sents:
                notes.append("swapped_or_wrong_requirement_attribution")
                continue
            found_sentences.update(claim_sents)
            found_by_req.setdefault(claim.requirement_id, set()).update(claim_sents)
        else:
            notes.append("no_independent_answer_oracle_for_claim_kind")
            continue
        proved.append(claim.requirement_id)

    positive = case["answerable"]
    rendered = "\n".join(claim.text for claim in claims)
    gaps = [f"{entry.requirement_id} ({entry.reason or entry.status})" for entry in result.coverage
            if entry.status != "supported"]
    if gaps:
        rendered = "\n".join(filter(None, (rendered, "Requirements with insufficient verified support\n"
                                           + ", ".join(gaps) + ".")))
    permitted = {rendered or "Insufficient verified evidence."}
    if result.status == "unavailable":
        permitted.add(f"Unavailable ({result.reason}).")
    if result.rendered_answer not in permitted:
        notes.append("rendered_answer_contains_unbound_text")
    emitted = bool(claims or result.citations or any(sr.status == "supported" for sr in result.structured_results))
    emitted = emitted or "rendered_answer_contains_unbound_text" in notes
    expected_sentences = {
        (j["document_id"], j["page"], sentence)
        for j in (*case["evidence_judgments"], *case.get("expected_sentences", []))
        if "sentence" in j for sentence in _paragraphs(j["sentence"])
    }
    full_oracle = bool(case.get("expected_scalar") or case.get("expected_selection")
                       or case.get("expected_groups") or expected_sentences)
    relation = case.get("expected_relation")
    relation_proved = relation is None or any(
        (claim.requirement_id in proved and _paragraphs(claim.text)[0].casefold() == relation.casefold() + ".")
        for claim in claims
    )
    req_sentences_ok = all(
        sents <= found_by_req.get(rid, set()) for rid, sents in expected_by_req.items()
    )
    complete = (
        positive and full_oracle and set(proved) == set(expected_ids) and len(proved) == len(expected_ids)
        and expected_sentences <= found_sentences and req_sentences_ok and relation_proved and not notes
        and result.status == "answered" and all(c.status == "supported" for c in result.coverage)
        and len(claims) == len(proved) and bool(claims)
    )
    abstained = (not emitted and result.status in ("insufficient_evidence", "clarification_required")
                 and not notes)
    relevant_partial_ok = all(
        sents <= found_by_req.get(rid, set())
        for rid, sents in expected_by_req.items()
        if rid in proved
    )
    valid_partial = (
        positive
        and bool(proved)
        and not notes
        and relevant_partial_ok
        and (result.status == "partial" or (not full_oracle and result.status == "answered"))
    )
    return {
        "complete_grounded_answer": complete, "correct_abstention": not positive and abstained,
        "valid_partial_answer": valid_partial,
        "false_positive": not positive and emitted, "false_negative": positive and not complete,
        "unscored_answerable": positive and not full_oracle,
        "incorrect_asserted_answer": positive and emitted and not complete and not valid_partial,
        "full_answer_oracle": full_oracle, "emitted_answer_material": emitted,
        "independently_verified_claims": len(proved), "claim_count": len(claims), "errors": notes,
        "citation_audit": {"checked": len(compared), "failed": sum(candidate_failures.values()),
                           "failure_reasons": candidate_failures},
    }


def summarize(rows):
    positives = sum(row["answerable"] for row in rows)
    negatives = len(rows) - positives
    def average_ir(key):
        values = [r[key] for r in rows if r[key] is not None]
        return {"judged_cases": len(values), "metrics": {
            name: round(mean(v[name] for v in values), 6) for name in values[0]
        } if values else None}
    def percentile_of(values, p):
        ordered = sorted(values)
        return round(ordered[min(len(ordered)-1, round((len(ordered)-1)*p))], 3) if ordered else None
    def percentile(p):
        return percentile_of([row["elapsed_ms"] for row in rows], p)
    def ratio(key, n):
        return round(sum(row[key] for row in rows) / n, 6) if n else None
    stages = ("discovery", "embedding", "bm25", "dense", "hydration", "structured", "synthesis", "validation", "delivery")
    stage_latency = {
        stage: {
            "p50": percentile_of([r["stage_latency_ms"][stage] for r in rows if "stage_latency_ms" in r], .50),
            "p95": percentile_of([r["stage_latency_ms"][stage] for r in rows if "stage_latency_ms" in r], .95),
        }
        for stage in stages
    }
    route_counts = {}
    for row in rows:
        for route_name in (row.get("effective_routes") or {}).values():
            route_counts[route_name] = route_counts.get(route_name, 0) + 1
    return {
        "cases": len(rows), "answerable": positives, "unanswerable": negatives,
        "positives_with_full_answer_oracle": sum(row["answerable"] and row["full_answer_oracle"] for row in rows),
        "grounded_answers": sum(r["complete_grounded_answer"] for r in rows),
        "valid_partial_answers": sum(r.get("valid_partial_answer", False) for r in rows),
        "grounded_accuracy": ratio("complete_grounded_answer", positives),
        "complete_oracle_grounded_accuracy": ratio(
            "complete_grounded_answer", sum(row["answerable"] and row["full_answer_oracle"] for row in rows),
        ),
        "abstention_accuracy": ratio("correct_abstention", negatives),
        "false_positives": sum(r["false_positive"] for r in rows),
        "false_negatives": sum(r["false_negative"] for r in rows),
        "unscored_answerable": sum(r.get("unscored_answerable", False) for r in rows),
        "false_positive_rate": ratio("false_positive", negatives),
        "incorrect_asserted_answers": sum(r["incorrect_asserted_answer"] for r in rows),
        "document_ir": average_ir("document_ir"), "evidence_ir": average_ir("evidence_ir"),
        "monotonic_latency_ms": {"p50": percentile(.50), "p95": percentile(.95)},
        "stage_latency_ms": stage_latency,
        "effective_route_counts": route_counts,
        "synthesis_accepted": sum(r["synthesis_accepted"] for r in rows),
        "synthesis_rejected": sum(r["synthesis_rejected"] for r in rows),
        "llm_calls": sum(r.get("synthesis_attempts", 0) for r in rows),
        "llm_simulated_calls": sum(r.get("simulated_llm_calls", 0) for r in rows),
        "llm_input_tokens": sum(r.get("llm_input_tokens", 0) for r in rows),
        "llm_output_tokens": sum(r.get("llm_output_tokens", 0) for r in rows),
        "titan_calls": sum(r.get("titan_calls", 0) for r in rows),
        "titan_input_tokens": sum(r.get("titan_input_tokens", 0) for r in rows),
        "titan_cache_hits": sum(r.get("titan_cache_hits", 0) for r in rows),
        "confirmed_cost_usd": str(sum(Decimal(r.get("confirmed_cost_usd", "0")) for r in rows)),
        "uncertain_cost_usd": str(sum(Decimal(r.get("uncertain_cost_usd", "0")) for r in rows)),
        "simulated_cost_usd": str(sum(Decimal(r.get("simulated_cost_usd", "0")) for r in rows)),
        "foreign_hits": sum(r["foreign_hits"] for r in rows),
    }
