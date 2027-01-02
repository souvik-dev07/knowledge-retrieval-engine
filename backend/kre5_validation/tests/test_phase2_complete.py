"""Comprehensive Phase 2 V3 completion tests: CSV, XLSX, executor, PDF tables, logs, auth, RRF, and embedding hygiene."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import zipfile
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import (
    AggregateSpec,
    CandidateHit,
    ColumnType,
    DerivedMetricSpec,
    EvidenceKind,
    Phase2Pipeline,
    PredicateNode,
    QueryRequirement,
    RequirementStatus,
    StructuredDataError,
    StructuredPlan,
    TrustLevel,
    classify_cell_text,
    detect_and_parse_logs,
    execute_structured_plan,
    ingest_csv_streaming,
    ingest_xlsx_workbook,
    pdf_table_to_dataset,
    reciprocal_rank_fusion,
    resolve_evidence_context,
)


def _write_minimal_xlsx(
    path: Path,
    *,
    sheets: list[tuple[str, list[tuple[str, str, str | None, str | None]]]],
    date1904: bool = False,
    hidden_names: set[str] | None = None,
    shared_strings: list[str] | None = None,
    merges: list[str] | None = None,
    extra_entries: dict[str, bytes] | None = None,
    raw_sheet_override: dict[str, bytes] | None = None,
) -> None:
    """Create a real minimal XLSX zip archive using stdlib zipfile only."""
    hidden = hidden_names or set()
    ss_list = shared_strings or []
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        wb_sheets = "".join(
            f'<sheet name="{name}" sheetId="{i}" state="{"hidden" if name in hidden else "visible"}" r:id="rId{i}"/>'
            for i, (name, _) in enumerate(sheets, start=1)
        )
        wb_pr = '<workbookPr date1904="1"/>' if date1904 else "<workbookPr/>"
        zf.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'{wb_pr}<sheets>{wb_sheets}</sheets></workbook>',
        )
        rels = "".join(
            f'<Relationship Id="rId{i}" Type="worksheet" Target="worksheets/sheet{i}.xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rels}</Relationships>',
        )
        zf.writestr(
            "xl/styles.xml",
            '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<numFmts count="0"/><cellXfs count="2">'
            '<xf numFmtId="0"/><xf numFmtId="14"/></cellXfs></styleSheet>',
        )
        if ss_list:
            si_xml = "".join(f"<si><t>{s}</t></si>" for s in ss_list)
            zf.writestr(
                "xl/sharedStrings.xml",
                f'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="{len(ss_list)}">{si_xml}</sst>',
            )
        for i, (name, cells) in enumerate(sheets, start=1):
            target = f"xl/worksheets/sheet{i}.xml"
            if raw_sheet_override and target in raw_sheet_override:
                zf.writestr(target, raw_sheet_override[target])
                continue
            by_row: dict[int, list[str]] = {}
            for ref, attrs, formula, val in cells:
                rnum = int("".join(ch for ch in ref if ch.isdigit()))
                body = ""
                if formula is not None:
                    body += f"<f>{formula}</f>"
                if val is not None:
                    if 't="inlineStr"' in attrs:
                        body += f"<is><t>{val}</t></is>"
                    else:
                        body += f"<v>{val}</v>"
                by_row.setdefault(rnum, []).append(f'<c r="{ref}" {attrs}>{body}</c>')
            rows_xml = "".join(f'<row r="{r}">{"".join(cl)}</row>' for r, cl in sorted(by_row.items()))
            merge_xml = ""
            if merges and i == 1:
                merge_xml = "<mergeCells>" + "".join(f'<mergeCell ref="{m}"/>' for m in merges) + "</mergeCells>"
            zf.writestr(
                target,
                f'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f'<sheetData>{rows_xml}</sheetData>{merge_xml}</worksheet>',
            )
        if extra_entries:
            for k, v in extra_entries.items():
                zf.writestr(k, v)


class CsvIngestionAndExecutorTests(unittest.TestCase):
    def test_csv_bom_multiline_quotes_leading_zeros_decimal_null_empty_and_malformed(self) -> None:
        raw = (
            "\ufeffid,name,amount,status,recorded_date,notes\r\n"
            '00123,"Alpha, Inc.","$1,234.50",ok,2026-01-15,"line1\nline2"\r\n'
            '00456,"Beta ""Quoted""",$0.00,,2026-02-20,null\r\n'
            '00789,Gamma,NaN,ok,2026-03-01,\r\n'
            "\r\n"
            "00999,MalformedRowOnlyTwoCols\r\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.csv"
            p.write_bytes(raw.encode("utf-8"))
            ds = ingest_csv_streaming(p, workspace_id="ws_csv", delimiter=",")
            self.assertEqual(ds.descriptor.row_count, 3)
            self.assertEqual(ds.descriptor.rejected_row_count, 2)  # blank + row width mismatch
            reasons = [r.reason for r in ds.rejected_rows]
            self.assertIn("blank_row", reasons)
            self.assertTrue(any(r.startswith("row_width_mismatch") for r in reasons))

            # Leading zeros preserved as id_string, Decimal currency preserved, null vs empty distinct.
            self.assertEqual(ds.records[0].values["c001"]["type"], ColumnType.ID_STRING.value)
            self.assertEqual(ds.records[0].values["c001"]["value"], "00123")
            self.assertEqual(ds.records[0].values["c003"]["type"], ColumnType.DECIMAL.value)
            self.assertEqual(ds.records[0].values["c003"]["currency"], "USD")
            self.assertEqual(ds.records[0].values["c003"]["value"], "1234.50")
            self.assertEqual(ds.records[0].values["c006"]["value"], "line1\nline2")
            self.assertEqual(ds.records[1].values["c003"]["value"], "0.00")
            self.assertEqual(ds.records[1].values["c004"]["type"], ColumnType.EMPTY.value)
            self.assertEqual(ds.records[1].values["c006"]["type"], ColumnType.NULL.value)
            self.assertEqual(ds.records[2].values["c003"]["type"], ColumnType.INVALID.value)

    def test_csv_mixed_currencies_and_invalid_encoding_and_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mixed.csv"
            p.write_text("item,price\na,$10.00\nb,\u20ac20.00\n", encoding="utf-8")
            ds = ingest_csv_streaming(p, workspace_id="ws_1", delimiter=",")
            self.assertEqual(ds.descriptor.columns[1].data_type, ColumnType.MIXED)
            # Sum over mixed currencies MUST be rejected.
            res = execute_structured_plan(
                ds,
                StructuredPlan(
                    workspace_id="ws_1", dataset_id=ds.descriptor.dataset_id,
                    sheet_id="s001", source_version="v1",
                    aggregates=(AggregateSpec("total", "sum", "c002"),),
                ),
            )
            self.assertEqual(res.status, "REJECTED_PLAN")
            self.assertIn("mixed_currencies_in_selected_subset", str(res.error))

            bad_enc = Path(tmp) / "bad.csv"
            bad_enc.write_bytes(b"\xff\xfe\x80\x81")
            with self.assertRaises(StructuredDataError):
                ingest_csv_streaming(bad_enc, workspace_id="ws_1")

            # Bounded row cap marks incomplete=True -> executor returns INCOMPLETE_EXECUTION.
            many = Path(tmp) / "many.csv"
            many.write_text("n\n" + "\n".join(str(i) for i in range(20)) + "\n", encoding="utf-8")
            capped = ingest_csv_streaming(many, workspace_id="ws_1", max_rows=5)
            self.assertTrue(capped.descriptor.incomplete)
            inc = execute_structured_plan(
                capped,
                StructuredPlan(
                    workspace_id="ws_1", dataset_id=capped.descriptor.dataset_id,
                    sheet_id="s001", source_version="v1",
                    aggregates=(AggregateSpec("s", "sum", "c001"),),
                ),
            )
            self.assertEqual(inc.status, "INCOMPLETE_EXECUTION")

    def test_executor_predicates_null_logic_groups_ties_delta_ratio_and_pagination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sales.csv"
            p.write_text(
                "region,product,rev,cost\n"
                "east,A,100.25,40.00\n"
                "east,B,100.25,60.00\n"
                "west,A,50.00,50.00\n"
                "west,C,,10.00\n",
                encoding="utf-8",
            )
            ds = ingest_csv_streaming(p, workspace_id="ws_exec", delimiter=",")
            d = ds.descriptor

            # Exact Decimal sum, avg, min, max, count_rows vs count_non_null, and delta/ratio.
            res = execute_structured_plan(
                ds,
                StructuredPlan(
                    workspace_id="ws_exec", dataset_id=d.dataset_id, sheet_id="s001", source_version="v1",
                    aggregates=(
                        AggregateSpec("cnt_all", "count_rows"),
                        AggregateSpec("cnt_rev", "count_non_null", "c003"),
                        AggregateSpec("sum_rev", "sum", "c003"),
                        AggregateSpec("sum_cost", "sum", "c004"),
                        AggregateSpec("min_rev", "min", "c003"),
                        AggregateSpec("max_rev", "max", "c003"),
                    ),
                    derived_metrics=(
                        DerivedMetricSpec("profit", "delta", "sum_rev", "sum_cost"),
                        DerivedMetricSpec("rev_cost_ratio", "ratio", "sum_rev", "sum_cost", scale=4),
                    ),
                ),
            )
            self.assertEqual(res.status, "COMPLETE")
            self.assertEqual(res.aggregates["cnt_all"], 4)
            self.assertEqual(res.aggregates["cnt_rev"], 3)
            self.assertEqual(Decimal(res.aggregates["sum_rev"]), Decimal("250.50"))
            self.assertEqual(Decimal(res.aggregates["profit"]), Decimal("90.50"))
            self.assertEqual(res.aggregates["rev_cost_ratio"], "1.5656")
            self.assertTrue(len(res.selection_digest) == 24)

            # Group by region with deterministic ordering.
            grp = execute_structured_plan(
                ds,
                StructuredPlan(
                    workspace_id="ws_exec", dataset_id=d.dataset_id, sheet_id="s001", source_version="v1",
                    group_by=("c001",),
                    aggregates=(AggregateSpec("s", "sum", "c003"),),
                    sort_by="s",
                    sort_desc=True,
                ),
            )
            self.assertEqual(grp.status, "COMPLETE")
            self.assertEqual(grp.rows[0]["c001"], "east")
            self.assertEqual(Decimal(grp.rows[0]["s"]), Decimal("200.50"))

            # Cardinality overflow -> INCOMPLETE_EXECUTION.
            ovf = execute_structured_plan(
                ds,
                StructuredPlan(
                    workspace_id="ws_exec", dataset_id=d.dataset_id, sheet_id="s001", source_version="v1",
                    group_by=("c002",),
                    aggregates=(AggregateSpec("cnt", "count_rows"),),
                    max_groups=1,
                ),
            )
            self.assertEqual(ovf.status, "INCOMPLETE_EXECUTION")

            # Empty match: count_rows=0, sum=None (never fabricated 0).
            empty_res = execute_structured_plan(
                ds,
                StructuredPlan(
                    workspace_id="ws_exec", dataset_id=d.dataset_id, sheet_id="s001", source_version="v1",
                    predicate=PredicateNode(op="eq", column_id="c001", value="north"),
                    aggregates=(AggregateSpec("cnt", "count_rows"), AggregateSpec("s", "sum", "c003")),
                ),
            )
            self.assertEqual(empty_res.aggregates["cnt"], 0)
            self.assertIsNone(empty_res.aggregates["s"])

            # 3-valued null logic: NOT(rev > 100) must NOT match empty rev row.
            not_res = execute_structured_plan(
                ds,
                StructuredPlan(
                    workspace_id="ws_exec", dataset_id=d.dataset_id, sheet_id="s001", source_version="v1",
                    predicate=PredicateNode(op="not", children=(PredicateNode(op="gt", column_id="c003", value=100),)),
                ),
            )
            self.assertEqual(not_res.matched_rows, 1)  # west/A (50.00) only; west/C empty is UNKNOWN.

            # Zero-denominator ratio yields None + warning (or error when configured).
            z_res = execute_structured_plan(
                ds,
                StructuredPlan(
                    workspace_id="ws_exec", dataset_id=d.dataset_id, sheet_id="s001", source_version="v1",
                    predicate=PredicateNode(op="eq", column_id="c001", value="north"),
                    aggregates=(AggregateSpec("a", "count_rows"), AggregateSpec("b", "count_rows")),
                    derived_metrics=(DerivedMetricSpec("r", "ratio", "a", "b"),),
                ),
            )
            self.assertIsNone(z_res.aggregates["r"])
            self.assertTrue(any("zero_denominator" in w for w in z_res.warnings))

            # Deterministic pagination cursor & tie-breaking (record_id ascending even when sort_desc=True).
            p1 = execute_structured_plan(
                ds,
                StructuredPlan(
                    workspace_id="ws_exec", dataset_id=d.dataset_id, sheet_id="s001", source_version="v1",
                    sort_by="c003", sort_desc=True, limit=2,
                ),
            )
            self.assertEqual(p1.rows[0]["values"]["c002"], "A")  # tie 100.25 -> r2 before r3
            self.assertEqual(p1.rows[1]["values"]["c002"], "B")
            self.assertIsNotNone(p1.next_cursor)
            p2 = execute_structured_plan(
                ds,
                StructuredPlan(
                    workspace_id="ws_exec", dataset_id=d.dataset_id, sheet_id="s001", source_version="v1",
                    sort_by="c003", sort_desc=True, limit=2, cursor=p1.next_cursor,
                ),
            )
            self.assertEqual(len(p2.rows), 2)
            self.assertIsNone(p2.next_cursor)
            self.assertEqual(p2.rows[1]["values"]["c002"], "C")  # null/empty always sorts last

            # Cross-workspace & stale cursor rejected.
            bad_ws = execute_structured_plan(
                ds,
                StructuredPlan(workspace_id="ws_other", dataset_id=d.dataset_id, sheet_id="s001", source_version="v1"),
            )
            self.assertEqual(bad_ws.status, "REJECTED_PLAN")

    def test_real_repo_csv_files_ingest_cleanly(self) -> None:
        mo_csv = ROOT / "data" / "non_pdf_formats" / "MO_Post_2024_25.csv"
        if not mo_csv.is_file():
            self.skipTest("sample CSV missing")
        # MO_Post_2024_25.csv uses CR-only (\r) line endings.
        ds = ingest_csv_streaming(mo_csv, workspace_id="ws_real", delimiter=",")
        self.assertEqual(ds.descriptor.row_count, 4)
        res = execute_structured_plan(
            ds,
            StructuredPlan(
                workspace_id="ws_real", dataset_id=ds.descriptor.dataset_id,
                sheet_id="s001", source_version="v1",
                aggregates=(AggregateSpec("total_sanction", "sum", "c003"),),
            ),
        )
        self.assertEqual(res.status, "COMPLETE")
        self.assertEqual(res.aggregates["total_sanction"], "901")  # 685+105+81+30

        # UTF-8 BOM + 9.1 MB survay.csv streaming check.
        survay = ROOT / "data" / "non_pdf_formats" / "survay.csv"
        if survay.is_file():
            s_ds = ingest_csv_streaming(survay, workspace_id="ws_real", delimiter=",")
            self.assertGreater(s_ds.descriptor.row_count, 40_000)
            self.assertFalse(s_ds.descriptor.incomplete)
            self.assertEqual(s_ds.descriptor.columns[0].original_header, "Year")  # BOM stripped cleanly.


class XlsxSecurityAndSupportTests(unittest.TestCase):
    def test_xlsx_shared_inline_sparse_dates_merges_hidden_and_formulas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "wb.xlsx"
            _write_minimal_xlsx(
                p,
                shared_strings=["Item", "Widget", "Date"],
                sheets=[
                    (
                        "Main",
                        [
                            ("A1", 't="s"', None, "0"),
                            ("B1", 't="inlineStr"', None, "Amount"),
                            ("C1", 't="s"', None, "2"),
                            ("D1", 't="inlineStr"', None, "Cached"),
                            ("E1", 't="inlineStr"', None, "NoCache"),
                            ("A2", 't="s"', None, "1"),
                            ("B2", 't="n"', None, "42.5"),
                            ("C2", 's="1"', None, "44927"),  # 2023-01-01 in 1900 system
                            ("D2", "", "B2*2", "85"),
                            ("E2", "", "B2*3", None),
                        ],
                    ),
                    ("Secret", [("A1", 't="inlineStr"', None, "col"), ("A2", 't="n"', None, "1")]),
                ],
                hidden_names={"Secret"},
                merges=["A1:A1"],
                extra_entries={"xl/vbaProject.bin": b"macro", "xl/externalLinks/externalLink1.xml": b"<ext/>"},
            )
            dsets = ingest_xlsx_workbook(p, workspace_id="ws_x")
            self.assertEqual(len(dsets), 2)
            main_ds, hidden_ds = dsets[0], dsets[1]
            self.assertFalse(main_ds.descriptor.hidden)
            self.assertTrue(hidden_ds.descriptor.hidden)
            self.assertIn("macros_not_executed", main_ds.descriptor.unsupported_features)
            self.assertIn("external_links_present", main_ds.descriptor.unsupported_features)
            self.assertIn("merged_cells_present", main_ds.descriptor.warnings)
            self.assertEqual(main_ds.records[0].values["c003"]["type"], ColumnType.DATE.value)
            self.assertEqual(main_ds.records[0].values["c003"]["value"], "2023-01-01")
            self.assertEqual(main_ds.records[0].values["c004"]["cache_status"], "unverified_cached_value")
            self.assertEqual(main_ds.records[0].values["c004"]["formula"], "B2*2")
            self.assertEqual(main_ds.records[0].values["c005"]["cache_status"], "missing_formula_cache")
            self.assertIsNone(main_ds.records[0].values["c005"]["value"])

            # 1904 date system test.
            p1904 = Path(tmp) / "wb1904.xlsx"
            _write_minimal_xlsx(
                p1904,
                sheets=[("S", [("A1", 't="inlineStr"', None, "D"), ("A2", 's="1"', None, "0")])],
                date1904=True,
            )
            d1904 = ingest_xlsx_workbook(p1904, workspace_id="ws_x")[0]
            self.assertEqual(d1904.records[0].values["c001"]["value"], "1904-01-01")

    def test_xlsx_security_rejections_and_real_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # XXE / DOCTYPE rejected.
            xxe = Path(tmp) / "xxe.xlsx"
            _write_minimal_xlsx(
                xxe,
                sheets=[("S", [])],
                raw_sheet_override={"xl/worksheets/sheet1.xml": b'<!DOCTYPE foo [<!ENTITY xxe "bad">]><worksheet/>'},
            )
            with self.assertRaises(StructuredDataError):
                ingest_xlsx_workbook(xxe, workspace_id="ws_x")

            # Encrypted marker rejected.
            enc = Path(tmp) / "enc.xlsx"
            _write_minimal_xlsx(enc, sheets=[("S", [])], extra_entries={"EncryptionInfo": b"encrypted"})
            with self.assertRaises(StructuredDataError):
                ingest_xlsx_workbook(enc, workspace_id="ws_x")

            # Path traversal entry rejected.
            trav = Path(tmp) / "trav.xlsx"
            with zipfile.ZipFile(trav, "w") as zf:
                zf.writestr("../evil.xml", b"<x/>")
            with self.assertRaises(StructuredDataError):
                ingest_xlsx_workbook(trav, workspace_id="ws_x")

        # Real multi-sheet sample.xlsx.
        sample = ROOT / "data" / "non_pdf_formats" / "sample.xlsx"
        if sample.is_file():
            dsets = ingest_xlsx_workbook(sample, workspace_id="ws_real", header_policy="none")
            self.assertEqual(len(dsets), 10)
            self.assertEqual(dsets[0].records[0].values["c001"]["value"], "Revenue")
            self.assertEqual(dsets[0].records[0].values["c002"]["value"], "100")

        # Real legacy .xls explicitly unsupported.
        legacy = ROOT / "data" / "non_pdf_formats" / "NFHS_5_India_Districts_Factsheet_Data.xls"
        if legacy.is_file():
            with self.assertRaises(StructuredDataError) as ctx:
                ingest_xlsx_workbook(legacy, workspace_id="ws_real")
            self.assertIn("unsupported_excel_format:.xls", str(ctx.exception))


class PdfStructuredLogsRrfAndHygieneTests(unittest.TestCase):
    def test_pdf_verified_table_executes_and_uncertain_rejected(self) -> None:
        audit_root = ROOT / "src" / "output_audit_v2"
        if not audit_root.is_dir():
            self.skipTest("output_audit_v2 missing")
        with tempfile.TemporaryDirectory() as tmp:
            pipe = Phase2Pipeline(Path(tmp))
            pipe.ingest_phase1_dir(audit_root / "1706.03762v7", workspace_id="ws_pdf")
            pipe.ingest_phase1_dir(audit_root / "2412.20875v1", workspace_id="ws_pdf")
            reader = pipe.reader("ws_pdf")

            # Embedding hygiene: ZERO equations, ZERO algorithms, ZERO tables/rows in narrative_dense!
            chunks = reader.get_chunks()
            narr_elig = [c for c in chunks if c.get("embed_slot") == "narrative_dense"]
            self.assertTrue(len(narr_elig) > 0)
            for c in narr_elig:
                self.assertNotIn(c["kind"], {"equation", "algorithm", "table", "table_row"})
                if c["kind"] == "figure":
                    self.assertIn("AI-generated", c["text"])

            # Verified PDF table executes exact MAX over BLEU (dev).
            tables = [r for r in reader.get_regions() if r["kind"] == "table"]
            verified_1706_p9 = next(
                r for r in tables
                if "1706" in r["source_id"] and r["trust_level"] == "verified" and r["locator"]["pdf_page_number"] == 9
            )
            tds = reader.get_table_dataset(verified_1706_p9["evidence_id"])
            bleu_col = next(c.column_id for c in tds.descriptor.columns if "BLEU" in c.original_header)
            agg = execute_structured_plan(
                tds,
                StructuredPlan(
                    workspace_id="ws_pdf", dataset_id=tds.descriptor.dataset_id,
                    sheet_id=tds.descriptor.sheet_id, source_version=tds.descriptor.source_version,
                    aggregates=(AggregateSpec("max_bleu", "max", bleu_col), AggregateSpec("rows", "count_rows")),
                ),
            )
            self.assertEqual(agg.status, "COMPLETE")
            self.assertEqual(agg.aggregates["rows"], 20)
            self.assertEqual(Decimal(agg.aggregates["max_bleu"]), Decimal("26.4"))

            # Uncertain deterministic table MUST be rejected for structured aggregation.
            unc_tbl = next(r for r in tables if r["trust_level"] == "uncertain")
            with self.assertRaises(StructuredDataError):
                reader.get_table_dataset(unc_tbl["evidence_id"])

            # Artifact manifest exists and tracks SHA-256 + authority roles.
            manifest = reader.get_artifact_manifest()
            self.assertEqual(manifest["manifest_version"], "kre-artifact-manifest-v1")
            self.assertEqual(manifest["artifacts"]["regions"]["authority"], "phase3_authoritative")
            self.assertEqual(manifest["artifacts"]["knowledge_map"]["authority"], "phase3_navigation_only")

            # Exact equation tag disambiguation + revocation / stale generation checks.
            eqs_1706 = reader.lookup_exact(equation_tag="1", source_id=verified_1706_p9["source_id"])
            self.assertTrue(len(eqs_1706) >= 1)
            reader.assert_active_and_authorized(source_ids=[verified_1706_p9["source_id"]])
            with self.assertRaises(PermissionError):
                reader.assert_active_and_authorized(source_ids=["nonexistent-src"])
            pipe.delete_document(workspace_id="ws_pdf", source_id=verified_1706_p9["source_id"])
            with self.assertRaises(RuntimeError):
                reader.assert_active_and_authorized()

    def test_log_profiles_jsonl_stacktrace_and_malformed(self) -> None:
        lines = [
            "2026-12-29T10:00:00Z ERROR [api] request failed\n",
            "Traceback (most recent call last):\n",
            '  File "app.py", line 12, in run\n',
            "Dec 29 10:00:01 sshd[1234]: Accepted publickey for user\n",
            '{"timestamp":"2026-12-29T10:00:02+05:30","level":"INFO","service":"worker","msg":"done"}\n',
            "not a valid structured log line at all\n",
        ]
        res = detect_and_parse_logs(lines)
        self.assertEqual(res.parsed_count, 3)
        self.assertEqual(res.unparsed_count, 1)
        self.assertEqual(res.events[0].line_start, 1)
        self.assertEqual(res.events[0].line_end, 3)  # multiline stacktrace preserved
        self.assertEqual(res.events[1].service, "sshd")
        self.assertEqual(res.events[2].profile, "jsonl")
        self.assertFalse(res.events[3].parsed)

    def test_graph_fanout_edge_ceiling_and_rrf_disagreement_and_multireq(self) -> None:
        seed = {"chunk_id": "s", "workspace_id": "ws", "source_id": "d", "source_version": "v1", "text": "seed", "token_estimate": 10, "trust_level": "verified"}
        lookup = {"s": seed}
        edges = []
        for i in range(20):
            cid = f"n{i}"
            lookup[cid] = {"chunk_id": cid, "workspace_id": "ws", "source_id": "d", "source_version": "v1", "text": cid, "token_estimate": 10, "trust_level": "verified"}
            edges.append({"workspace_id": "ws", "link_type": "requires", "src_chunk_id": "s", "dst_chunk_id": cid, "verified": True, "reason": "fanout"})
        res = resolve_evidence_context(
            workspace_id="ws", seed_chunk_ids=["s"], edges=edges, chunk_lookup=lookup,
            max_hops=1, max_nodes=8, max_fanout=3, max_examined_edges=5,
        )
        self.assertTrue(res.truncated)
        self.assertLessEqual(res.examined_edges, 5)
        self.assertTrue(len(res.unresolved_dependency_ids) > 0)

        # RRF fuses complementary / disagreeing BM25 and dense lists without raw score mixing.
        bm25_list = [
            CandidateHit("c1", "d1", "v1", "bm25", 1, 14.5, "verified"),
            CandidateHit("c2", "d1", "v1", "bm25", 2, 11.2, "verified"),
        ]
        dense_list = [
            CandidateHit("c3", "d2", "v1", "dense", 1, 0.89, "verified"),
            CandidateHit("c1", "d1", "v1", "dense", 2, 0.72, "verified"),
        ]
        fused = reciprocal_rank_fusion([bm25_list, dense_list], top_k=3)
        self.assertEqual(fused[0].chunk_id, "c1")
        self.assertEqual(fused[0].contributing_retrievers, ("bm25", "dense"))

        # Multi-requirement contract tracks missing vs supported independently.
        r1 = QueryRequirement("R1", "Transformer", "architecture", "explain", status=RequirementStatus.SUPPORTED, supporting_evidence_ids=("ev_1",))
        r2 = QueryRequirement("R2", "MoD", "complexity", "explain", status=RequirementStatus.MISSING)
        self.assertEqual([r.requirement_id for r in (r1, r2) if r.status is not RequirementStatus.SUPPORTED], ["R2"])

    def test_source_ids_isolation_for_json_vectors_and_graph_and_xlsx_pipeline(self) -> None:
        from decimal import Decimal
        from src.kre_core.phase2 import JsonVectorStore, default_titan_v2_spec, normalize_phase1_dir
        from src.kre_core.phase2.contracts import EvidenceChunk, EvidenceKind, SourceLocator, TrustLevel

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            spec = default_titan_v2_spec()
            store = JsonVectorStore(tdir)
            vec = tuple([1.0] + [0.0] * (spec.dimension - 1))
            c1 = EvidenceChunk(
                chunk_id="c1", workspace_id="ws", source_id="src_a", source_version="v1", content_hash="h1",
                chunk_index=0, kind=EvidenceKind.NARRATIVE, text="alpha", text_hash="th1", token_estimate=1,
                heading_path=(), source_evidence_ids=("e1",), locator=SourceLocator(kind="pdf_region", pdf_page_number=1),
                trust_level=TrustLevel.VERIFIED, trust_reasons=(), embed_slot=spec.slot,
            )
            c2 = EvidenceChunk(
                chunk_id="c2", workspace_id="ws", source_id="src_b", source_version="v1", content_hash="h2",
                chunk_index=0, kind=EvidenceKind.NARRATIVE, text="beta", text_hash="th2", token_estimate=1,
                heading_path=(), source_evidence_ids=("e2",), locator=SourceLocator(kind="pdf_region", pdf_page_number=1),
                trust_level=TrustLevel.VERIFIED, trust_reasons=(), embed_slot=spec.slot,
            )
            store.upsert_vectors(workspace_id="ws", generation="g1", spec=spec, chunks=[c1, c2], vectors={"c1": vec, "c2": vec})
            self.assertEqual([h.source_id for h in store.search(workspace_id="ws", generation="g1", spec=spec, query_vector=vec, source_ids=["src_a"])], ["src_a"])
            self.assertEqual(store.search(workspace_id="ws", generation="g1", spec=spec, query_vector=vec, source_ids=[]), [])

            lookup = {c.chunk_id: c.to_dict() for c in (c1, c2)}
            edge = {"workspace_id": "ws", "link_type": "requires", "src_chunk_id": "c1", "dst_chunk_id": "c2", "verified": True, "reason": "cross"}
            res = resolve_evidence_context(workspace_id="ws", seed_chunk_ids=["c1", "c2"], edges=[edge], chunk_lookup=lookup, source_ids=["src_a"])
            self.assertEqual([c["source_id"] for c in res.ordered_chunks], ["src_a"])
            self.assertIn("c2", res.missing_ids)

            # End-to-end populated multi-row XLSX through normalize -> Phase2Pipeline -> KM -> Reader -> Executor
            xlsx = tdir / "rev.xlsx"
            with zipfile.ZipFile(xlsx, "w") as zf:
                zf.writestr(
                    "xl/workbook.xml",
                    '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                    '<sheets><sheet name="Sales" sheetId="1" r:id="rId1"/></sheets></workbook>',
                )
                zf.writestr(
                    "xl/_rels/workbook.xml.rels",
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
                )
                zf.writestr(
                    "xl/worksheets/sheet1.xml",
                    '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
                    '<row r="1"><c r="A1" t="inlineStr"><is><t>Region</t></is></c><c r="B1" t="inlineStr"><is><t>Amount</t></is></c></row>'
                    '<row r="2"><c r="A2" t="inlineStr"><is><t>North</t></is></c><c r="B2" t="n"><v>120.50</v></c></row>'
                    '<row r="3"><c r="A3" t="inlineStr"><is><t>South</t></is></c><c r="B3" t="n"><v>79.50</v></c></row>'
                    '</sheetData></worksheet>',
                )
            sheets = ingest_xlsx_workbook(xlsx, workspace_id="ws", source_id="rev-xlsx")
            ds = sheets[0]
            env_dir = tdir / "p1_xlsx"
            env_dir.mkdir()
            (env_dir / "dataset.json").write_text(json.dumps({
                "sheets": [{
                    "sheet_id": ds.descriptor.sheet_id, "sheet_name": ds.descriptor.sheet_name,
                    "status": "available", "row_count": ds.descriptor.row_count,
                    "column_count": len(ds.descriptor.columns),
                    "columns": [{"column_id": c.column_id, "label": c.original_header, "observed_types": list(c.observed_types), "data_type": str(c.data_type)} for c in ds.descriptor.columns],
                }]
            }), encoding="utf-8")
            (env_dir / "evidence.json").write_text(json.dumps({
                "workspace_id": "ws", "source_id": "rev-xlsx", "source_version": ds.descriptor.source_version,
                "content_hash": ds.descriptor.content_hash, "source_format": "xlsx", "quality_status": "complete",
                "artifacts": {"dataset_json": str(env_dir / "dataset.json")},
            }), encoding="utf-8")
            pipe = Phase2Pipeline(tdir / "p2")
            pipe.ingest_document(normalize_phase1_dir(env_dir, workspace_id="ws"))
            reader = pipe.reader("ws")
            self.assertEqual(len(reader.get_knowledge_map()["schemas"]), 1)
            self.assertEqual(reader.search_bm25("Sales", top_k=3)[0].source_id, "rev-xlsx")
            amt_col = next(c.column_id for c in ds.descriptor.columns if c.original_header == "Amount")
            ex = execute_structured_plan(ds, StructuredPlan(
                workspace_id="ws", dataset_id=ds.descriptor.dataset_id, sheet_id=ds.descriptor.sheet_id,
                source_version=ds.descriptor.source_version,
                aggregates=(AggregateSpec(alias="total", fn="sum", column_id=amt_col), AggregateSpec(alias="mean", fn="avg", column_id=amt_col)),
            ))
            self.assertEqual(ex.status, "COMPLETE")
            self.assertEqual(Decimal(str(ex.aggregates["total"])), Decimal("200.00"))
            self.assertEqual(Decimal(str(ex.aggregates["mean"])), Decimal("100.00"))

    def test_candidate_preservation_slot_aware_fusion_policy_and_crash_recovery(self) -> None:
        from src.kre_core.phase2 import (
            RetrievalStrategyPolicy,
            assemble_primary_with_context,
            evidence_type_aware_fusion,
        )

        # Default policy disables universal equal-weight RRF and preserves BM25 baseline.
        pol = RetrievalStrategyPolicy()
        self.assertEqual(pol.default_baseline, "bm25")
        self.assertFalse(pol.universal_equal_weight_rrf)
        self.assertFalse(pol.dense_retrieval_enabled)
        self.assertTrue(pol.knowledge_map_enabled)
        self.assertTrue(pol.graph_resolution_enabled)
        self.assertTrue(pol.typed_evidence_enabled)

        # Candidate assembly never evicts primary rank #7 when dependencies exist.
        primary = [{"chunk_id": f"p{i}", "source_id": "s1"} for i in range(1, 11)]
        deps = [{"chunk_id": f"d{i}", "source_id": "s1"} for i in range(1, 7)] + [{"chunk_id": "p2", "source_id": "s1"}]
        asm = assemble_primary_with_context(primary, deps, max_primary=10, max_dependencies=4)
        self.assertEqual(asm.dropped_primary_count, 0)
        self.assertEqual([c["chunk_id"] for c in asm.primary_ranked], [f"p{i}" for i in range(1, 11)])
        self.assertEqual([c["chunk_id"] for c in asm.dependency_context], ["d1", "d2", "d3", "d4"])

        # Evidence-type-aware fusion preserves BM25 #1 table row outside dense_eligible_ids.
        bm25_hits = [
            CandidateHit("tbl_row", "s1", "v1", "bm25", 1, 9.0, "verified"),
            CandidateHit("nar_1", "s1", "v1", "bm25", 2, 7.0, "verified"),
            CandidateHit("nar_2", "s1", "v1", "bm25", 3, 6.0, "verified"),
        ]
        dense_hits = [
            CandidateHit("nar_2", "s1", "v1", "dense", 1, 0.91, "verified"),
            CandidateHit("nar_1", "s1", "v1", "dense", 2, 0.85, "verified"),
        ]
        fused = evidence_type_aware_fusion(
            bm25_hits, dense_hits, dense_eligible_ids={"nar_1", "nar_2"}, k=60, top_k=3
        )
        self.assertEqual(fused[0].chunk_id, "tbl_row")
        self.assertEqual(fused[0].contributing_retrievers, ("bm25",))
        self.assertEqual(fused[1].chunk_id, "nar_2")
        self.assertEqual(fused[1].contributing_retrievers, ("bm25", "dense"))

        # Crash recovery cleans orphaned staged dirs without changing active_commit.json.
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            pipe = Phase2Pipeline(pdir)
            doc_dir = pdir / "d"
            doc_dir.mkdir()
            (doc_dir / "evidence.json").write_text(json.dumps({
                "workspace_id": "ws_cr", "source_id": "doc_cr", "source_version": "v1",
                "content_hash": "hash_cr", "source_format": "txt", "quality_status": "complete",
                "blocks": [{"line_number": 1, "content": "atomic commit check"}],
                "artifacts": {},
            }), encoding="utf-8")
            from src.kre_core.phase2 import normalize_phase1_dir
            pipe.ingest_document(normalize_phase1_dir(doc_dir, workspace_id="ws_cr"))
            before = pipe.commit_store.get_active("ws_cr")
            assert before is not None
            orphan = pdir / "workspaces" / "ws_cr" / "generations" / "gen_orphan_tmp"
            orphan.mkdir(parents=True)
            (orphan / "partial.json").write_text("{", encoding="utf-8")
            cleaned = pipe.commit_store.recover_orphans("ws_cr")
            after = pipe.commit_store.get_active("ws_cr")
            self.assertEqual(cleaned, 1)
            self.assertFalse(orphan.exists())
            self.assertIsNotNone(after)
            assert after is not None
            self.assertEqual(before.generation, after.generation)

    def test_phase2_closure_audit_grouped_provenance_reader_policy_and_interrupted_writes(self) -> None:
        from unittest import mock
        from src.kre_core.phase2 import normalize_phase1_dir, default_titan_v2_spec
        from src.kre_core.phase2.bm25 import BM25Hit
        from src.kre_core.phase2.contracts import TrustLevel
        from src.kre_core.phase2.local_store import atomic_write_json
        from src.kre_core.phase2.phase3_contract import RetrievalStrategyPolicy
        from src.kre_core.phase2.vector_store import VectorHit

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)

            # 1. Grouped aggregate provenance: count_rows, count_non_null, null_counts, units, selection_digest, record_locators.
            csv_p = tdir / "grp.csv"
            csv_p.write_text(
                "Dept,Amount (USD)\n"
                "Eng,100.00\n"
                "Eng,\n"
                "Eng,null\n"
                "Ops,50.00\n",
                encoding="utf-8",
            )
            ds = ingest_csv_streaming(csv_p, workspace_id="ws_g", source_id="grp-csv")
            plan = StructuredPlan(
                workspace_id="ws_g",
                dataset_id=ds.descriptor.dataset_id,
                sheet_id=ds.descriptor.sheet_id,
                source_version=ds.descriptor.source_version,
                group_by=("c001",),
                aggregates=(
                    AggregateSpec(alias="rows", fn="count_rows"),
                    AggregateSpec(alias="non_null_amt", fn="count_non_null", column_id="c002"),
                    AggregateSpec(alias="sum_amt", fn="sum", column_id="c002"),
                ),
                sort_by="rows",
                sort_desc=True,
            )
            r1 = execute_structured_plan(ds, plan)
            r2 = execute_structured_plan(ds, plan)
            self.assertEqual(r1.status, "COMPLETE")
            self.assertEqual(r1.rows[0]["c001"], "Eng")
            self.assertEqual(r1.rows[0]["rows"], 3)
            self.assertEqual(r1.rows[0]["non_null_amt"], 1)
            self.assertEqual(r1.null_counts, {"c002": 2})
            self.assertEqual(r1.units["rows"], "rows")
            self.assertEqual(r1.units["sum_amt"], "USD")
            self.assertEqual(r1.selection_digest, r2.selection_digest)
            self.assertEqual(len(r1.record_locators), 4)
            self.assertEqual(r1.record_locators, r2.record_locators)

            # 2. Interrupted atomic_write_json leaves original file untouched and no .tmp leftover.
            target_json = tdir / "state.json"
            atomic_write_json(target_json, {"v": 1}, indent=2)
            with mock.patch("src.kre_core.phase2.local_store.os.replace", side_effect=OSError("simulated_power_loss")):
                with self.assertRaises(OSError):
                    atomic_write_json(target_json, {"v": 2}, indent=2)
            self.assertEqual(json.loads(target_json.read_text(encoding="utf-8")), {"v": 1})
            self.assertEqual(list(tdir.glob("*.tmp")), [])

            # 3. Production reader policy, fusion guard, candidate preservation, mid-publish crash, and stale reader.
            p2dir = tdir / "p2"
            pipe = Phase2Pipeline(p2dir)
            d1 = tdir / "d1"
            d1.mkdir()
            (d1 / "evidence.json").write_text(json.dumps({
                "workspace_id": "ws_p", "source_id": "doc_1", "source_version": "v1",
                "content_hash": "h_1", "source_format": "txt", "quality_status": "complete",
                "blocks": [{"line_number": 1, "content": "transformer attention baseline evidence"}],
                "artifacts": {},
            }), encoding="utf-8")
            res1 = pipe.ingest_document(normalize_phase1_dir(d1, workspace_id="ws_p"))
            reader1 = pipe.reader("ws_p")

            pol = reader1.retrieval_policy()
            self.assertEqual(pol.default_baseline, "bm25")
            self.assertFalse(pol.universal_equal_weight_rrf)
            self.assertFalse(pol.evidence_type_aware_fusion_enabled)

            spec = default_titan_v2_spec()
            c1 = reader1.get_chunks()[0]
            bh = [BM25Hit(c1["chunk_id"], "ws_p", "doc_1", "v1", res1.generation, 1.5, TrustLevel.VERIFIED, "")]
            dh = [VectorHit("other_chunk", "ws_p", "doc_1", "v1", res1.generation, spec.slot, 0.99, TrustLevel.VERIFIED)]
            # Default policy ignores dense/equal-weight RRF and keeps BM25 baseline intact.
            default_fused = reader1.fuse_bm25_and_dense(bh, dh, spec=spec)
            self.assertEqual([h.chunk_id for h in default_fused], [c1["chunk_id"]])
            self.assertEqual(default_fused[0].contributing_retrievers, ("bm25",))
            # Opt-in slot-aware policy fuses cleanly without losing non-dense BM25 #1 hit.
            opt_pol = RetrievalStrategyPolicy(evidence_type_aware_fusion_enabled=True)
            slot_fused = reader1.fuse_bm25_and_dense(bh, dh, spec=spec, policy=opt_pol)
            self.assertEqual(slot_fused[0].chunk_id, c1["chunk_id"])

            asm, _ = reader1.resolve_context_preserved([c1])
            self.assertEqual(asm.dropped_primary_count, 0)
            self.assertEqual([c["chunk_id"] for c in asm.primary_ranked], [c1["chunk_id"]])

            # Simulate crash right before commit_pointer flip on doc_2.
            d2 = tdir / "d2"
            d2.mkdir()
            (d2 / "evidence.json").write_text(json.dumps({
                "workspace_id": "ws_p", "source_id": "doc_2", "source_version": "v1",
                "content_hash": "h_2", "source_format": "txt", "quality_status": "complete",
                "blocks": [{"line_number": 1, "content": "second document should roll back"}],
                "artifacts": {},
            }), encoding="utf-8")
            doc2 = normalize_phase1_dir(d2, workspace_id="ws_p")
            with mock.patch.object(pipe.commit_store, "commit_pointer", side_effect=RuntimeError("crash_before_flip")):
                with self.assertRaises(RuntimeError):
                    pipe.ingest_document(doc2)
            active_after_crash = pipe.commit_store.get_active("ws_p")
            assert active_after_crash is not None
            self.assertEqual(active_after_crash.generation, res1.generation)
            self.assertEqual(list(active_after_crash.source_ids), ["doc_1"])
            self.assertEqual(len(reader1.get_chunks()), 1)
            gens_after_crash = [p.name for p in (p2dir / "workspaces" / "ws_p" / "generations").iterdir() if p.is_dir()]
            self.assertEqual(gens_after_crash, [res1.generation])

            # Commit doc_2 cleanly and confirm old reader1 fails closed as stale.
            res2 = pipe.ingest_document(doc2)
            self.assertNotEqual(res2.generation, res1.generation)
            with self.assertRaises(RuntimeError):
                reader1.assert_active_and_authorized()
            reader2 = pipe.reader("ws_p")
            self.assertEqual(sorted(s["source_id"] for s in reader2.list_sources()), ["doc_1", "doc_2"])


if __name__ == "__main__":
    unittest.main()
