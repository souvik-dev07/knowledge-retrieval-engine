"""Offline acceptance tests for Phase 3 Slice 2 (test-first)."""

from __future__ import annotations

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
    Phase2Pipeline,
    ingest_csv_streaming,
    ingest_xlsx_workbook,
    normalize_phase1_dir,
)
from src.kre_core.phase3 import (
    LLMPlannerProposal,
    Phase3Slice2Engine,
    PlannerBudget,
    QueryOutcomeStatus,
    RegisteredDatasetEntry,
    Slice2QueryRequest,
    StageName,
    StageStatus,
    decompose_query,
    validate_planner_proposal,
)


def _write_txt(base: Path, ws: str, sid: str, chash: str, lines: list[str]) -> Path:
    d = base / sid
    d.mkdir(parents=True, exist_ok=True)
    (d / "evidence.json").write_text(
        json.dumps(
            {
                "workspace_id": ws,
                "source_id": sid,
                "source_version": "v1",
                "content_hash": chash,
                "source_format": "txt",
                "quality_status": "complete",
                "blocks": [{"line_number": i + 1, "content": ln} for i, ln in enumerate(lines)],
                "artifacts": {},
            }
        ),
        encoding="utf-8",
    )
    return d


def _register_tabular_doc(pipe: Phase2Pipeline, tdir: Path, ws: str, ds, fmt: str) -> RegisteredDatasetEntry:
    env_dir = tdir / f"env_{ds.descriptor.source_id}_{ds.descriptor.sheet_id}"
    env_dir.mkdir(parents=True, exist_ok=True)
    ds_json = env_dir / "dataset.json"
    ds_json.write_text(
        json.dumps(
            {
                "sheets": [
                    {
                        "sheet_id": ds.descriptor.sheet_id,
                        "sheet_name": ds.descriptor.sheet_name,
                        "status": "available",
                        "row_count": ds.descriptor.row_count,
                        "column_count": len(ds.descriptor.columns),
                        "columns": [
                            {
                                "column_id": c.column_id,
                                "label": c.original_header,
                                "observed_types": list(c.observed_types),
                                "data_type": str(c.data_type),
                                "unit": c.unit,
                                "currency": c.currency,
                            }
                            for c in ds.descriptor.columns
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (env_dir / "evidence.json").write_text(
        json.dumps(
            {
                "workspace_id": ws,
                "source_id": ds.descriptor.source_id,
                "source_version": ds.descriptor.source_version,
                "content_hash": ds.descriptor.content_hash,
                "source_format": fmt,
                "quality_status": "complete",
                "artifacts": {"dataset_json": str(ds_json)},
            }
        ),
        encoding="utf-8",
    )
    pipe.ingest_document(normalize_phase1_dir(env_dir, workspace_id=ws))
    return RegisteredDatasetEntry(
        workspace_id=ws,
        source_id=ds.descriptor.source_id,
        source_version=ds.descriptor.source_version,
        source_format=fmt,
        dataset=ds,
    )


class Phase3Slice2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.v3_dir = ROOT / "src" / "output" / "phase2_v3"
        cls.v3_pipe = Phase2Pipeline(cls.v3_dir, qdrant_status="ready")
        cls.ws = "workspace_001"
        cls.src_attn = "1706.03762v7-ed5cbe31302b"
        cls.src_mod = "2412.20875v1-97634ffc39d3"

    def test_comparison_decomposition_and_missing_operand(self) -> None:
        reader = self.v3_pipe.reader(self.ws)
        res = decompose_query(
            "Compare original Transformer attention with Mixture-of-Depths routing, including their computational complexity",
            workspace_id=self.ws,
            pinned_generation=reader.snapshot.generation,  # type: ignore[union-attr]
            available_sources=reader.list_sources(),
            km=reader.get_knowledge_map(),
        )
        self.assertTrue(res.is_comparison)
        self.assertGreaterEqual(len(res.planned_requirements), 4)
        targets = [pr.requirement.target.lower() for pr in res.planned_requirements]
        self.assertTrue(any("transformer" in t and "attention" in t for t in targets))
        self.assertTrue(any("mixture-of-depths" in t and "routing" in t for t in targets))
        self.assertTrue(any("transformer" in t and "complexity" in t for t in targets))
        self.assertTrue(any("mixture-of-depths" in t and "complexity" in t for t in targets))

        # Missing comparison operand must NOT silently fabricate the missing side.
        miss = decompose_query(
            "Compare Transformer attention with",
            workspace_id=self.ws,
            pinned_generation=reader.snapshot.generation,  # type: ignore[union-attr]
            available_sources=reader.list_sources(),
            km=reader.get_knowledge_map(),
        )
        self.assertTrue(miss.incomplete_parse)
        self.assertTrue(len(miss.missing_operands) >= 1)

    def test_unseen_private_docs_csv_xlsx_filter_group_agg_nulls_mixed_units_and_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ws = "ws_priv_x9"
            pipe = Phase2Pipeline(tdir / "store")

            # Meaningless private filenames!
            csv_p = tdir / "z9x_q4.csv"
            csv_p.write_text(
                "unit_code,amount (USD),mixed_fee\n"
                "north,100.50,$10\n"
                "north,49.50,\u20ac20\n"
                "north,,\n"
                "south,25.00,$5\n",
                encoding="utf-8",
            )
            csv_ds = ingest_csv_streaming(csv_p, workspace_id=ws, source_id="blob_77a1")
            reg_csv = _register_tabular_doc(pipe, tdir, ws, csv_ds, "csv")

            # Populated XLSX with meaningless name.
            xlsx_p = tdir / "m8k2.xlsx"
            with zipfile.ZipFile(xlsx_p, "w") as zf:
                zf.writestr(
                    "xl/workbook.xml",
                    '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                    '<sheets><sheet name="Ledger" sheetId="1" r:id="rId1"/></sheets></workbook>',
                )
                zf.writestr(
                    "xl/_rels/workbook.xml.rels",
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
                )
                zf.writestr(
                    "xl/worksheets/sheet1.xml",
                    '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
                    '<row r="1"><c r="A1" t="inlineStr"><is><t>team</t></is></c><c r="B1" t="inlineStr"><is><t>cost</t></is></c></row>'
                    '<row r="2"><c r="A2" t="inlineStr"><is><t>core</t></is></c><c r="B2" t="n"><v>80.00</v></c></row>'
                    '<row r="3"><c r="A3" t="inlineStr"><is><t>edge</t></is></c><c r="B3" t="n"><v>20.00</v></c></row>'
                    '</sheetData></worksheet>',
                )
            x_ds = ingest_xlsx_workbook(xlsx_p, workspace_id=ws, source_id="blob_99b2")[0]
            reg_xlsx = _register_tabular_doc(pipe, tdir, ws, x_ds, "xlsx")

            # TXT log file (must route to txt_log capability, NOT assume narrative prose!).
            log_dir = _write_txt(
                tdir,
                ws,
                "srv_001.log",
                "h_log_1",
                [
                    "2026-12-29T10:00:00Z INFO [ingest] started job 42",
                    "2026-12-29T10:00:01Z ERROR [ingest] timeout waiting for upstream",
                    "  at worker.py:19",
                ],
            )
            pipe.ingest_document(normalize_phase1_dir(log_dir, workspace_id=ws))

            eng = Phase3Slice2Engine(pipe.reader, registered_datasets=(reg_csv, reg_xlsx))

            # 1. Filtered CSV sum with null handling verified against exact Decimal.
            r_csv = eng.execute(
                Slice2QueryRequest(
                    workspace_id=ws,
                    query="What is the sum of amount where unit_code = north",
                    explicit_source_ids=("blob_77a1",),
                )
            )
            self.assertEqual(r_csv.status, QueryOutcomeStatus.RESOLVED)
            self.assertEqual(r_csv.provider_calls, 0)
            sr = r_csv.requirement_results[0].structured_result
            assert sr is not None
            self.assertEqual(sr.status, "COMPLETE")
            self.assertEqual(Decimal(str(sr.aggregates["metric"])), Decimal("150.00"))
            self.assertEqual(sr.null_counts, {"c002": 1})
            self.assertEqual(sr.units["metric"], "USD")

            # 2. Grouped CSV count by unit_code.
            r_grp = eng.execute(
                Slice2QueryRequest(
                    workspace_id=ws,
                    query="count rows grouped by unit_code",
                    explicit_source_ids=("blob_77a1",),
                )
            )
            self.assertEqual(r_grp.status, QueryOutcomeStatus.RESOLVED)
            gsr = r_grp.requirement_results[0].structured_result
            assert gsr is not None
            row_map = {row["c001"]: row["metric"] for row in gsr.rows}
            self.assertEqual(row_map, {"north": 3, "south": 1})
            self.assertTrue(len(gsr.record_locators) >= 2)

            # 3. Mixed currency/unit column sum MUST be rejected (not silently summed!).
            r_mix = eng.execute(
                Slice2QueryRequest(
                    workspace_id=ws,
                    query="sum of mixed_fee",
                    explicit_source_ids=("blob_77a1",),
                )
            )
            self.assertNotEqual(r_mix.status, QueryOutcomeStatus.RESOLVED)
            msr = r_mix.requirement_results[0].structured_result
            assert msr is not None
            self.assertEqual(msr.status, "REJECTED_PLAN")

            # 4. Empty filter result returns EMPTY (never fabricated 0 sum).
            r_emp = eng.execute(
                Slice2QueryRequest(
                    workspace_id=ws,
                    query="sum of amount where unit_code = nonexistent",
                    explicit_source_ids=("blob_77a1",),
                )
            )
            esr = r_emp.requirement_results[0].structured_result
            assert esr is not None
            self.assertEqual(esr.status, "EMPTY")
            self.assertIsNone(esr.aggregates["metric"])

            # 5. XLSX aggregate routed via actual metadata ("cost" column on unseen sheet "Ledger").
            r_x = eng.execute(
                Slice2QueryRequest(
                    workspace_id=ws,
                    query="total cost in Ledger",
                    explicit_source_ids=("blob_99b2",),
                )
            )
            self.assertEqual(r_x.status, QueryOutcomeStatus.RESOLVED)
            xsr = r_x.requirement_results[0].structured_result
            assert xsr is not None
            self.assertEqual(Decimal(str(xsr.aggregates["metric"])), Decimal("100.00"))

            # 6. Cross-dataset join must explicitly return unsupported (never invent arbitrary join).
            r_join = eng.execute(
                Slice2QueryRequest(workspace_id=ws, query="join blob_77a1 and blob_99b2 on unit_code")
            )
            self.assertEqual(r_join.requirement_results[0].status, "unsupported")

            # 7. TXT log source routes to txt_log capability preserving raw line locators.
            r_log = eng.execute(
                Slice2QueryRequest(
                    workspace_id=ws,
                    query="ERROR timeout upstream",
                    explicit_source_ids=("srv_001.log",),
                )
            )
            self.assertEqual(r_log.route_decisions[0].capability, "txt_log")
            self.assertEqual(r_log.status, QueryOutcomeStatus.RESOLVED)
            self.assertTrue(any(ev.citation.locator["line_start"] == 2 for ev in r_log.requirement_results[0].evidence))

            # 8. Unauthorized dataset from another workspace cannot be executed.
            foreign_ds = ingest_csv_streaming(csv_p, workspace_id="other_ws", source_id="foreign_tbl")
            foreign_eng = Phase3Slice2Engine(
                pipe.reader,
                registered_datasets=(RegisteredDatasetEntry("other_ws", "foreign_tbl", "v1", "csv", foreign_ds),),
            )
            r_unauth = foreign_eng.execute(
                Slice2QueryRequest(workspace_id=ws, query="sum of amount", explicit_source_ids=("foreign_tbl",))
            )
            self.assertEqual(r_unauth.status, QueryOutcomeStatus.UNAUTHORIZED)

    def test_ambiguous_columns_sheets_verified_pdf_table_and_planner_validator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ws = "ws_amb2"
            pipe = Phase2Pipeline(tdir / "store")
            c1 = tdir / "a.csv"
            c1.write_text("value\n10\n", encoding="utf-8")
            c2 = tdir / "b.csv"
            c2.write_text("value\n20\n", encoding="utf-8")
            d1 = ingest_csv_streaming(c1, workspace_id=ws, source_id="ds_a")
            d2 = ingest_csv_streaming(c2, workspace_id=ws, source_id="ds_b")
            ra = _register_tabular_doc(pipe, tdir, ws, d1, "csv")
            rb = _register_tabular_doc(pipe, tdir, ws, d2, "csv")

            # Ambiguous column across two authorized datasets -> AMBIGUOUS (never guesses!).
            eng = Phase3Slice2Engine(pipe.reader, registered_datasets=(ra, rb))
            r_amb = eng.execute(Slice2QueryRequest(workspace_id=ws, query="sum of value"))
            self.assertEqual(r_amb.status, QueryOutcomeStatus.AMBIGUOUS)
            self.assertEqual(len(r_amb.route_decisions[0].ambiguity_candidates), 2)

            # Unsupported format (.xls / parquet / sql) -> explicit unsupported status.
            r_unsup = eng.execute(Slice2QueryRequest(workspace_id=ws, query="sum revenue from legacy.xls"))
            self.assertEqual(r_unsup.route_decisions[0].status, "unsupported")
            self.assertEqual(r_unsup.status, QueryOutcomeStatus.ERROR)

            # Stale registered dataset source_version MUST fail closed (never execute v1 against active v2).
            c_sv = tdir / "sv.csv"
            c_sv.write_text("k,amt\na,5\n", encoding="utf-8")
            ds_v1 = ingest_csv_streaming(c_sv, workspace_id=ws, source_id="ds_sv", source_version="v1")
            ev_sv = tdir / "env_sv"
            ev_sv.mkdir()
            (ev_sv / "dataset.json").write_text(json.dumps({
                "sheets": [{
                    "sheet_id": ds_v1.descriptor.sheet_id, "sheet_name": ds_v1.descriptor.sheet_name,
                    "status": "available", "row_count": 1, "column_count": 2,
                    "columns": [
                        {"column_id": "c001", "label": "k", "observed_types": ["string"], "data_type": "string"},
                        {"column_id": "c002", "label": "amt", "observed_types": ["int"], "data_type": "int"},
                    ],
                }]
            }), encoding="utf-8")
            (ev_sv / "evidence.json").write_text(json.dumps({
                "workspace_id": ws, "source_id": "ds_sv", "source_version": "v2",
                "content_hash": ds_v1.descriptor.content_hash, "source_format": "csv",
                "quality_status": "complete", "artifacts": {"dataset_json": str(ev_sv / "dataset.json")},
            }), encoding="utf-8")
            pipe.ingest_document(normalize_phase1_dir(ev_sv, workspace_id=ws))
            sv_eng = Phase3Slice2Engine(
                pipe.reader,
                registered_datasets=(RegisteredDatasetEntry(ws, "ds_sv", "v1", "csv", ds_v1),),
            )
            r_sv = sv_eng.execute(Slice2QueryRequest(workspace_id=ws, query="sum of amt", explicit_source_ids=("ds_sv",)))
            self.assertEqual(r_sv.status, QueryOutcomeStatus.STALE_SNAPSHOT)
            self.assertIn("stale_source_version", r_sv.route_decisions[0].reason)

        # Verified PDF table execution on real 1706.03762v7 p9!
        v3_eng = Phase3Slice2Engine(self.v3_pipe.reader)
        r_pdf = v3_eng.execute(
            Slice2QueryRequest(
                workspace_id=self.ws,
                query="What is the max BLEU (dev) in 1706.03762v7",
                explicit_source_ids=(self.src_attn,),
            )
        )
        self.assertEqual(r_pdf.status, QueryOutcomeStatus.RESOLVED)
        self.assertEqual(r_pdf.route_decisions[0].capability, "pdf_table")
        psr = r_pdf.requirement_results[0].structured_result
        assert psr is not None
        self.assertEqual(Decimal(str(psr.aggregates["metric"])), Decimal("26.4"))

        # Formula and figure capability routing on workspace_001.
        r_multi = v3_eng.execute(
            Slice2QueryRequest(
                workspace_id=self.ws,
                query="Show equation 1 and Figure 2",
                explicit_source_ids=(self.src_attn,),
            )
        )
        caps = {rd.capability for rd in r_multi.route_decisions}
        self.assertIn("formula", caps)
        self.assertIn("figure", caps)

        # Deferred stages remain honestly marked NOT_IMPLEMENTED.
        st_map = {s.stage: s.status for s in r_multi.stages}
        self.assertEqual(st_map[StageName.GRAPH_RESOLUTION], StageStatus.NOT_IMPLEMENTED)
        self.assertEqual(st_map[StageName.VERIFICATION], StageStatus.NOT_IMPLEMENTED)
        self.assertEqual(st_map[StageName.PACKET_CONSTRUCTION], StageStatus.NOT_IMPLEMENTED)
        self.assertEqual(st_map[StageName.GENERATION], StageStatus.NOT_IMPLEMENTED)
        self.assertFalse(r_multi.semantic_verified)

        # Optional LLM planner proposal validation (zero paid calls executed).
        good = LLMPlannerProposal(
            requirements=({"target": "Transformer", "operation": "explain", "source_ids": [self.src_attn]},),
            source_ids=(self.src_attn,),
            estimated_calls=1,
            estimated_tokens=500,
        )
        ok, _ = validate_planner_proposal(
            good,
            authorized_source_ids={self.src_attn},
            valid_dataset_ids=set(),
            budget=PlannerBudget(),
        )
        self.assertTrue(ok)

        bad_op = LLMPlannerProposal(
            requirements=({"target": "x", "operation": "sql_exec", "source_ids": [self.src_attn]},),
            source_ids=(self.src_attn,),
            estimated_calls=1,
            estimated_tokens=200,
        )
        ok2, reason2 = validate_planner_proposal(
            bad_op,
            authorized_source_ids={self.src_attn},
            valid_dataset_ids=set(),
            budget=PlannerBudget(),
        )
        self.assertFalse(ok2)
        self.assertIn("disallowed_operation", reason2)

        bad_src = LLMPlannerProposal(
            requirements=({"target": "x", "operation": "lookup", "source_ids": ["unauthorized_src"]},),
            source_ids=("unauthorized_src",),
            estimated_calls=1,
            estimated_tokens=200,
        )
        ok3, reason3 = validate_planner_proposal(
            bad_src,
            authorized_source_ids={self.src_attn},
            valid_dataset_ids=set(),
            budget=PlannerBudget(),
        )
        self.assertFalse(ok3)
        self.assertIn("unauthorized_source", reason3)


if __name__ == "__main__":
    unittest.main()
