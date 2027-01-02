"""Independent offline tests for structured profiling, DatasetValueIndex, mixed/string ops, and contract v2."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase2 import (
    AggregateSpec,
    CanonicalDocument,
    CanonicalRegion,
    ColumnType,
    DatasetValueIndex,
    EvidenceKind,
    Phase2Pipeline,
    PredicateNode,
    RegionDisposition,
    SourceLocator,
    StructuredPlan,
    TrustLevel,
    execute_structured_plan,
    ingest_csv_streaming,
    pdf_table_to_dataset,
)
from src.kre_core.phase3 import (
    PLANNER_CONTRACT_VERSION,
    Phase3Slice3Engine,
    RegisteredDatasetEntry,
    Slice3QueryRequest,
    build_compact_schema_payload,
    discover_relevant_schemas,
)


class StructuredProfilingAndValueIndexTests(unittest.TestCase):
    def test_profiling_preserves_mixed_suppression_leading_zeros_null_empty_zero_and_pdf_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m01.csv"
            p.write_text(
                "code_id,category,metric_val,obs_date\n"
                "00123,Alpha,10,2024-01-01\n"
                "00456,Alpha,0,2024-01-02\n"
                "00789,Beta,C,2024-01-03\n"
                "00123,Beta,,2024-01-04\n"
                "00999,Gamma,N/A,2024-01-05\n"
                "00111,Gamma,25,2024-01-06\n",
                encoding="utf-8",
            )
            ds = ingest_csv_streaming(p, workspace_id="ws_prof", source_id="m01", source_version="v1")
            by_name = {c.original_header: c for c in ds.descriptor.columns}

            code_col = by_name["code_id"]
            self.assertEqual(code_col.data_type, ColumnType.ID_STRING)
            self.assertEqual(code_col.leading_zero_count, 6)
            self.assertEqual(code_col.distinct_count, 5)

            val_col = by_name["metric_val"]
            self.assertEqual(val_col.data_type, ColumnType.MIXED)
            self.assertEqual(val_col.null_count, 1)
            self.assertEqual(val_col.empty_count, 1)
            self.assertEqual(val_col.zero_count, 1)
            self.assertEqual(val_col.min_value, "0")
            self.assertEqual(val_col.max_value, "25")
            self.assertEqual(val_col.observed_type_counts, {"empty": 1, "int": 3, "null": 1, "string": 1})
            self.assertLess(val_col.type_confidence, 1.0)
            self.assertIn("int", val_col.mixed_composition or "")
            self.assertEqual(val_col.non_numeric_samples, (("C", 1),))

            date_col = by_name["obs_date"]
            self.assertEqual(date_col.date_min, "2024-01-01")
            self.assertEqual(date_col.date_max, "2024-01-06")

            # Verify sum/avg are strictly rejected on MIXED column (never silently drop 'C' or coerce to 0).
            bad_sum = execute_structured_plan(
                ds,
                StructuredPlan("ws_prof", ds.descriptor.dataset_id, ds.descriptor.sheet_id, "v1", aggregates=(AggregateSpec("s", "sum", val_col.column_id),)),
            )
            self.assertEqual(bad_sum.status, "REJECTED_PLAN")
            self.assertIn("non_numeric_values_in_selected_subset", bad_sum.error or "")
            self.assertIn("markers=C", bad_sum.error or "")

            # Row lookup on mixed column preserves 'C' faithfully.
            row_c = execute_structured_plan(
                ds,
                StructuredPlan("ws_prof", ds.descriptor.dataset_id, ds.descriptor.sheet_id, "v1", predicate=PredicateNode("eq", "c003", "C")),
            )
            self.assertEqual(row_c.status, "COMPLETE")
            self.assertEqual(row_c.matched_rows, 1)
            self.assertEqual(row_c.rows[0]["values"]["c003"], "C")

            # Verify PDF table adapter emits the same rich profiling metadata.
            pdf_reg = {
                "workspace_id": "ws_prof",
                "source_id": "pdf_t",
                "source_version": "v1",
                "content_hash": "abc123",
                "evidence_id": "ev_tbl_1",
                "kind": "table",
                "trust_level": "verified",
                "locator": {"pdf_page_number": 4, "bbox": [0, 0, 100, 100]},
                "structured_data": {
                    "records": [
                        {"row_index": 1, "row_group": "Operating", "values": {"Line": "Revenue", "Amount ($)": "100"}},
                        {"row_index": 2, "row_group": "Operating", "values": {"Line": "Adjustments", "Amount ($)": "(25)"}},
                    ]
                },
            }
            pdf_ds = pdf_table_to_dataset(pdf_reg)
            amt = pdf_ds.descriptor.columns[1]
            self.assertEqual(amt.min_value, "-25")
            self.assertEqual(amt.max_value, "100")
            self.assertEqual(amt.zero_count, 0)
            self.assertEqual(pdf_ds.descriptor.columns[0].frequent_values, (("Revenue", 1), ("Adjustments", 1)))

    def test_value_index_meaningless_names_mixed_codes_truncation_fallback_isolation_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            p1 = t / "x99a.csv"
            p1.write_text(
                "k1,k2,k3\n"
                "Z74,coastal freight,12\n"
                "Z74,coastal freight,18\n"
                "Z88,inland rail,C\n",
                encoding="utf-8",
            )
            p2 = t / "y44b.csv"
            p2.write_text(
                "k1,k2,k3\n"
                "Q11,coastal freight,99\n"
                "Q12,air cargo,5\n",
                encoding="utf-8",
            )
            p_hi = t / "hi_card.csv"
            hi_lines = ["id,tag,n"] + [f"id_{i:04d},item_{i:04d},{i}" for i in range(30)] + ["id_9999,needle token,77"]
            p_hi.write_text("\n".join(hi_lines) + "\n", encoding="utf-8")

            ds1 = ingest_csv_streaming(p1, workspace_id="ws_a", source_id="x99a", source_version="v1")
            ds2 = ingest_csv_streaming(p2, workspace_id="ws_a", source_id="y44b", source_version="v1")
            ds_foreign = ingest_csv_streaming(p2, workspace_id="ws_b", source_id="secret_foreign", source_version="v1")
            ds_hi = ingest_csv_streaming(p_hi, workspace_id="ws_a", source_id="hi_card", source_version="v1")

            vidx = DatasetValueIndex(max_unique_per_col=5)
            vidx.add_dataset(ds1)
            vidx.add_dataset(ds2)
            vidx.add_dataset(ds_foreign)
            vidx.add_dataset(ds_hi)

            # Non-numeric token 'C' from mixed column k3 is indexed without flooding ints 12/18.
            self.assertEqual(len(vidx.lookup_exact_value("12", workspace_id="ws_a")), 0)
            self.assertEqual(len(vidx.lookup_exact_value("C", workspace_id="ws_a")), 1)

            # Ambiguous categorical value across two datasets inside same workspace, zero foreign leak.
            amb = vidx.lookup_exact_value("coastal freight", workspace_id="ws_a")
            self.assertEqual({c.source_id for c in amb}, {"x99a", "y44b"})
            self.assertNotIn("secret_foreign", {c.source_id for c in amb})

            # High-cardinality truncation sets flag and bounded fallback scan still finds 'needle token'.
            fb = vidx.discover_for_query(
                "Find records for needle token",
                workspace_id="ws_a",
                datasets=(ds_hi,),
            )
            self.assertTrue(fb.fallback_scan_used)
            self.assertTrue(any("hi_card:s001:c002" in c for c in fb.truncated_columns_seen))
            self.assertTrue(any(c.original_value == "needle token" and c.match_kind == "fallback_scan" for c in fb.candidates))

            # JSON roundtrip preserves postings and truncation flags.
            restored = DatasetValueIndex.from_dict(json.loads(json.dumps(vidx.to_dict())))
            self.assertEqual(restored.entry_count, vidx.entry_count)
            self.assertEqual(restored.truncated_column_count, vidx.truncated_column_count)

            # discover_relevant_schemas picks x99a from meaningless name using row value Z74!
            reg = (
                RegisteredDatasetEntry("ws_a", "x99a", "v1", "csv", ds1),
                RegisteredDatasetEntry("ws_a", "y44b", "v1", "csv", ds2),
                RegisteredDatasetEntry("ws_a", "hi_card", "v1", "csv", ds_hi),
                RegisteredDatasetEntry("ws_b", "secret_foreign", "v1", "csv", ds_foreign),
            )
            chosen = discover_relevant_schemas(
                "Show total for Z74",
                workspace_id="ws_a",
                registered_datasets=reg,
                max_datasets=2,
                value_index=restored,
            )
            self.assertEqual([e.source_id for e in chosen], ["x99a"])
            self.assertTrue(any(m["value"] == "Z74" for m in chosen[0].query_matched_values))

            # Ambiguous categorical value appearing in both x99a and y44b keeps both datasets;
            # strong single-dataset match prunes a weak noise match.
            chosen_amb = discover_relevant_schemas(
                "Show Z74 coastal freight",
                workspace_id="ws_a",
                registered_datasets=reg,
                max_datasets=2,
                value_index=restored,
            )
            self.assertEqual([e.source_id for e in chosen_amb], ["x99a", "y44b"])
            chosen_dom = discover_relevant_schemas(
                "Show Z74 inland rail tag",
                workspace_id="ws_a",
                registered_datasets=reg,
                max_datasets=2,
                value_index=restored,
            )
            self.assertEqual([e.source_id for e in chosen_dom], ["x99a"])
            chosen_both = discover_relevant_schemas(
                "Compare coastal freight across datasets",
                workspace_id="ws_a",
                registered_datasets=reg,
                max_datasets=2,
                value_index=restored,
            )
            self.assertEqual({e.source_id for e in chosen_both}, {"x99a", "y44b"})

            payload = build_compact_schema_payload(chosen)
            self.assertEqual(payload["contract_version"], PLANNER_CONTRACT_VERSION)
            self.assertIn("percent", payload["supported_derived_ops"])
            self.assertIn("query_matched_values", payload["datasets"][0])

    def test_wide_table_suppresses_top_vals_and_marks_truncated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            headers = [f"col_{i}" for i in range(30)]
            row = [f"val_{i}" for i in range(30)]
            p = Path(tmp) / "wide.csv"
            p.write_text(",".join(headers) + "\n" + ",".join(row) + "\n", encoding="utf-8")
            ds = ingest_csv_streaming(p, workspace_id="ws_w", source_id="wide", source_version="v1")
            reg = (RegisteredDatasetEntry("ws_w", "wide", "v1", "csv", ds),)
            chosen = discover_relevant_schemas("col_1", workspace_id="ws_w", registered_datasets=reg)
            payload = build_compact_schema_payload(chosen)
            c0 = payload["datasets"][0]["columns"][0]
            self.assertNotIn("top_vals", c0)
            self.assertTrue(c0["vals_trunc"])

    def test_string_grouping_multi_col_groupby_multi_filter_sort_and_reference_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ops.csv"
            p.write_text(
                "region,dept,amount,note\n"
                "East,Ops,10.25,ok\n"
                "East,Ops,20.50,\n"
                "East,Sales,5.00,N/A\n"
                "West,Ops,0,ok\n"
                "West,Ops,15.75,ok\n"
                "West,Sales,30.00,hold\n",
                encoding="utf-8",
            )
            ds = ingest_csv_streaming(p, workspace_id="ws_o", source_id="ops", source_version="v1")

            # Independent stdlib csv.DictReader + Decimal reference.
            ref_sum: dict[tuple[str, str], Decimal] = {}
            ref_rows: dict[tuple[str, str], int] = {}
            ref_nn_note: dict[tuple[str, str], int] = {}
            with p.open("r", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    if r["region"] in {"East", "West"} and r["dept"] != "Sales":
                        key = (r["region"], r["dept"])
                        ref_sum[key] = ref_sum.get(key, Decimal("0")) + Decimal(r["amount"])
                        ref_rows[key] = ref_rows.get(key, 0) + 1
                        if r["note"] not in {"", "N/A"}:
                            ref_nn_note[key] = ref_nn_note.get(key, 0) + 1

            plan = StructuredPlan(
                workspace_id="ws_o",
                dataset_id=ds.descriptor.dataset_id,
                sheet_id=ds.descriptor.sheet_id,
                source_version="v1",
                predicate=PredicateNode(
                    op="and",
                    children=(
                        PredicateNode("in", "c001", ["East", "West"]),
                        PredicateNode("ne", "c002", "Sales"),
                    ),
                ),
                group_by=("c001", "c002"),
                aggregates=(
                    AggregateSpec("total", "sum", "c003"),
                    AggregateSpec("nrows", "count_rows"),
                    AggregateSpec("nn_note", "count_non_null", "c004"),
                ),
                sort_by="total",
                sort_desc=True,
            )
            ex = execute_structured_plan(ds, plan)
            self.assertEqual(ex.status, "COMPLETE")
            self.assertEqual(len(ex.rows), 2)
            self.assertEqual(ex.rows[0]["c001"], "East")
            self.assertEqual(ex.rows[0]["total"], str(ref_sum[("East", "Ops")]))
            self.assertEqual(ex.rows[0]["nrows"], ref_rows[("East", "Ops")])
            self.assertEqual(ex.rows[0]["nn_note"], ref_nn_note[("East", "Ops")])
            self.assertEqual(ex.rows[1]["c001"], "West")
            self.assertEqual(ex.rows[1]["total"], str(ref_sum[("West", "Ops")]))
            self.assertTrue(ex.record_locators)

            # Empty selection & stale source version rejection.
            empty_ex = execute_structured_plan(
                ds,
                StructuredPlan("ws_o", ds.descriptor.dataset_id, ds.descriptor.sheet_id, "v1", predicate=PredicateNode("eq", "c001", "North")),
            )
            self.assertEqual(empty_ex.status, "EMPTY")
            stale_ex = execute_structured_plan(
                ds,
                StructuredPlan("ws_o", ds.descriptor.dataset_id, ds.descriptor.sheet_id, "v999"),
            )
            self.assertEqual(stale_ex.status, "REJECTED_PLAN")
            self.assertEqual(stale_ex.error, "source_version_mismatch")

    def test_large_csv_streaming_and_slice3_value_index_lane(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            p = t / "z99_stream.csv"
            with p.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["bucket", "code", "amount"])
                for i in range(25_000):
                    w.writerow(["alpha" if i % 2 == 0 else "beta", "XZ77" if i == 12_345 else f"K{i % 20}", str(i)])
            ds = ingest_csv_streaming(p, workspace_id="ws_s3", source_id="z99_stream", source_version="v1")
            self.assertEqual(ds.descriptor.row_count, 25_000)

            vidx = DatasetValueIndex()
            vidx.add_dataset(ds)

            pipe = Phase2Pipeline(t / "store")
            d = ds.descriptor
            pipe.ingest_document(
                CanonicalDocument(
                    "ws_s3", d.source_id, d.source_version, d.content_hash, "csv", d.source_id, 1, True, True, (),
                    (CanonicalRegion("ev_z99", "ws_s3", d.source_id, d.source_version, d.content_hash, EvidenceKind.DATASET_SCHEMA, 1, "CSV dataset z99 columns bucket code amount", "CSV dataset z99 columns bucket code amount", ("z99",), SourceLocator(kind="tabular_sheet", sheet_id="s001", sheet_name="z99_stream"), TrustLevel.VERIFIED, RegionDisposition.INDEXED),),
                    {},
                )
            )
            n_regs = tuple(
                CanonicalRegion(f"ev_p{i}", "ws_s3", "narrative_pdf", "v1", "hp", EvidenceKind.NARRATIVE, i, f"Quarterly operations overview section {i}.", f"Quarterly operations overview section {i}.", ("Overview",), SourceLocator(kind="pdf_region", pdf_page_number=i), TrustLevel.VERIFIED, RegionDisposition.INDEXED)
                for i in range(1, 6)
            )
            pipe.ingest_document(CanonicalDocument("ws_s3", "narrative_pdf", "v1", "hp", "pdf", "overview.pdf", 5, True, True, (), n_regs, {}))

            eng = Phase3Slice3Engine(
                pipe.reader,
                registered_datasets=(RegisteredDatasetEntry("ws_s3", d.source_id, "v1", "csv", ds),),
                value_index=vidx,
            )
            res = eng.execute(Slice3QueryRequest("ws_s3", "overview for XZ77", top_k=5, independent_schema_lane=True))
            rr = res.requirement_results[0]
            self.assertLessEqual(len(rr.primary_evidence), 5)
            self.assertEqual(rr.dropped_primary_count, 0)
            self.assertTrue(any(ev.citation.source_id == "z99_stream" for ev in rr.primary_evidence))
            self.assertTrue(any("value_index_schema_lane" in tr.get("retrievers", []) for tr in rr.candidate_rank_traces))


if __name__ == "__main__":
    unittest.main()
