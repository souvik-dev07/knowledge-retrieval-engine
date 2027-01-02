"""Part B & C regression tests: content-based identity (all 9 cases) and anti-bias controls."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from src.kre_core.phase1.pdf.deterministic_repair import _is_algorithm_block_kid, _is_formula_kid
from src.kre_core.phase1.pdf.math_verify import verify_latex_against_geometry
from src.kre_core.phase2 import (
    AuthorizedSourceRecord,
    EvidenceKind,
    Phase2Pipeline,
    normalize_phase1_dir,
    resolve_authorized_pdf,
    sha256_file_full,
)
from src.kre_core.phase2.knowledge_map import _extract_routing_terms
from src.kre_core.phase3.planner import decompose_query
from src.kre_core.phase3.router import route_requirements


class ContentIdentityRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pdf_1706 = ROOT / "data" / "academic_research" / "1706.03762v7.pdf"
        cls.pdf_2212 = ROOT / "data" / "academic_research" / "set_aside" / "2212.14776v3.pdf"
        cls.art_1706 = ROOT / "src" / "output_audit_v2" / "1706.03762v7"

    def _copy_artifact(self, dst_dir: Path, new_stem: str) -> Path:
        shutil.copytree(self.art_1706, dst_dir)
        for fn in ("1706.03762v7.json", "1706.03762v7.md"):
            (dst_dir / fn).rename(dst_dir / fn.replace("1706.03762v7", new_stem))
        return dst_dir

    def _structure_signature(self, doc) -> list[tuple]:
        return [
            (str(r.kind), r.locator.pdf_page_number, r.locator.bbox, r.heading_path, r.active_text)
            for r in doc.regions
        ]

    def test_rename_invariance_resolves_253_vs_251_and_moved_location_and_unicode(self) -> None:
        pdf_sha = sha256_file_full(self.pdf_1706)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # 1. Same PDF under two different filenames + moved storage location + spaces/Unicode name.
            pdf_a = t / "vault_a" / "alpha_name.pdf"
            pdf_b = t / "vault_b" / "résumé report final (1).pdf"
            pdf_a.parent.mkdir(parents=True)
            pdf_b.parent.mkdir(parents=True)
            shutil.copy2(self.pdf_1706, pdf_a)
            shutil.copy2(self.pdf_1706, pdf_b)

            art_a = self._copy_artifact(t / "art_a", "alpha_name")
            art_b = self._copy_artifact(t / "art_b", "résumé report final (1)")

            rec_a = AuthorizedSourceRecord("ws_1", "logical_src_1", pdf_sha, "v1", str(pdf_a), "alpha_name.pdf")
            rec_b = AuthorizedSourceRecord("ws_1", "logical_src_1", pdf_sha, "v1", str(pdf_b), "résumé report final (1).pdf")

            doc_orig = normalize_phase1_dir(self.art_1706, workspace_id="ws_1", source_record=rec_a, prefer_pdf_hash=True)
            doc_a = normalize_phase1_dir(art_a, workspace_id="ws_1", source_record=rec_a, prefer_pdf_hash=True)
            doc_b = normalize_phase1_dir(art_b, workspace_id="ws_1", source_record=rec_b, prefer_pdf_hash=True)

            self.assertEqual(doc_orig.content_hash, pdf_sha)
            self.assertEqual(doc_a.content_hash, pdf_sha)
            self.assertEqual(doc_b.content_hash, pdf_sha)
            self.assertEqual(len(doc_orig.regions), len(doc_a.regions))
            self.assertEqual(len(doc_a.regions), len(doc_b.regions))
            self.assertEqual(self._structure_signature(doc_a), self._structure_signature(doc_b))
            self.assertEqual(doc_a.source_artifacts["display_name"], "alpha_name.pdf")
            self.assertEqual(doc_b.source_artifacts["display_name"], "résumé report final (1).pdf")
            self.assertEqual(doc_a.source_id, doc_b.source_id)

    def test_same_filename_different_bytes_duplicate_names_corrupted_missing_unauthorized_legacy(self) -> None:
        sha_1706 = sha256_file_full(self.pdf_1706)
        sha_2212 = sha256_file_full(self.pdf_2212)
        self.assertNotEqual(sha_1706, sha_2212)

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ws1_dir = t / "ws1"
            ws2_dir = t / "ws2"
            ws1_dir.mkdir()
            ws2_dir.mkdir()
            # Same filename containing different PDF bytes in two workspaces.
            p1 = ws1_dir / "paper.pdf"
            p2 = ws2_dir / "paper.pdf"
            shutil.copy2(self.pdf_1706, p1)
            shutil.copy2(self.pdf_2212, p2)

            r1 = resolve_authorized_pdf(AuthorizedSourceRecord("ws1", "s1", sha_1706, "v1", str(p1), "paper.pdf"), allowed_roots=(ws1_dir,))
            r2 = resolve_authorized_pdf(AuthorizedSourceRecord("ws2", "s2", sha_2212, "v1", str(p2), "paper.pdf"), allowed_roots=(ws2_dir,))
            self.assertEqual(r1.status, "resolved")
            self.assertEqual(r2.status, "resolved")
            self.assertNotEqual(r1.verified_sha256, r2.verified_sha256)

            # Corrupted bytes -> hash_mismatch.
            corrupt = t / "corrupt.pdf"
            corrupt.write_bytes(self.pdf_1706.read_bytes() + b"tamper")
            r_bad = resolve_authorized_pdf(AuthorizedSourceRecord("ws1", "s1", sha_1706, "v1", str(corrupt), "paper.pdf"))
            self.assertEqual(r_bad.status, "hash_mismatch")
            self.assertIsNone(r_bad.path)

            # Missing original source -> missing.
            r_miss = resolve_authorized_pdf(AuthorizedSourceRecord("ws1", "s1", sha_1706, "v1", str(t / "nope.pdf"), "nope.pdf"))
            self.assertEqual(r_miss.status, "missing")

            # Unauthorized path outside allowed root -> unauthorized.
            r_unauth = resolve_authorized_pdf(AuthorizedSourceRecord("ws1", "s1", sha_1706, "v1", str(p1), "paper.pdf"), allowed_roots=(ws2_dir,))
            self.assertEqual(r_unauth.status, "unauthorized")

            # Identical bytes in two separate workspaces stay isolated.
            p2_same = ws2_dir / "copy.pdf"
            shutil.copy2(self.pdf_1706, p2_same)
            art = self._copy_artifact(t / "unnamed_legacy", "unnamed_legacy")
            d_ws1 = normalize_phase1_dir(art, workspace_id="ws1", source_record=AuthorizedSourceRecord("ws1", "doc_a", sha_1706, "v1", str(p1)), prefer_pdf_hash=True)
            d_ws2 = normalize_phase1_dir(art, workspace_id="ws2", source_record=AuthorizedSourceRecord("ws2", "doc_b", sha_1706, "v1", str(p2_same)), prefer_pdf_hash=True)
            self.assertEqual(d_ws1.content_hash, d_ws2.content_hash)
            self.assertNotEqual(d_ws1.workspace_id, d_ws2.workspace_id)
            self.assertNotEqual(d_ws1.source_id, d_ws2.source_id)

            # Legacy artifact without storage_ref or hash -> explicit unavailable status (no stem guessing).
            d_legacy = normalize_phase1_dir(art, workspace_id="ws1")
            self.assertIn("outline_status=unavailable", d_legacy.source_artifacts["source_pdf_resolution"])


class AntiBiasControlsTests(unittest.TestCase):
    def test_generic_pseudocode_math_and_stopwords_without_paper_literals(self) -> None:
        from src.kre_core.phase2.normalizer import _classify_md_block

        # Positive pseudocode controls (unseen PascalCase-hyphenated names, keywords, multi-step assignments).
        for algo_text in (
            "z = Sample-Batch(Q)\nReturn(z)",
            "Input: dataset D\nfor i in range(n):\n  x = f(i)\nReturn(x)",
            "Output: weights w\nwhile err > eps:\n  w = w - lr * g",
            "a = Init-State(x)\nb = Step-Update(a)",
            "xi = Draw-Item(D0) xi* = Draw-Item(Dy) Return ([x1,x2],y)",
        ):
            kid = {"id": 1, "type": "paragraph", "content": algo_text}
            self.assertTrue(_is_algorithm_block_kid(kid), algo_text)
            self.assertFalse(_is_formula_kid(kid), algo_text)
            self.assertEqual(_classify_md_block(algo_text), EvidenceKind.ALGORITHM, algo_text)

        # Negative pseudocode controls (math equations, prose abbreviations, single-line hyphenated math calls).
        for non_algo_text in (
            "Multi-Head(Q, K, V) = Concat(head_1, ..., head_h) W^O",
            "Feed-Forward(x) = max(0, x W_1 + b_1) W_2 + b_2",
            "Self-Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V",
            "Self-Attention (restricted)",
            "We evaluate our Cross-Entropy(CE) loss over 10 epochs.",
            "The Log-Likelihood(LL) improves with scale.",
            "y = Self-Attention(Q, K, V)",
            "x = a + b",
        ):
            kid = {"id": 1, "type": "paragraph", "content": non_algo_text}
            self.assertFalse(_is_algorithm_block_kid(kid), non_algo_text)
            self.assertNotEqual(_classify_md_block(non_algo_text), EvidenceKind.ALGORITHM, non_algo_text)

        # Positive & negative controls for 2-letter uppercase exponent check.
        res_bad = verify_latex_against_geometry(
            r"$$K^{L}(p, q) = \sum(p \log(p/q))$$",
            None,
            source_text="KL(p, q) = sum(p * log(p/q))",
        )
        self.assertIn("incorrect_exponent_attachment_KL", res_bad.warnings)

        res_ok = verify_latex_against_geometry(
            r"$$KL(p, q) = \sum(p \log(p/q))$$",
            None,
            source_text="KL(p, q) = sum(p * log(p/q))",
        )
        self.assertNotIn("incorrect_exponent_attachment_KL", res_ok.warnings)

        res_legit_pow = verify_latex_against_geometry(
            r"$$A^{B}(x) = \exp(B \log A) x$$",
            None,
            source_text="A^B(x) = exp(B log A) x",
        )
        self.assertNotIn("incorrect_exponent_attachment_AB", res_legit_pow.warnings)

        # When both AB(x) and A^B(x) appear in source, do not falsely claim exponent corruption.
        res_both = verify_latex_against_geometry(
            r"$$A^{B}(x)$$",
            None,
            source_text="AB(x) = A^B(x)",
        )
        self.assertNotIn("incorrect_exponent_attachment_AB", res_both.warnings)

        # Positive & negative controls for -ification ligature repair and stopwords.
        terms = _extract_routing_terms("These metrics imply a x10 speedup in synthesis")
        self.assertIn("imply", terms)
        self.assertIn("x10", terms)
        self.assertIn("classification", _extract_routing_terms("Classif cation accuracy"))
        self.assertIn("identifications", _extract_routing_terms("Identif cations of anomalies"))
        self.assertIn("cations", _extract_routing_terms("Brief cations are helpful"))
        self.assertNotIn("briefication", _extract_routing_terms("Brief cations are helpful"))
        self.assertIn("cation", _extract_routing_terms("if cation exists"))

    def test_router_reports_pdf_table_load_errors_explicitly(self) -> None:
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            pipe = Phase2Pipeline(Path(tmp))
            from src.kre_core.phase2.contracts import CanonicalDocument, CanonicalRegion, RegionDisposition, SourceLocator, TrustLevel
            doc = CanonicalDocument(
                workspace_id="ws_e", source_id="s_e", source_version="v1", content_hash="h_e",
                source_format="pdf", title="TblErr", total_pages=1,
                doc_publication_gate_pass=True, doc_authoritative_for_phase2=True, doc_defects=(),
                regions=(CanonicalRegion(
                    evidence_id="ev_tbl_broken0001", workspace_id="ws_e", source_id="s_e",
                    source_version="v1", content_hash="h_e", kind=EvidenceKind.TABLE, order_index=1,
                    raw_text="| A | B |", repaired_text="| A | B |", heading_path=("TblErr",),
                    locator=SourceLocator(kind="pdf_region", pdf_page_number=1),
                    trust_level=TrustLevel.VERIFIED, disposition=RegionDisposition.INDEXED,
                    structured_data={"records": []},
                ),),
                source_artifacts={},
            )
            pipe.ingest_document(doc)
            reader = pipe.reader("ws_e")
            pr = decompose_query("sum of revenue", workspace_id="ws_e", pinned_generation=reader.snapshot.generation, available_sources=reader.list_sources(), km=reader.get_knowledge_map())  # type: ignore[union-attr]
            with mock.patch.object(reader, "get_table_dataset", side_effect=RuntimeError("corrupt_grid")):
                decisions = route_requirements(pr, reader)
            self.assertEqual(decisions[0].status, "unavailable")
            self.assertIn("table_load_errors=", decisions[0].reason)
            self.assertIn("corrupt_grid", decisions[0].reason)


if __name__ == "__main__":
    unittest.main()
