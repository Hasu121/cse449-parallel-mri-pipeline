"""Stage 6 Report & Traceability Verification Suite (`bench/test_stage6_report.py`):
1. Verifies `report/MASTER_TRACEABILITY_TABLES.md`, `report/CSE449_Group14_Final_Report.md`,
   and `report/CSE449_Group14_Presentation_Script.md` exist and are non-empty.
2. Verifies every `figures/*.svg` path referenced in the report and presentation resolves on disk.
3. Enforces anti-drift hygiene: zero banned/stale numbers (`7,450`, `39.5%`, `39.2%`, `453.4`,
   `Tesla T4`) appear in the final report or presentation script. `Tesla T4` is allowed only inside
   the supplementary two-GPU section and slide, so cloud results stay apart from the laptop study.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = WORKSPACE_ROOT / "report"
FIG_DIR = WORKSPACE_ROOT / "figures"

TRACE_MD = REPORT_DIR / "MASTER_TRACEABILITY_TABLES.md"
FINAL_MD = REPORT_DIR / "CSE449_Group14_Final_Report.md"
SLIDES_MD = REPORT_DIR / "CSE449_Group14_Presentation_Script.md"

pytestmark = pytest.mark.skipif(not REPORT_DIR.is_dir(), reason="report is submitted separately")

BANNED_STALE_TOKENS = ["7,450", "7450", "39.5%", "39.2%", "453.4", "Tesla T4"]
SUPPLEMENT = {
    FINAL_MD: re.compile(r"^## 9\. Supplementary Experiment.*?(?=^## )", re.M | re.S),
    SLIDES_MD: re.compile(r"^### Slide 12: Supplementary.*?(?=^### )", re.M | re.S),
}


def test_stage6_deliverables_exist_and_nonempty() -> None:
    for p in (TRACE_MD, FINAL_MD, SLIDES_MD):
        assert p.is_file(), f"Missing Stage 6 deliverable: {p}"
        assert p.stat().st_size > 2000, f"Deliverable unexpectedly small: {p}"


def test_all_referenced_svgs_resolve_on_disk() -> None:
    svg_pat = re.compile(r"(?:\.\./)?(figures/[a-zA-Z0-9_.\-]+\.svg)")
    referenced: set[str] = set()
    for doc in (FINAL_MD, SLIDES_MD):
        text = doc.read_text(encoding="utf-8")
        matches = svg_pat.findall(text)
        assert len(matches) >= 5, f"Too few SVG references in {doc.name}: {len(matches)}"
        for rel in matches:
            target = WORKSPACE_ROOT / rel
            assert target.is_file() and target.stat().st_size > 1000, f"Broken SVG link in {doc.name}: {rel}"
            referenced.add(target.name)

    # Confirm all 23 workspace SVGs are mapped in the presentation + report deliverables
    all_svgs = {p.name for p in FIG_DIR.glob("*.svg")}
    assert len(all_svgs) == 23, f"Expected 23 SVGs in figures/, found {len(all_svgs)}"
    missing_from_docs = all_svgs - referenced
    assert not missing_from_docs, f"Unmapped SVGs missing from report/slides: {sorted(missing_from_docs)}"


def test_zero_banned_or_stale_numbers_in_final_deliverables() -> None:
    for doc in (TRACE_MD, FINAL_MD, SLIDES_MD):
        text = doc.read_text(encoding="utf-8")
        outside = text
        if doc in SUPPLEMENT:
            outside, n = SUPPLEMENT[doc].subn("", text)
            assert n == 1, f"Expected one supplementary section in {doc.name}, found {n}"
        for tok in BANNED_STALE_TOKENS:
            text = outside if tok == "Tesla T4" else text
            assert tok not in text, f"Stale/banned token {tok!r} found in {doc.name}!"
