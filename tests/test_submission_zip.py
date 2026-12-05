"""The submission zip must contain every source file: a rule that excluded all folders named 'models' once dropped src/text2mario/models (the U-Net)."""
import sys

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from build_submission_zip import files  # noqa: E402


def test_zip_contains_all_source_app_and_deliverables():
    inside = {rel for _, rel in files()}
    missing = [str(p.relative_to(ROOT)).replace("\\", "/") for d in ("src", "app", "scripts", "configs", "tests") for p in (ROOT / d).rglob("*.py")
               if "__pycache__" not in p.parts and str(p.relative_to(ROOT)).replace("\\", "/") not in inside]
    assert not missing, missing[:10]
    for must in ("README.md", "requirements.txt", "FROZEN.json", "report/report.pdf", "slides/slides.pptx", "app/model/t2m_ema.safetensors", "data/splits/split_v1.json"):
        assert must in inside, must
    assert not any(r.startswith(("models/", "runs/", "data/raw/")) or r.endswith(".pt") for r in inside)
    assert not inside & {"HANDOVER.md", "PROGRESS.md", "CLAUDE.md", "NEW_LAPTOP.md", "HANDOFF.md"}, "internal working notes must stay out of the submission"
