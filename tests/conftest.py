"""Shared fixtures. Data-dependent tests skip cleanly if the data has not been fetched yet."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# The tests run in ONE process whose text2mario modules are current.  The app's drop_stale_modules() guard (for a redeploy into a running server) would otherwise
# purge them on the first AppTest run and leave other test modules holding old module objects (isinstance / monkeypatch mismatches).  Declare them current.
sys._t2m_src_signature = max((f.stat().st_mtime_ns for f in (ROOT / "src").rglob("*.py")), default=0)

needs_data = pytest.mark.skipif(not (ROOT / "data/processed/index.parquet").exists(),
                                reason="run scripts/fetch_data.py and scripts/build_index.py first")


@pytest.fixture
def batch_via_single(monkeypatch):
    """Stub-sampler tests replace FL.sample_window; the batched sampler must then be emulated by n calls of that stub (distinct seeds),
    otherwise it would run the real model.  Opt in with pytestmark = pytest.mark.usefixtures("batch_via_single")."""
    import numpy as np

    from text2mario.generate import full_level as FL

    def emulate(bundle, caption, w, steps, r, gen_seed, known_cols, device, n):
        return np.stack([FL.sample_window(bundle, caption, w, steps, r, gen_seed + i, known_cols, device) for i in range(n)])

    monkeypatch.setattr(FL, "sample_window_batch", emulate)


def pytest_collection_modifyitems(config, items):
    """Tests that TRAIN or fine-tune need the full-precision MiniLM copy in models/minilm (git-ignored, ~90 MB, scripts/fetch_models.py).  A fresh unzip does not
    have it (the app uses the bundled copy in app/model/minilm), so those tests are skipped with that reason instead of failing."""
    import pytest
    if (ROOT / "models/minilm/model.safetensors").exists():
        return
    needs = ("test_optimizer_has_adapter_and_not_minilm", "test_factory_default_is_the_frozen_minilm_path", "test_tuned_minilm_trains_only_its_top_layers",
             "test_both_concatenates_the_two_token_sets", "test_conditional_trainer_runs_and_updates_adapter")
    for it in items:
        if it.name.startswith(needs):
            it.add_marker(pytest.mark.skip(reason="needs models/minilm: run `python scripts/fetch_models.py` once (network)"))
