"""Fine-tune start from the committed bundle (Trainer.init_from_export): the only way to continue training now that the full checkpoint is gone."""
import json

import pytest
import torch
from conftest import ROOT

pytestmark = pytest.mark.skipif(
    not ((ROOT / "app/model/t2m_ema.safetensors").exists() and (ROOT / "models/minilm").exists() and (ROOT / "data/processed/scenes_u8.npy").exists()),
    reason="needs the bundle, models/minilm (scripts/fetch_models.py) and data/processed (scripts/build_index.py)")


def test_bundle_weights_become_unet_adapter_and_ema_with_a_fresh_optimiser(tmp_path):
    from safetensors.torch import load_file

    from text2mario.train.loop import Trainer
    cfg = json.loads((ROOT / "app/model/config.json").read_text())
    cfg.pop("export", None)
    tr = Trainer(cfg, tmp_path, "cpu")
    t = load_file(str(ROOT / "app/model/t2m_ema.safetensors"))
    before = next(iter(tr.unet.parameters())).detach().clone()
    tr.init_from_export(ROOT / "app/model")
    p0 = next(iter(tr.unet.named_parameters()))
    assert not torch.equal(before, p0[1])                                        # weights really changed
    assert torch.allclose(p0[1].float(), t["unet." + p0[0]].float())              # = the bundle
    assert torch.allclose(tr.ema.shadow["unet." + p0[0]], t["unet." + p0[0]].float())     # EMA starts there too
    assert tr.step == 0 and not tr.opt.state                                      # fresh optimiser, step 0 (not a resume)
    assert any(json.loads(line)["event"] == "init_from_export" for line in (tmp_path / "events.jsonl").read_text().splitlines())


def test_tuned_encoder_overlay_also_starts_from_the_bundle(tmp_path):
    """configs/ablations/ft_tuned_from_bundle.yaml (unfrozen MiniLM layers): the adapter lives in .proj there and the tuned layers keep their pretrained start."""
    from safetensors.torch import load_file

    from text2mario.train.loop import Trainer
    from text2mario.utils.config import load_config
    cfg = load_config("configs/ablations/ft_tuned_from_bundle.yaml", None, [])
    tr = Trainer(cfg, tmp_path, "cpu")
    tr.init_from_export(ROOT / "app/model")
    t = load_file(str(ROOT / "app/model/t2m_ema.safetensors"))
    assert torch.allclose(tr.cond.adapter.proj[0].weight, t["adapter.0.weight"].float())
    assert torch.allclose(tr.ema.shadow["adapter.proj.0.weight"], t["adapter.0.weight"].float())
    assert tr.step == 0
