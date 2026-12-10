from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from fbt_kv.pretrained import build_model


@pytest.fixture(scope="session", autouse=True)
def threads():
    torch.set_num_threads(1)


def tiny_config(exp="e3", window=4, **options):
    conf = Path(__file__).resolve().parents[1] / "src/fbt_kv/conf"
    with initialize_config_dir(version_base="1.3", config_dir=str(conf)):
        cfg = compose(config_name="smoke", overrides=[f"experiment={exp}"])
    cfg.model.global_layers_1based = "all" if exp == "e0" else [2, 4]
    cfg.model.local_window = window
    cfg.model.gate_init = 0.5
    cfg.model.projection_init_std = 0.12
    return OmegaConf.merge(cfg, OmegaConf.create(options))


@pytest.fixture
def model_factory():
    def make(exp="e3", window=4, **options):
        return build_model(tiny_config(exp, window, **options)).eval()
    return make
