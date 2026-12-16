from rav.utils.config import load_config


def test_default_config_loads():
    cfg = load_config("configs/default.yaml")
    assert "seed" in cfg
