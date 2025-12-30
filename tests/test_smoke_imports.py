def test_imports_smoke():
    # Basic smoke test to ensure modules import.
    from src.utils.config import load_config

    cfg = load_config("configs/config.yaml")
    assert isinstance(cfg, dict)
