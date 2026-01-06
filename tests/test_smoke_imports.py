def test_imports_smoke():
    # Basic smoke test to ensure modules import.
    from src.data.gwosc_api import GWOSCClient  # noqa: F401

    # Ensure new manifest/log utilities import.
    from src.data.manifest_io import read_manifest, write_manifest  # noqa: F401
    from src.utils.config import load_config

    cfg = load_config("configs/config.yaml")
    assert isinstance(cfg, dict)
