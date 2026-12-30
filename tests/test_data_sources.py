from pathlib import Path
import yaml

def test_dataset_catalog_exists_and_has_supported_downloader_kinds():
    path = Path("data/raw/sources.yaml")
    assert path.exists()
    catalog = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert "riawelc" in catalog["sources"]
    assert catalog["sources"]["riawelc"]["kind"] == "manual"
    assert catalog["sources"]["roboflow"]["kind"] == "roboflow"
    assert catalog["sources"]["sate_mazandaran_gas"]["kind"] == "manual"
