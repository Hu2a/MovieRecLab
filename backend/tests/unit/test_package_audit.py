import hashlib
from zipfile import ZipFile

import pytest
from moviereclab.package_audit import REQUIRED, audit_packages


def make_packages(root):
    for dataset, names in REQUIRED.items():
        folder = root / dataset
        folder.mkdir()
        with ZipFile(root / f"{dataset}.zip", "w") as archive:
            for name in names:
                content = f"synthetic {dataset}/{name}".encode()
                (folder / name).write_bytes(content)
                archive.writestr(f"{dataset}/{name}", content)
    return hashlib.md5((root / "ml-1m.zip").read_bytes()).hexdigest()


def test_audit_official_and_extracted_match(tmp_path):
    md5 = make_packages(tmp_path)
    report = audit_packages(tmp_path, official_md5=md5)
    assert report["official_1m_md5"]["status"] == "verified"
    assert len(report["datasets"]["ml-1m"]["files"]) == 4


def test_audit_rejects_modified_extracted_file(tmp_path):
    md5 = make_packages(tmp_path)
    (tmp_path / "ml-1m/movies.dat").write_text("changed")
    with pytest.raises(ValueError, match="mismatch"):
        audit_packages(tmp_path, official_md5=md5)


def test_audit_rejects_official_mismatch(tmp_path):
    make_packages(tmp_path)
    with pytest.raises(ValueError, match="official MD5 mismatch"):
        audit_packages(tmp_path, official_md5="0" * 32)


@pytest.mark.parametrize("pattern", ["MD5 (ml-1m.zip) = {checksum}", "{checksum}  ml-1m.zip"])
def test_official_checksum_formats(tmp_path, monkeypatch, pattern):
    from io import BytesIO

    import moviereclab.package_audit as audit_module

    checksum = make_packages(tmp_path)
    monkeypatch.setattr(
        audit_module,
        "urlopen",
        lambda *args, **kwargs: BytesIO(pattern.format(checksum=checksum).encode()),
    )
    assert audit_packages(tmp_path)["official_1m_md5"]["status"] == "verified"
