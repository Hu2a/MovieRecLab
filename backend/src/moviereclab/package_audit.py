"""Infrastructure only: verify archives, not a learner data-processing solution."""

import hashlib
import re
import ssl
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import truststore

REQUIRED = {
    "ml-1m": {"README", "movies.dat", "ratings.dat", "users.dat"},
    "ml-latest-small": {"README.txt", "movies.csv", "ratings.csv", "tags.csv", "links.csv"},
}
CHECKSUM_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip.md5"


def audit_packages(root: Path, *, official_md5: str | None = None) -> dict:
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "datasets": {}}
    for dataset, required in REQUIRED.items():
        archive = root / f"{dataset}.zip"
        raw = archive.read_bytes()
        item = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "md5": hashlib.md5(raw).hexdigest(),
            "bytes": len(raw),
            "files": [],
        }
        with ZipFile(archive) as zipped:
            bad = zipped.testzip()
            if bad:
                raise ValueError(f"CRC failed: {dataset}/{bad}")
            entries = [e for e in zipped.infolist() if not e.is_dir()]
            names = {Path(e.filename).name for e in entries}
            if not required <= names:
                raise ValueError(f"Missing files in {dataset}: {required - names}")
            for entry in entries:
                relative = Path(entry.filename)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Unsafe ZIP member path")
                extracted = (root / relative).resolve()
                if not extracted.is_relative_to(root.resolve()):
                    raise ValueError("ZIP member outside dataset root")
                expected = hashlib.sha256(zipped.read(entry)).hexdigest()
                actual = hashlib.sha256(extracted.read_bytes()).hexdigest()
                if actual != expected:
                    raise ValueError(f"Archive/extracted mismatch: {entry.filename}")
                item["files"].append({"name": entry.filename, "sha256": actual})
        report["datasets"][dataset] = item
    checksum = report["datasets"]["ml-1m"]["md5"]
    report["official_1m_md5"] = {"status": "unavailable", "source": CHECKSUM_URL}
    try:
        if official_md5 is None:
            context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            with urlopen(CHECKSUM_URL, timeout=20, context=context) as response:
                checksum_text = response.read().decode("utf-8")
            matches = re.findall(r"\b[0-9a-fA-F]{32}\b", checksum_text)
            if len(matches) != 1:
                raise ValueError("Expected one official MD5 checksum")
            official_md5 = matches[0]
        if len(official_md5) != 32 or any(
            c not in "0123456789abcdef" for c in official_md5.lower()
        ):
            raise ValueError("Invalid official MD5 response")
    except (OSError, ValueError) as exc:
        report["official_1m_md5"]["reason"] = str(exc)
    else:
        if checksum.lower() != official_md5.lower():
            raise ValueError("1M official MD5 mismatch; source files left untouched")
        report["official_1m_md5"].update(status="verified", value=official_md5.lower())
    return report
