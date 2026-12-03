"""Prepare the pinned Hipandas runtime dependencies for HUD-Hipandas."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
UPSTREAM = "https://raw.githubusercontent.com/shuangxu96/Hipandas"


def digest(content):
    return sha256(content).hexdigest()


def get_source(name, commit, checkout):
    if checkout is not None:
        content = (checkout / name).read_bytes()
    else:
        with urlopen(f"{UPSTREAM}/{commit}/{name}", timeout=30) as response:
            content = response.read()
    return content.replace(b"\r\n", b"\n") if name.endswith(".py") else content


def prepare(checkout):
    manifest = json.loads((ROOT / "upstream/manifest.json").read_text(encoding="utf-8"))
    for name, rule in manifest["files"].items():
        target = ROOT / name
        if target.is_file() and digest(target.read_bytes()) == rule["sha256"]:
            continue
        inputs = []
        for relative_path, expected in rule["sources"].items():
            content = get_source(relative_path, manifest["commit"], checkout)
            if digest(content) != expected:
                raise ValueError(f"Wrong upstream version for {relative_path}")
            inputs.append(content)
        data = b"".join(inputs)
        if "edits" in rule:
            lines = data.decode("utf-8").splitlines(keepends=True)
            for start, stop, replacement in reversed(rule["edits"]):
                lines[start:stop] = [replacement]
            data = "".join(lines).encode("utf-8")
        if digest(data) != rule["sha256"]:
            raise ValueError(f"Failed to reconstruct {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_bytes(data)
        temporary.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, help="Use a local checkout of the pinned Hipandas revision")
    prepare(parser.parse_args().checkout)
