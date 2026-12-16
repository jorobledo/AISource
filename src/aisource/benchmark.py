"""Benchmark workflow template.

Fill in each stage after the dataset, preprocessing, metrics, and first model
have been agreed upon.
"""

from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path
from typing import Any

from .config import find_placeholders, load_config

ERDA_URL = "https://sid.erda.dk"
ERDA_SHARE = "dd7pdnWvOQ"


def load_mcpl(
    names: list[str] | None = None, data_dir: str | Path = "datasets/reference"
) -> dict[str, Any]:
    """Open MCPL files from the public ERDA share, downloading them into ``data_dir`` first.

    ``names`` selects files by name with or without the ``.mcpl``/``.mcpl.gz``
    suffix, e.g. ``["d1b", "odin_wfm"]``; ``None`` selects every MCPL file.
    Files already present are not downloaded again. Returns the opened files
    keyed by name without suffix. Needs the ``mcpl`` extra.
    """

    import mcpl

    listing_url = (
        f"{ERDA_URL}/cgi-sid/ls.py?share_id={ERDA_SHARE}&current_dir=.&flags=r&output_format=json"
    )
    with urllib.request.urlopen(listing_url) as response:
        listing = json.load(response)

    # Recursive listing of the share; keep only MCPL files, keyed by bare name.
    available = {
        entry["name"].removesuffix(".gz").removesuffix(".mcpl"): entry["rel_path"]
        for block in listing
        if block["object_type"] == "dir_listings"
        for directory in block["dir_listings"]
        for entry in directory["entries"]
        if entry["type"] == "file" and entry["name"].endswith((".mcpl", ".mcpl.gz"))
    }
    if names is None:
        selected = list(available)
    else:
        selected = [name.removesuffix(".gz").removesuffix(".mcpl") for name in names]
        unknown = sorted(set(selected) - available.keys())
        if unknown:
            raise ValueError(
                f"not on ERDA: {', '.join(unknown)}; available: {', '.join(sorted(available))}"
            )

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in selected:
        rel_path = available[name]
        target = data_dir / Path(rel_path).name
        if not target.exists():
            # Download to .part, then rename: an interrupted download never looks complete.
            partial = target.with_name(target.name + ".part")
            url = f"{ERDA_URL}/share_redirect/{ERDA_SHARE}/{rel_path}"
            with urllib.request.urlopen(url) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out, 1 << 20)
            partial.rename(target)
        files[name] = mcpl.MCPLFile(target)
    return files


def run_benchmark(config_or_path: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Validate a recipe and mark the future benchmark stages.

    No benchmark is executed yet because the repository intentionally contains
    no model implementations.
    """

    config = (
        load_config(config_or_path)
        if isinstance(config_or_path, str | Path)
        else dict(config_or_path)
    )
    placeholders = find_placeholders(config)
    if placeholders:
        raise ValueError(f"complete the configuration first: {', '.join(placeholders)}")
    if not config["models"]:
        raise NotImplementedError("no models are configured; add the first model later")

    # TODO: Load the declared MCPL dataset.
    # TODO: Create deterministic train/validation/test splits.
    # TODO: Fit preprocessing on the training split only.
    # TODO: Train each registered model.
    # TODO: Generate neutrons and calculate the agreed metrics.
    # TODO: Save a reproducible report and artifacts.
    raise NotImplementedError("benchmark execution has not been implemented yet")
