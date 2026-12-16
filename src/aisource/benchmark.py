"""Benchmark workflow template.

Fill in each stage after the dataset, preprocessing, metrics, and first model
have been agreed upon.
"""

from __future__ import annotations

import json
import shutil
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .config import find_placeholders, load_config
from .metrics import evaluate
from .models import BaseGenerator, Particle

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


MCPL_FEATURES = ["x", "y", "z", "ux", "uy", "uz", "time", "ekin"]
MCPL_LABELS = ["x [cm]", "y [cm]", "z [cm]", "ux", "uy", "uz", "t [ms]", "E [meV]"]


def read_mcpl(mcpl_file: Any, n_particles: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Read the first ``n_particles`` (all if ``None``) of an open MCPL file.

    Returns the ``MCPL_FEATURES`` as columns of an ``(n, 8)`` array, with the
    energy in meV, and the particle weights. The file is rewound afterwards.
    """

    data, weights = [], []
    for block in mcpl_file.particle_blocks:
        columns = [block.x, block.y, block.z, block.ux, block.uy, block.uz, block.time]
        data.append(np.column_stack([*columns, 1e9 * block.ekin]))
        weights.append(block.weight)
        if n_particles is not None and sum(map(len, weights)) >= n_particles:
            break
    mcpl_file.rewind()
    return np.concatenate(data)[:n_particles], np.concatenate(weights)[:n_particles]


def train_models(
    model_classes: dict[str, Callable[[Particle], BaseGenerator]],
    mcpl_files: dict[str, Any],
    n_particles: int | None = 1_000_000,
    validation_fraction: float = 0.1,
    seed: int = 0,
) -> dict[str, dict[str, BaseGenerator]]:
    """Train every model in ``model_classes`` on every MCPL file.

    ``model_classes`` maps a label to a model class or to a constructor with
    settings, e.g. ``{"CFM": partial(ContinuousFlowMatching, steps=10_000)}``.
    Each file's first ``n_particles`` are split at random into training and
    validation particles; each part is then resampled with replacement in
    proportion to the weights, giving unweighted rows with the weighted
    distribution. All models see the same rows. Returns
    ``{label: {file name: trained model}}``.
    """

    # ponytail: resampling repeats heavy particles; pass weights to fit once models take them.
    rng = np.random.default_rng(seed)
    particle = Particle(MCPL_FEATURES, "neutron")
    models: dict[str, dict[str, BaseGenerator]] = {label: {} for label in model_classes}
    for name, mcpl_file in mcpl_files.items():
        data, weights = read_mcpl(mcpl_file, n_particles)
        order = rng.permutation(len(data))
        n_validation = int(len(data) * validation_fraction)
        train, validation = (
            data[rng.choice(rows, size=len(rows), p=weights[rows] / weights[rows].sum())]
            for rows in (order[n_validation:], order[:n_validation])
        )
        for label, model_class in model_classes.items():
            print(f"training {label} on {name}: {len(train):,} rows")
            model = model_class(particle)
            model.fit(train, validation)
            models[label][name] = model
    return models


def evaluate_models(
    models: dict[str, dict[str, BaseGenerator]],
    mcpl_files: dict[str, Any],
    n_neutrons: int = 100_000,
    n_skip: int = 1_000_000,
    seed: int = 17,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Sample ``n_neutrons`` from each trained model and compute ``metrics.evaluate``.

    ``models`` is the output of ``train_models``. The reference for a file is
    ``n_neutrons`` of its particles after the first ``n_skip`` (the training
    particles), resampled in proportion to their weights, and is shared by all
    models. Columns constant in the reference (e.g. z on a scoring plane) are
    left out, since they make the covariance singular. Returns
    ``{label: {file name: metrics}}``.
    """

    rng = np.random.default_rng(seed)
    results: dict[str, dict[str, dict[str, Any]]] = {label: {} for label in models}
    for name, mcpl_file in mcpl_files.items():
        data, weights = read_mcpl(mcpl_file, n_skip + n_neutrons)
        data, weights = data[n_skip:], weights[n_skip:]
        if len(data) < n_neutrons:
            raise ValueError(f"{name} has only {len(data):,} particles after the first {n_skip:,}")
        reference = data[rng.choice(len(data), size=n_neutrons, p=weights / weights.sum())]
        # ponytail: dropping constant columns ignores model error in them; check those separately.
        varying = reference.std(axis=0) > 0
        for label, trained in models.items():
            generated = trained[name].sample(n_neutrons)
            results[label][name] = evaluate(reference[:, varying], generated[:, varying], seed=seed)
    return results


def plot_mcpl_correlations(
    mcpl_file: Any, n_vars: int = 8, n_particles: int = 100_000, title: str = ""
) -> Any:
    """Plot weighted pairwise histograms of the first ``n_vars`` MCPL variables.

    Uses the first ``n_particles`` of ``mcpl_file``. The variables, in order, are
    ``MCPL_LABELS``. The lower triangle of an ``n_vars`` x ``n_vars`` grid holds
    2D histograms with a log colour scale, the diagonal 1D histograms. Returns
    the figure. Needs the ``viz`` extra.
    """

    import matplotlib.pyplot as plt

    if not 1 <= n_vars <= len(MCPL_LABELS):
        raise ValueError(f"n_vars must be between 1 and {len(MCPL_LABELS)}")
    data, weights = read_mcpl(mcpl_file, n_particles)
    data = data[:, :n_vars]

    fig, axes = plt.subplots(
        n_vars, n_vars, figsize=(2 * n_vars, 2 * n_vars), sharex="col", squeeze=False
    )
    for row in range(n_vars):
        for col in range(n_vars):
            ax = axes[row, col]
            if col > row:
                ax.set_axis_off()
                continue
            if col == row:
                ax.hist(data[:, col], bins=50, weights=weights, histtype="step")
            else:
                ax.hist2d(data[:, col], data[:, row], bins=50, weights=weights, norm="log")
                if col == 0:
                    ax.set_ylabel(MCPL_LABELS[row])
                else:
                    ax.tick_params(labelleft=False)
            if row == n_vars - 1:
                ax.set_xlabel(MCPL_LABELS[col])
            else:
                ax.tick_params(labelbottom=False)
    fig.suptitle(f"{title}: first {len(data):,} particles, weighted".lstrip(": "))
    fig.tight_layout()
    return fig


def plot_metrics(results: dict[str, dict[str, dict[str, Any]]]) -> Any:
    """Plot ``evaluate_models`` results as a models x metrics grid of panels.

    Each panel has one point per dataset; panels in a column share the y-axis,
    so models can be compared per metric. Returns the figure. Needs the ``viz``
    extra.
    """

    import matplotlib.pyplot as plt

    labels = list(results)
    names = list(results[labels[0]])
    metrics = list(results[labels[0]][names[0]])
    fig, axes = plt.subplots(
        len(labels),
        len(metrics),
        figsize=(3 * len(metrics), 2.5 * len(labels) + 1),
        sharex=True,
        sharey="col",
        squeeze=False,
    )
    for row, label in enumerate(labels):
        for col, metric in enumerate(metrics):
            ax = axes[row, col]
            ax.plot(names, [results[label][name][metric] for name in names], "o")
            if row == 0:
                ax.set_title(metric)
            if col == 0:
                ax.set_ylabel(label)
    for ax in axes[-1]:
        ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    return fig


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
