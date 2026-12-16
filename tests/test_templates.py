from pathlib import Path

import pytest

from aisource.benchmark import run_benchmark
from aisource.config import find_placeholders, load_config

TEMPLATE = Path("configs/benchmark.template.yaml")


def test_benchmark_template_is_valid_yaml():
    config = load_config(TEMPLATE)
    assert config["models"] == []
    assert "experiment.name" in find_placeholders(config)


def test_benchmark_stays_unimplemented_without_models():
    config = load_config(TEMPLATE)
    config["experiment"]["name"] = "test"
    config["experiment"]["description"] = "test"
    config["experiment"]["output_dir"] = "outputs/test"
    config["split"] = {
        "train_fraction": 0.7,
        "validation_fraction": 0.15,
        "test_fraction": 0.15,
    }
    config["preprocessing"] = {
        "log_features": [],
        "normalize": False,
        "weight_handling": "TODO",
    }
    config["metrics"] = {"names": [], "evaluation_samples": 100}
    config["preprocessing"]["weight_handling"] = "ignore"
    with pytest.raises(NotImplementedError, match="no models"):
        run_benchmark(config)


def test_load_mcpl_opens_only_requested_mcpl_files(tmp_path, monkeypatch):
    import io
    import json
    import sys
    import types

    from aisource import benchmark

    entries = [
        {"type": "file", "name": "README.md", "rel_path": "d1b/README.md"},
        {"type": "file", "name": "d1b.mcpl.gz", "rel_path": "d1b/d1b.mcpl.gz"},
        {"type": "file", "name": "odin_wfm.mcpl.gz", "rel_path": "ODIN/odin_wfm.mcpl.gz"},
    ]
    listing = [{"object_type": "dir_listings", "dir_listings": [{"entries": entries}]}]
    requested = []

    def fake_urlopen(url):
        requested.append(url)
        if "ls.py" in url:
            return io.BytesIO(json.dumps(listing).encode())
        return io.BytesIO(b"mcpl")

    monkeypatch.setattr(benchmark.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setitem(sys.modules, "mcpl", types.SimpleNamespace(MCPLFile=lambda path: path))

    files = benchmark.load_mcpl(["odin_wfm.mcpl.gz"], tmp_path)
    assert files == {"odin_wfm": tmp_path / "odin_wfm.mcpl.gz"}
    assert files["odin_wfm"].read_bytes() == b"mcpl"
    assert requested[-1].endswith("/ODIN/odin_wfm.mcpl.gz")

    assert benchmark.load_mcpl(None, tmp_path).keys() == {"d1b", "odin_wfm"}
    assert not any("README" in url for url in requested)

    with pytest.raises(ValueError, match="not on ERDA: nope"):
        benchmark.load_mcpl(["nope"], tmp_path)


def test_plot_mcpl_correlations_fills_the_lower_triangle():
    pytest.importorskip("matplotlib")
    import types

    import matplotlib

    matplotlib.use("Agg")
    import numpy as np

    from aisource.benchmark import plot_mcpl_correlations

    rng = np.random.default_rng(0)
    fields = ["x", "y", "z", "ux", "uy", "uz", "time", "ekin", "weight"]
    blocks = [types.SimpleNamespace(**{f: rng.random(100) for f in fields}) for _ in range(3)]
    source = types.SimpleNamespace(particle_blocks=blocks, rewind=lambda: None)

    fig = plot_mcpl_correlations(source, n_vars=3, n_particles=250)
    visible = [ax for ax in fig.axes if ax.axison]
    assert len(visible) == 6
    assert [ax.get_xlabel() for ax in fig.axes[-3:]] == ["x [cm]", "y [cm]", "z [cm]"]
    assert "first 250 particles" in fig._suptitle.get_text()
    with pytest.raises(ValueError, match="n_vars"):
        plot_mcpl_correlations(source, n_vars=9)
