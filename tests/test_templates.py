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


def test_train_models_trains_every_model_on_every_file_on_weighted_resamples():
    import types
    from functools import partial

    import numpy as np

    from aisource.benchmark import train_models
    from aisource.models import BaseGenerator

    def fake_file(value):
        fields = {f: np.full(100, value, float) for f in ["y", "z", "ux", "uy", "uz", "time"]}
        x = np.arange(100.0)
        weight = np.where(x < 50, 0.0, 1.0)
        block = types.SimpleNamespace(x=x, ekin=np.ones(100), weight=weight, **fields)
        return types.SimpleNamespace(particle_blocks=[block], rewind=lambda: None)

    class Recorder(BaseGenerator):
        def __init__(self, particle, tag):
            super().__init__(particle, "cpu", None)
            self.tag = tag

        def fit(self, train, validation):
            self.train, self.validation = train, validation

        def sample(self, n):
            return np.zeros((n, self.ndim))

    classes = {"r1": partial(Recorder, tag="t"), "r2": partial(Recorder, tag="u")}
    models = train_models(classes, {"a": fake_file(1.0), "b": fake_file(2.0)})
    assert models.keys() == {"r1", "r2"} and models["r1"].keys() == {"a", "b"}
    assert np.array_equal(models["r1"]["b"].train, models["r2"]["b"].train)
    model = models["r1"]["b"]
    assert model.tag == "t" and model.ndim == 8
    assert model.train.shape == (90, 8) and model.validation.shape == (10, 8)
    assert np.all(model.train[:, 0] >= 50) and np.all(model.validation[:, 0] >= 50)
    assert np.all(model.train[:, 1] == 2.0)
    assert not set(model.train[:, 0]) & set(model.validation[:, 0])


def test_evaluate_models_compares_samples_with_unseen_weighted_particles():
    import types

    import numpy as np

    from aisource.benchmark import evaluate_models

    rng = np.random.default_rng(0)
    n = 600
    fields = {f: rng.normal(size=n) for f in ["y", "ux", "uy", "uz", "time"]}
    x = np.r_[np.full(200, 100.0), rng.normal(size=400)]
    weight = np.r_[np.ones(200), np.where(np.arange(400) < 200, 0.0, 1.0)]
    ekin = 1e-9 * rng.normal(size=n)
    block = types.SimpleNamespace(x=x, z=np.full(n, 5.0), ekin=ekin, weight=weight, **fields)
    source = types.SimpleNamespace(particle_blocks=[block], rewind=lambda: None)
    model = types.SimpleNamespace(sample=lambda k: rng.normal(size=(k, 8)))

    results = evaluate_models({"m": {"a": model}}, {"a": source}, n_neutrons=300, n_skip=200)
    assert set(results["m"]["a"]) >= {"mmd_rbf_squared", "c2st_accuracy", "energy_distance"}
    with pytest.raises(ValueError, match="only 400 particles"):
        evaluate_models({"m": {"a": model}}, {"a": source}, n_neutrons=500, n_skip=200)


def test_plot_metrics_is_a_models_by_metrics_grid():
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from aisource.benchmark import plot_metrics

    metrics = {f"m{i}": float(i) for i in range(7)}
    per_dataset = {"a": metrics, "b": metrics}
    fig = plot_metrics({"CFM": per_dataset, "NSF": per_dataset, "X": per_dataset})
    assert len(fig.axes) == 3 * 7
    assert [ax.get_title() for ax in fig.axes[:7]] == list(metrics)
    assert [ax.get_ylabel() for ax in fig.axes[::7]] == ["CFM", "NSF", "X"]
    assert all(len(ax.lines[0].get_xdata()) == 2 for ax in fig.axes)
