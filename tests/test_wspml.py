import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes, load_iris

from wspml import MLP, WSPClassifier, WSPRegressor
from wspml.prep import Preprocessor
from wspml.sandbox import run_guarded, static_check

from fake_backend import FakeBackend


def test_mlp_roundtrip_and_validation(tmp_path):
    rng = np.random.default_rng(0)
    net = MLP(W=[rng.normal(size=(4, 3)), rng.normal(size=(2, 4))], b=[np.zeros(4), np.zeros(2)], act="tanh",
              units=[{0: "first"}])
    X = rng.normal(size=(5, 3))
    net.save(tmp_path / "n.npz")
    net2 = MLP.load(tmp_path / "n.npz")
    assert np.allclose(net.forward(X), net2.forward(X))
    assert net2.units[0][0] == "first"
    net.validate(3, 2)
    with pytest.raises(ValueError):
        net.validate(4, 2)
    with pytest.raises(ValueError):
        net.validate(3, 2, max_hidden=2)


def test_preprocessor_numeric_and_categorical():
    df = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "c": ["x", "y", "x", "z"]})
    p = Preprocessor().fit(df)
    Z = p.transform(df)
    assert Z.shape == (4, 1 + 3)
    assert abs(Z[:, 0].mean()) < 1e-9
    assert Z[:, 1:].sum(1).tolist() == [1, 1, 1, 1]


def test_static_check_blocks_fitting_and_harness():
    assert static_check("from sklearn.linear_model import LogisticRegression")
    assert static_check("w = np.linalg.lstsq(X, y)[0]")
    assert static_check("open('/x/harness/val.npz')")
    assert not static_check("import numpy as np\nnet.W[0][1, 2] = 3.0")


def test_run_guarded_timeout(tmp_path):
    (tmp_path / "s.py").write_text("while True: pass\n")
    r = run_guarded(tmp_path / "s.py", tmp_path, timeout=2)
    assert not r.ok and "timed out" in r.reason


def test_run_guarded_has_no_network(tmp_path):
    (tmp_path / "s.py").write_text("import socket\nsocket.create_connection(('1.1.1.1', 80), timeout=3)\n")
    assert "not allowed" in run_guarded(tmp_path / "s.py", tmp_path).reason  # static check
    from wspml.sandbox import _netns_available
    if _netns_available():
        assert not run_guarded(tmp_path / "s.py", tmp_path, check=False).ok  # and no network at runtime


@pytest.fixture
def iris():
    d = load_iris(as_frame=True)
    return d.data, d.target.map(dict(enumerate(d.target_names)))


def test_classifier_end_to_end(tmp_path, iris):
    X, y = iris
    fb = FakeBackend(tries=2)
    clf = WSPClassifier(workdir=str(tmp_path), max_tries=3, verbose=False)
    clf.fit(X, y, description="iris flowers", _backend=fb)
    assert "try 1/3" in fb.outputs[0] and "@@SCORE" in fb.outputs[0]
    assert clf.score(X, y) > 0.85
    p = clf.predict_proba(X)
    assert np.allclose(p.sum(1), 1)
    assert set(clf.predict(X)) <= set(y)
    assert "above its mean" in clf.explain(X.iloc[:1])
    assert len(clf.brew_["tries"]) == 2

    clf.save(tmp_path / "m.npz")
    clf2 = WSPClassifier.load(tmp_path / "m.npz")
    assert np.allclose(clf.predict_proba(X), clf2.predict_proba(X))

    import onnxruntime as ort
    clf.to_onnx(tmp_path / "m.onnx")
    sess = ort.InferenceSession(str(tmp_path / "m.onnx"))
    out = sess.run(None, {"input": X.to_numpy().astype(np.float32)})[0]
    assert np.allclose(out, clf.predict_proba(X), atol=1e-4)


def test_budget_is_enforced(tmp_path, iris):
    X, y = iris
    fb = FakeBackend(tries=3)
    WSPClassifier(workdir=str(tmp_path), max_tries=2, verbose=False).fit(X, y, _backend=fb)
    assert "NO TRIES LEFT" in fb.outputs[2]


def test_forbidden_build_spends_no_try(tmp_path, iris):
    X, y = iris
    fb = FakeBackend(tries=1, source="from sklearn.linear_model import LogisticRegression\n")
    with pytest.raises(RuntimeError, match="no valid try"):
        WSPClassifier(workdir=str(tmp_path), verbose=False).fit(X, y, _backend=fb)
    assert "static check failed" in fb.outputs[0] and "no try was spent" in fb.outputs[0]


def test_regressor_and_finetune(tmp_path):
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    reg = WSPRegressor(workdir=str(tmp_path), verbose=False).fit(X, y, _backend=FakeBackend())
    r2 = reg.score(X, y)
    assert r2 > 0.05
    tuned = reg.finetune(X, y, epochs=30, lr=1e-2)
    assert tuned.history_[-1]["train_loss"] < tuned.history_[0]["train_loss"]
    assert tuned.score(X, y) > r2


def test_small_data_uses_train_as_validation(tmp_path, iris):
    X, y = iris
    idx = np.r_[0:10, 50:60, 100:110]
    clf = WSPClassifier(workdir=str(tmp_path), verbose=False).fit(X.iloc[idx], y.iloc[idx], _backend=FakeBackend())
    assert clf.brew_["small_data"]
