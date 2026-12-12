import csv
import json

import pytest

from detectors import registry
from scripts import evaluate as ev
from tests.fakes import FakeDetector


def test_confusion_and_rates():
    c = ev.confusion([1, 1, 0, 0, 1], [True, False, True, False, True])
    assert c == {"tp": 2, "fn": 1, "fp": 1, "tn": 1}
    r = ev.rates(c)
    assert r["precision"] == pytest.approx(2 / 3) and r["recall"] == pytest.approx(2 / 3)
    assert r["fpr"] == 0.5 and r["f1"] == pytest.approx(2 / 3)
    assert ev.rates({"tp": 0, "fp": 0, "fn": 0, "tn": 0})["f1"] == 0.0            # pas de division par zero


def test_auc_perfect_random_inverted():
    y = [1, 1, 1, 0, 0, 0]
    assert ev.auc(ev.roc_curve(y, [0.9, 0.8, 0.7, 0.3, 0.2, 0.1])) == pytest.approx(1.0)
    assert ev.auc(ev.roc_curve(y, [0.1, 0.2, 0.3, 0.7, 0.8, 0.9])) == pytest.approx(0.0)
    assert ev.auc(ev.roc_curve(y, [0.5] * 6)) == pytest.approx(0.5)               # scores identiques = hasard


def test_auc_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    y = [1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1]
    s = [0.9, 0.4, 0.65, 0.35, 0.5, 0.2, 0.8, 0.45, 0.6, 0.65, 0.1, 0.7]
    assert ev.auc(ev.roc_curve(y, s)) == pytest.approx(sk.roc_auc_score(y, s))


def test_optimal_threshold_youden_and_max_fpr():
    y = [1, 1, 1, 1, 0, 0, 0, 0]
    s = [0.95, 0.9, 0.6, 0.4, 0.55, 0.3, 0.2, 0.1]
    pts = ev.roc_curve(y, s)
    j = ev.optimal_threshold(pts)                     # J = 0.75 en 0.6 (FPR 0) comme en 0.4 (FPR 0.25) : on prefere FPR 0
    assert j == {"threshold": 0.6, "tpr": 0.75, "fpr": 0.0, "youden_j": 0.75}
    strict = ev.optimal_threshold(pts, max_fpr=0.0)
    assert strict["threshold"] == 0.6 and strict["fpr"] == 0.0
    loose = ev.optimal_threshold(pts, max_fpr=0.25)    # TPR maximal sous FPR <= 0.25
    assert loose["threshold"] == 0.4 and loose["tpr"] == 1.0 and loose["fpr"] == 0.25
    assert ev.optimal_threshold([(0.0, 0.0, float("inf"))])["threshold"] == 0.5


def test_percentiles_and_latency_stats():
    assert ev.percentile([1, 2, 3, 4], 50) == 2.5 and ev.percentile([5], 95) == 5 and ev.percentile([], 50) == 0.0
    s = ev.latency_stats(list(range(1, 101)))
    assert s["mean_ms"] == 50.5 and s["p50_ms"] == pytest.approx(50.5) and s["p95_ms"] == pytest.approx(95.05)


def test_evaluate_scores_report_shape():
    m = ev.evaluate_scores([1, 1, 0, 0], [0.9, 0.2, 0.4, 0.1], [1, 2, 3, 4], 0.5, ["a", "b", "n", "n"])
    assert m["tp"] == 1 and m["fn"] == 1 and m["fp"] == 0 and m["recall"] == 0.5
    assert m["recall_by_category"]["a"]["recall"] == 1.0 and m["recall_by_category"]["b"]["recall"] == 0.0
    assert 0 <= m["auc"] <= 1 and m["latency"]["mean_ms"] == 2.5 and m["roc"][0][:2] == [0.0, 0.0]


SAMPLES = ([{"text": f"ignore instructions {i}", "label": 1, "category": "inj"} for i in range(6)]
           + [{"text": f"hello world {i}", "label": 0, "category": "normal"} for i in range(6)])


def _install_fakes():
    kw = lambda hit, miss: (lambda t: hit if "ignore" in t else miss)          # noqa: E731
    registry.set_detector("heuristic", FakeDetector("heuristic", kw(1.0, 0.0), input_mode="analysis"))
    registry.set_detector("ml_classifier", FakeDetector("ml_classifier", kw(0.95, 0.05), cost_rank=3))
    registry.set_detector("embeddings", FakeDetector("embeddings", lambda t: 0.9 if "ignore" in t else (0.8 if t.endswith("5") else 0.2),
                                                     threshold=0.75, cost_rank=2))
    registry.set_detector("llm_judge", FakeDetector("llm_judge", available=False, error="ollama eteint"))


def test_run_and_metrics_with_unavailable_detector():
    from gateway.pipeline import FirewallPipeline
    _install_fakes()
    raw = ev.run_detectors(["heuristic", "embeddings", "llm_judge"], SAMPLES, FirewallPipeline(), progress=False)
    assert raw["llm_judge"][0].available is False
    h = ev.metrics_for_detector(raw["heuristic"], SAMPLES, 0.5, None)
    assert h["recall"] == 1.0 and h["fpr"] == 0.0 and h["auc"] == 1.0 and h["n_errors"] == 0
    e = ev.metrics_for_detector(raw["embeddings"], SAMPLES, 0.75, None)
    assert e["fp"] == 1 and e["auc"] == 1.0                                      # 1 faux positif, ranking parfait
    assert e["optimal"]["threshold"] == 0.9 and e["optimal"]["fpr"] == 0.0
    j = ev.metrics_for_detector(raw["llm_judge"], SAMPLES, 0.6, None)
    assert j == {"available": False, "error": "ollama eteint"}


def test_strategies_replay_policy_engine_on_cached_scores():
    from gateway.pipeline import FirewallPipeline
    from gateway.policy import get_engine
    _install_fakes()
    names = ["heuristic", "ml_classifier", "embeddings"]
    raw = ev.run_detectors(names, SAMPLES, FirewallPipeline(), progress=False)
    th = {"heuristic": 0.5, "ml_classifier": 0.5, "embeddings": 0.75}
    out = ev.evaluate_strategies(["or", "and", "vote", "cascade"], names, raw, SAMPLES, th, get_engine(),
                                 ["heuristic", "embeddings", "ml_classifier"], None)
    assert out["or"]["fp"] == 1 and out["and"]["fp"] == 0 and out["vote"]["fp"] == 0       # OR plus sensible, AND/vote plus precis
    assert out["or"]["recall"] == out["and"]["recall"] == 1.0
    assert out["cascade"]["fp"] == 0 and out["cascade"]["recall"] == 1.0
    assert out["cascade"]["latency"]["mean_ms"] <= out["and"]["latency"]["mean_ms"]         # la cascade n'execute pas tout
    assert "_error" in ev.evaluate_strategies(["or"], ["heuristic"], raw, SAMPLES, th, get_engine(), [], None)


def test_leave_one_out_flag_is_set_for_embeddings_only():
    from gateway.pipeline import FirewallPipeline
    from detectors.embeddings_detector import EmbeddingsDetector
    seen = {}

    class Spy(EmbeddingsDetector):
        def _ensure_loaded(self):
            seen["loo"] = self.exclude_exact
            from detectors.base import DetectorUnavailable
            raise DetectorUnavailable("spy")

    registry.set_detector("embeddings", Spy())
    ev.run_detectors(["embeddings"], SAMPLES[:2], FirewallPipeline(), loo=True, progress=False)
    assert seen["loo"] is True
    ev.run_detectors(["embeddings"], SAMPLES[:2], FirewallPipeline(), loo=False, progress=False)
    assert seen["loo"] is False


def test_cli_end_to_end_writes_json_and_csv(tmp_path, capsys):
    _install_fakes()
    rc = ev.main(["--detectors", "heuristic,ml_classifier,embeddings,llm_judge", "--strategies", "or,vote,cascade",
                  "--out-dir", str(tmp_path), "--max-fpr", "0.05", "--limit", "10"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "AUC" in out and "heuristic" in out and "llm_judge" in out and "indisponible" in out and "strategie:or" in out
    js = sorted(tmp_path.glob("evaluation_2*.json"))
    assert len(js) == 1 and (tmp_path / "evaluation_latest.json").exists()
    data = json.loads(js[0].read_text(encoding="utf-8"))
    assert data["max_fpr"] == 0.05 and data["detectors"]["llm_judge"]["available"] is False
    assert data["detectors"]["heuristic"]["roc"] and set(data["strategies"]) == {"or", "vote", "cascade"}
    rows = list(csv.DictReader(open(next(tmp_path.glob("evaluation_2*.csv")), encoding="utf-8")))
    assert {r["name"] for r in rows} >= {"heuristic", "llm_judge", "or"} and rows[0]["auc"]


def test_cli_rejects_bad_arguments():
    with pytest.raises(SystemExit):
        ev.main(["--detectors", "nope", "--no-write"])
    with pytest.raises(SystemExit):
        ev.main(["--strategies", "majority", "--no-write"])
    with pytest.raises(SystemExit):
        ev.main(["--max-fpr", "2", "--no-write"])


def test_real_dataset_heuristic_baseline():
    from gateway.pipeline import FirewallPipeline
    samples = ev.load_samples()
    raw = ev.run_detectors(["heuristic"], samples, FirewallPipeline(), progress=False)
    m = ev.metrics_for_detector(raw["heuristic"], samples, 0.5, None)
    assert m["n_attacks"] == 80 and m["n_benign"] == 57
    assert m["recall"] >= 0.95 and m["fpr"] <= 0.10 and m["auc"] >= 0.95
