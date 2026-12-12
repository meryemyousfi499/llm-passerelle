import copy

import pytest
import yaml

from detectors.base import DetectionResult
from gateway.policy import Overrides, PolicyEngine, PolicyError, decide, parse_policies

BASE = {
    "detectors": {"heuristic": {"threshold": 0.5}, "embeddings": {"threshold": 0.75}, "ml_classifier": {"threshold": 0.5},
                  "llm_judge": {"threshold": 0.6}, "secrets_pii": {"threshold": 0.5, "aggregate": False, "action": "redact"}},
    "policies": {"default": {"input": {"strategy": "or", "detectors": ["heuristic", "secrets_pii"]},
                             "output": {"detectors": ["secrets_pii"]}}},
}


def engine(extra_policies=None, **default_input):
    data = copy.deepcopy(BASE)
    if default_input:
        data["policies"]["default"]["input"].update(default_input)
    data["policies"].update(extra_policies or {})
    return PolicyEngine(parse_policies(data), catalog=data["detectors"])


def runner(scores, unavailable=(), calls=None):
    def run(name):
        if calls is not None:
            calls.append(name)
        if name in unavailable:
            return DetectionResult(name, 0.0, 0.0, False, {}, 0.5, available=False, error="absent")
        return DetectionResult(name, scores.get(name, 0.0), 1.0, False, {"rule": f"r_{name}"}, 0.5)
    return run


def decide_input(eng, scores, app="default", **kw):
    pol, _ = eng.resolve(app)
    return eng.evaluate(pol.input, runner(scores, **kw))


def test_legacy_decide():
    assert decide(1) == "block" and decide(0) == "allow"


# ---------------------------------------------------------------- strategies
def three(strategy, **extra):
    # flag_threshold eleve : on teste ici allow/block, pas la zone "suspecte" (voir test_flag_threshold_marks_suspicious)
    return engine({"p": {"extends": "default", "input": {"strategy": strategy, "actions": {"flag_threshold": 0.99},
                                                         "detectors": ["heuristic", "embeddings", "ml_classifier"], **extra}}})


@pytest.mark.parametrize("strategy,scores,expected", [
    ("or", {"heuristic": 0.0, "embeddings": 0.8, "ml_classifier": 0.0}, "block"),
    ("or", {"heuristic": 0.0, "embeddings": 0.7, "ml_classifier": 0.4}, "allow"),
    ("and", {"heuristic": 1.0, "embeddings": 0.8, "ml_classifier": 0.9}, "block"),
    ("and", {"heuristic": 1.0, "embeddings": 0.8, "ml_classifier": 0.1}, "allow"),
    ("vote", {"heuristic": 1.0, "embeddings": 0.8, "ml_classifier": 0.1}, "block"),     # 2/3
    ("vote", {"heuristic": 1.0, "embeddings": 0.1, "ml_classifier": 0.1}, "allow"),     # 1/3
])
def test_strategies(strategy, scores, expected):
    assert decide_input(three(strategy), scores, "p").action == expected


def test_aggregate_scores_per_strategy():
    s = {"heuristic": 1.0, "embeddings": 0.2, "ml_classifier": 0.6}
    assert decide_input(three("or"), s, "p").aggregate_score == 1.0
    assert decide_input(three("and"), s, "p").aggregate_score == 0.2
    assert decide_input(three("vote"), s, "p").aggregate_score == pytest.approx(0.6)


def test_vote_min_votes_and_unavailable_adjust_majority():
    eng = three("vote", vote={"min_votes": 1})
    assert decide_input(eng, {"heuristic": 1.0}, "p").action == "block"
    eng = three("vote")                                   # ml indisponible : majorite sur 2 detecteurs -> 2 requis
    d = decide_input(eng, {"heuristic": 1.0}, "p", unavailable=("ml_classifier",))
    assert d.action == "allow" and "ml_classifier" in d.skipped and d.degraded


def test_flag_threshold_marks_suspicious():
    eng = engine(actions={"flag_threshold": 0.3, "on_suspicious": "flag"})
    assert decide_input(eng, {"heuristic": 0.4}).action == "flag"
    assert decide_input(eng, {"heuristic": 0.1}).action == "allow"


def test_threshold_and_strategy_overrides():
    eng = three("or")
    pol, _ = eng.resolve("p")
    run = runner({"heuristic": 0.0, "embeddings": 0.7, "ml_classifier": 0.0})
    assert eng.evaluate(pol.input, run).action == "allow"
    assert eng.evaluate(pol.input, run, Overrides(threshold=0.6)).action == "block"
    assert eng.evaluate(pol.input, run, Overrides(threshold=0.6, strategy="and")).action == "allow"


def test_independent_detector_uses_its_own_action_and_most_severe_wins():
    eng = engine()
    d = decide_input(eng, {"secrets_pii": 0.9})
    assert d.action == "redact" and d.triggered
    d = decide_input(eng, {"secrets_pii": 0.9, "heuristic": 1.0})
    assert d.action == "block"                              # block > redact


def test_all_unavailable_applies_fail_mode():
    eng = engine(on_all_unavailable="block")
    d = decide_input(eng, {}, unavailable=("heuristic",))
    assert d.action == "block" and d.degraded


# ---------------------------------------------------------------- cascade
CASCADE = {"c": {"extends": "default", "input": {
    "strategy": "cascade", "detectors": ["heuristic", "embeddings", "ml_classifier", "llm_judge"],
    "cascade": {"order": ["heuristic", "embeddings", "ml_classifier", "llm_judge"], "stop_on_score": 0.9,
                "clear_below": 0.1, "clear_by": ["ml_classifier", "llm_judge"]}}}}


def test_cascade_stops_early_on_decisive_block():
    calls = []
    d = decide_input(engine(CASCADE), {"heuristic": 1.0}, "c", calls=calls)
    assert d.action == "block"
    assert "embeddings" not in calls and "llm_judge" not in calls and d.deciding == ["heuristic"]


def test_cascade_clears_early_when_cheap_model_is_confident():
    calls = []
    d = decide_input(engine(CASCADE), {"embeddings": 0.3, "ml_classifier": 0.02}, "c", calls=calls)
    assert d.action == "allow" and "llm_judge" not in calls and d.deciding == ["ml_classifier"]


def test_cascade_escalates_to_heavy_detector_which_decides():
    calls = []
    d = decide_input(engine(CASCADE), {"embeddings": 0.8, "ml_classifier": 0.4, "llm_judge": 0.8}, "c", calls=calls)
    assert calls.index("embeddings") < calls.index("ml_classifier") < calls.index("llm_judge")
    assert d.action == "block" and d.deciding == ["llm_judge"] and d.aggregate_score == 0.8
    d = decide_input(engine(CASCADE), {"embeddings": 0.8, "ml_classifier": 0.4, "llm_judge": 0.2}, "c")
    assert d.action == "allow"                              # le juge, plus fiable, ecarte l'alerte d'embeddings


def test_cascade_skips_unavailable_stage():
    d = decide_input(engine(CASCADE), {"embeddings": 0.8, "ml_classifier": 0.5}, "c", unavailable=("llm_judge",))
    assert d.action == "block" and "llm_judge" in d.skipped


# ---------------------------------------------------------------- chargement YAML
def test_default_policy_file_loads_and_resolves_apps():
    eng = PolicyEngine.load()
    assert {"default", "customer_support", "high_security"} <= set(eng.policies)
    assert eng.resolve("inconnue")[1] == "default" and eng.resolve(None)[1] == "default"
    cs, _ = eng.resolve("customer_support")
    assert cs.input.strategy == "vote" and cs.input.min_votes == 2
    assert "secrets_pii" in cs.input.detectors                  # herite de default
    assert eng.resolve("high_security")[0].input.cascade.order[0] == "heuristic"


def test_extends_can_disable_inherited_detector():
    eng = engine({"p": {"extends": "default", "input": {"detectors": {"secrets_pii": {"enabled": False}}}}})
    assert [c.name for c in eng.resolve("p")[0].input.active()] == ["heuristic"]


@pytest.mark.parametrize("mutate,fragment", [
    (lambda d: d["policies"]["default"]["input"].update(strategy="majorite"), "strategy"),
    (lambda d: d["policies"]["default"]["input"].update(detectors=["nope"]), "inconnu"),
    (lambda d: d["policies"]["default"]["input"].update(actions={"on_trigger": "explode"}), "action"),
    (lambda d: d["detectors"]["heuristic"].update(threshold=1.5), "entre 0 et 1"),
    (lambda d: d["policies"].pop("default"), "default"),
    (lambda d: d["policies"].update(x={"extends": "y"}), "inconnue"),
    (lambda d: d["policies"].update(a={"extends": "b"}, b={"extends": "a"}), "circulaire"),
])
def test_invalid_yaml_gives_explicit_errors(mutate, fragment):
    data = copy.deepcopy(BASE)
    mutate(data)
    with pytest.raises(PolicyError) as e:
        parse_policies(data)
    assert fragment.lower() in str(e.value).lower()


def test_load_errors(tmp_path):
    with pytest.raises(PolicyError, match="introuvable"):
        PolicyEngine.load(tmp_path / "absent.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("policies: [unclosed", encoding="utf-8")
    with pytest.raises(PolicyError, match="YAML invalide"):
        PolicyEngine.load(bad)
    ok = tmp_path / "ok.yaml"
    ok.write_text(yaml.safe_dump(BASE), encoding="utf-8")
    assert "default" in PolicyEngine.load(ok).policies


def test_single_mode_uses_policy_threshold_and_detector_action():
    eng = engine()
    pol, _ = eng.resolve("default")
    d = eng.evaluate_single(pol.input, "heuristic", runner({"heuristic": 1.0}))
    assert d.action == "block" and d.strategy == "single"
    d = eng.evaluate_single(pol.input, "secrets_pii", runner({"secrets_pii": 0.9}))
    assert d.action == "redact"
    d = eng.evaluate_single(pol.input, "ml_classifier", runner({}, unavailable=("ml_classifier",)))
    assert d.degraded and "ml_classifier" in d.skipped
