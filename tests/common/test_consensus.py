"""T01–T10, T20–T22 and T31–T32."""

from dataclasses import replace
import json
from unittest.mock import patch

import pytest

from common.consensus import (Sample, aggregate_consensus, aggregation,
                              aggregation_digest, check_consensus, frozen_consensus, load_consensus_config)
from common.consensus import config as rules
from tests.common.consensus_cases import CASES, SENTENCE, prediction

CFG = load_consensus_config()


def vote(rows, idx=1, audit=True):
    return aggregate_consensus(idx=idx, sentence=SENTENCE, samples=rows, total_samples=len(rows),
                               config=CFG["aggregation"], include_audit=audit)


def samples(answers):
    return [Sample(i, prediction(a)) if a is not None else Sample(i, error="request_error")
            for i, a in enumerate(answers)]


@pytest.mark.parametrize("idx", CASES)
def test_examples_and_audit_independence(idx):
    case = CASES[idx]
    rows = samples(case.answers)
    with patch.object(aggregation, "compute_sample_weights",
                      wraps=aggregation.compute_sample_weights) as weights:
        result = vote(rows, idx)
        assert weights.call_count == case.calls
        if case.calls:
            assert set(weights.call_args.args[0]) == {i for i, a in enumerate(case.answers) if a}
        else:
            assert "weight_evidence" not in result.audit
    assert replace(result, audit={}, uncertainty={}) == vote(rows[::-1], idx, False)
    assert result.status == case.status and case.reason in result.reasons
    families = result.audit["families"]
    if case.winner and case.status == "accepted":
        winner = next(s for s in result.accepted_span_details
                      if (s["start"], s["end"]) == case.winner)
        assert winner["accepted_by"] == ("exact_vote" if idx == 901 else "weighted_cluster")
        if idx in (55, 306):
            assert winner["exact_votes"] == 2
            assert len(result.locked_coordinates) == (1 if idx == 55 else 6)
    if idx in (202, 282):
        assert families[0]["support"] == 3
        assert all(c["eligible"] and c["exact_weight"] > 0 for c in families[0]["candidates"])
        assert len(result.accepted_span_details) == 3
    if idx == 282:
        assert families[1]["winner_label_id"] == "span:282:148:168"
    if idx == 904:
        assert [c["eligible"] for c in families[0]["candidates"]] == [True, True, True]


@pytest.mark.parametrize("v,k,status", [
    (0, 0, "abstained"), (1, 1, "abstained"), (2, 2, "abstained"), (5, 1, "negative"),
    (5, 2, "unsolved"), (5, 3, "accepted"), (4, 2, "unsolved"), (4, 3, "accepted"),
    (6, 3, "unsolved"), (6, 4, "accepted"),
])
def test_thresholds(v, k, status):
    result = vote(samples([[(0, 1)]]*k + [[]]*(v-k) + [None]*(6-v)))
    assert result.status == status and not result.weighting_applied
    assert result.existence_consensus["required_support"] == (v*3+4)//5
    assert result.existence_consensus["required_no_skill"] == (v*4+4)//5


def test_split_variant_never_bridges_locks():
    result = vote(samples([[(0, 1), (10, 11)]]*3 + [[(0, 11)]]*2))
    assert result.status == "accepted" and not result.weighting_applied
    assert len(result.audit["explained_variants"][0]["explained_by_label_ids"]) == 2


@pytest.mark.parametrize("bad", [Sample(True, prediction([])), Sample(1, prediction([])),
    Sample(0), Sample(0, prediction([]), "failed"), Sample(0, {"has_skill": 0, "spans": []}),
    Sample(0, prediction([(0, 2), (1, 3)])), Sample(0, prediction([(0, 2)]*2)),
    Sample(0, {"has_skill": True, "spans": [{"text": "0", "start": False, "end": 1}]})])
def test_reject_bad_stored_sample(bad):
    with pytest.raises(ValueError):
        vote([bad, Sample(1, prediction([]))])


@pytest.mark.parametrize("field,value", [("min_valid_samples", True), ("cluster_iou", 1.01),
    ("direct_iou", .4), ("pair_iou", float("nan")), ("min_support_ratio", float("inf")),
    ("unknown", 1), ("min_weighted_support", 0)])
def test_invalid_config(field, value):
    params = {**CFG["aggregation"], field: value}
    with pytest.raises(ValueError):
        aggregation_digest({**CFG, "aggregation": params})
    with pytest.raises(ValueError):
        aggregate_consensus(idx=1, sentence=SENTENCE, samples=samples([[]] * 5),
                            total_samples=5, config=params)


def test_family_only_config_rejects_previous_protocol():
    assert set(CFG) == {"aggregation"}
    assert rules.prepare_aggregation(CFG["aggregation"]).digest == aggregation_digest(CFG)
    assert frozen_consensus() == {**CFG, "aggregation_sha256": rules.sha256_json(CFG)}
    assert "direct_iou" not in CFG["aggregation"]
    assert CFG["aggregation"]["cluster_iou"] == CFG["aggregation"]["pair_iou"] == .1
    aggregation_digest({**CFG, "aggregation": {**CFG["aggregation"], "cluster_iou": .5}})
    for old in ("skill-span-exact-first-v1", "skill-span-exact-first-v2"):
        with pytest.raises(ValueError, match="consensus_schema"):
            check_consensus({**frozen_consensus(), "consensus_schema": old})


def test_reject_extra_consensus_fields_at_read_and_validation(tmp_path):
    config = {**CFG, "consensus_schema": "skill-span-exact-first-v2"}
    path = tmp_path / "consensus.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="configuration fields"):
        rules.validate_consensus_config(config)
    with pytest.raises(ValueError, match="configuration fields"):
        load_consensus_config(path)
    with pytest.raises(ValueError, match="aggregation_sha256"):
        check_consensus({**frozen_consensus(), "aggregation_sha256": "0" * 64})


@pytest.mark.parametrize("bad", [None, [], 1, {"min_valid_samples": 3}])
def test_s14_public_config_requires_complete_objects(bad):
    with pytest.raises(ValueError):
        check_consensus(bad)
    with pytest.raises(ValueError):
        aggregate_consensus(idx=1, sentence=SENTENCE, samples=samples([[]] * 5),
                            total_samples=5, config=bad)


def test_s13_s14_scoped_rules_preserve_json_identity_and_isolate_callers(tmp_path, monkeypatch):
    path = tmp_path / "consensus.json"
    monkeypatch.setattr(rules, "CONFIG", path)
    cfg = {**CFG, "aggregation": {**CFG["aggregation"], "pair_iou": 1}}
    path.write_text(json.dumps(cfg), encoding="utf-8")
    with rules.consensus_scope():
        original = frozen_consensus()
        assert json.loads(json.dumps(original)) == {**cfg, "aggregation_sha256": aggregation_digest(cfg)}
        changed = frozen_consensus()
        changed["aggregation"]["pair_iou"] = True
        with pytest.raises(ValueError):
            check_consensus(changed)
        with pytest.raises(ValueError):
            aggregate_consensus(idx=1, sentence=SENTENCE, samples=samples([[]] * 5),
                                total_samples=5, config=changed["aggregation"])
        changed["aggregation"]["pair_iou"] = 1.0
        changed["aggregation_sha256"] = aggregation_digest(changed)
        with pytest.raises(ValueError):
            check_consensus(changed)
        path.write_text(json.dumps(CFG), encoding="utf-8")
        assert frozen_consensus() == original
        check_consensus(original)
    assert frozen_consensus()["aggregation"] == CFG["aggregation"]
    with pytest.raises(ValueError):
        check_consensus(original)


def test_digest_and_duplicate_config(tmp_path):
    assert aggregation_digest(CFG) == aggregation_digest(dict(reversed(CFG.items())))
    p = tmp_path / "consensus.json"
    p.write_text('{"aggregation": {}, "aggregation": {}}')
    with pytest.raises(ValueError, match="Duplicate"):
        load_consensus_config(p)
