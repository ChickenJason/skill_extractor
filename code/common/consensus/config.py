"""The only supported aggregation protocol and its frozen identity."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
from types import MappingProxyType

from common.io_utils import require, sha256_json

SCHEMA = "skill-span-exact-first-v1"
CONFIG = Path(__file__).resolve().parents[3] / "config/consensus.json"
RATIOS = {"min_support_ratio", "min_no_skill_ratio", "pair_iou", "cluster_iou",
          "direct_iou", "min_weighted_support"}


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate configuration key: {key}")
        result[key] = value
    return result


def validate_consensus_config(config):
    require(isinstance(config, dict) and set(config) == {"consensus_schema", "aggregation"}
            and config["consensus_schema"] == SCHEMA, f"Expected consensus_schema {SCHEMA}")
    params = config["aggregation"]
    require(isinstance(params, dict) and set(params) == RATIOS | {"min_valid_samples"},
            "Invalid aggregation fields")
    minimum = params["min_valid_samples"]
    require(type(minimum) is int and minimum == 3, "min_valid_samples must be 3")
    for key in RATIOS:
        x = params[key]
        require(type(x) in (int, float) and 0 < x <= 1 and math.isfinite(x),
                f"Invalid aggregation.{key}")
    require(params["min_support_ratio"] > 0.5 and params["min_no_skill_ratio"] > 0.5,
            "Existence votes require a strict majority")
    require(params["cluster_iou"] <= params["direct_iou"], "cluster_iou exceeds direct_iou")
    return config


def load_consensus_config(path=None):
    data = json.loads((path or CONFIG).read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    return validate_consensus_config(data)


@dataclass(frozen=True)
class _Rules:
    raw: MappingProxyType
    thresholds: MappingProxyType
    digest: str

    def matches(self, params):
        # JSON distinguishes true, 1 and 1.0 even though Python compares them equal.
        return (isinstance(params, dict) and params.keys() == self.raw.keys()
                and all(type(params[k]) is type(v) and params[k] == v for k, v in self.raw.items()))


def _prepare_rules(validated):
    raw = dict(validated["aggregation"])
    thresholds = {key: Fraction(str(raw[key])) for key in RATIOS}
    return _Rules(MappingProxyType(raw), MappingProxyType(thresholds), sha256_json(validated))


_PENDING = object()
_active = ContextVar("consensus_rules", default=None)


@contextmanager
def consensus_scope():
    """Share one lazy, immutable snapshot across nested calls in this operation only."""
    if _active.get() is not None:
        yield
        return
    token = _active.set(_PENDING)
    try:
        yield
    finally:
        _active.reset(token)


def current_rules():
    active = _active.get()
    if isinstance(active, _Rules):
        return active
    rules = _prepare_rules(load_consensus_config())
    if active is _PENDING:
        _active.set(rules)
    return rules


def _matching_rules(params):
    active = _active.get()
    if isinstance(active, _Rules) and active.matches(params):
        return active


def prepare_aggregation(params):
    """Reuse exact matches only. Standalone callers can supply their own valid settings."""
    return _matching_rules(params) or _prepare_rules(
        validate_consensus_config({"consensus_schema": SCHEMA, "aggregation": params}))


def aggregation_digest(settings):
    require(isinstance(settings, dict), "Expected consensus settings object")
    config = {k: settings.get(k) for k in ("consensus_schema", "aggregation")}
    if config["consensus_schema"] == SCHEMA and (rules := _matching_rules(config["aggregation"])):
        return rules.digest
    return sha256_json(validate_consensus_config(config))


def frozen_consensus():
    rules = current_rules()
    return {"consensus_schema": SCHEMA, "aggregation": dict(rules.raw), "aggregation_sha256": rules.digest}


def check_consensus(settings):
    digest = aggregation_digest(settings)
    require(settings.get("aggregation_sha256") == digest == current_rules().digest,
            "Consensus configuration or aggregation_sha256 differs. Rebuild with a new run-id.")
