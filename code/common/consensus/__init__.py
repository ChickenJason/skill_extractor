"""Shared consensus API. Business adapters own parsing, fallback and IO."""

from .aggregation import ConsensusResult, aggregate_consensus
from .config import (SCHEMA, aggregation_digest, check_consensus, frozen_consensus,
                     load_consensus_config, validate_consensus_config)
from .samples import Sample, canonical_prediction

__all__ = ["ConsensusResult", "Sample", "aggregate_consensus", "SCHEMA", "aggregation_digest",
           "load_consensus_config", "validate_consensus_config", "canonical_prediction",
           "check_consensus", "frozen_consensus"]
