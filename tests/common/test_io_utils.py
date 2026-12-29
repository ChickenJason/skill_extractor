"""Shared validators must preserve each caller's input contract."""

import json

import pytest
from common.io_utils import unique_fields, validate_sentence_records
from demo_retrieval.core import load_sentences
from embedding.embed_sentences import validate_records as embedding_records
from extract_trf import validate_sources
from helpfulness_inference.runner import _same_inputs
from self_annotator.generate_prompts import validate_records as prompt_records
from trf_interaction.sources import equivalent


def test_duplicate_keys_are_rejected_inside_nested_objects():
    with pytest.raises(ValueError, match="Duplicate configuration key: name"):
        json.loads('{"model":{"name":"a","name":"b"}}', object_pairs_hook=unique_fields)


def test_sentence_entry_points_keep_order_and_discard_extra_fields(tmp_path):
    rows = [{"idx": 2, "sentence": " second "}, {"idx": 1, "sentence": "first"}]
    raw = [{**row, "label": "unused"} for row in rows]
    path = tmp_path / "sentences.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert prompt_records(raw) == rows
    assert embedding_records(raw) == load_sentences(path) == rows[::-1]
    assert list(validate_sources(raw).items()) == [(2, " second "), (1, "first")]
    with pytest.raises(ValueError, match="only idx and sentence"):
        validate_sentence_records(raw, forbid_extra_fields=True)


@pytest.mark.parametrize("bad,record_error,source_error", [
    ({}, TypeError, TypeError),
    ([None], TypeError, TypeError),
    ([{}], ValueError, ValueError),
    ([{"idx": 1}], ValueError, ValueError),
    ([{"sentence": "a"}], ValueError, ValueError),
    ([{"idx": True, "sentence": "a"}], TypeError, ValueError),
    ([{"idx": 1, "sentence": "  "}], ValueError, ValueError),
    ([{"idx": 1, "sentence": "a"}] * 2, ValueError, ValueError),
])
def test_sentence_entry_points_reject_invalid_records(bad, record_error, source_error, tmp_path):
    path = tmp_path / "sentences.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    for validate in (embedding_records, prompt_records):
        with pytest.raises(record_error):
            validate(bad)
    with pytest.raises(source_error):
        validate_sources(bad)
    with pytest.raises(source_error):
        load_sentences(path)


@pytest.mark.parametrize("tag", ["<skill>", "</skill>"])
def test_only_prompt_inputs_forbid_reserved_tags(tag):
    rows = [{"idx": 1, "sentence": tag}]
    assert embedding_records(rows) == rows
    assert validate_sources(rows) == {1: tag}
    with pytest.raises(ValueError, match="reserved inline tag"):
        prompt_records(rows)


def test_nested_number_comparisons_keep_branch_specific_types_and_tolerance():
    assert equivalent({"scores": [1]}, {"scores": [1.0]})
    assert not _same_inputs({"scores": [1]}, {"scores": [1.0]})
    for compare in (equivalent, _same_inputs):
        assert compare([0.0], [1e-12])
        assert not compare([0.0], [1.1e-12])
        assert not compare([1e12], [1e12 + 1.0])
        assert not compare([True], [1])
        assert not compare([1], (1,))
        assert not compare({"a": [1]}, {"a": [1, 2]})
        assert not compare({"a": [1]}, {"b": [1]})
        for number in (float("inf"), float("-inf"), float("nan")):
            assert not compare({"scores": [number]}, {"scores": [number]})
