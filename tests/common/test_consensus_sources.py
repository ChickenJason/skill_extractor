"""T17, T26 and T27. Reject content swaps even if row counts are unchanged."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.self_annotator.test_incremental_run import job

from common.consensus import config as rules
from common.io_utils import atomic_write_json, atomic_write_jsonl, load_json, read_jsonl, sha256_file
from common.run_contract import checkpoint_identity
from demo_retrieval import core, snapshot
from embedding.embed_trfs import metadata_path
from trf_inference.core import load_trf_inputs
from tests import test_demo_helpfulness as shared
from tests import test_trf_inference as trf


@pytest.mark.parametrize("fault", ["postprocessing", "missing_audit", "unpublished", "samples"])
def test_s12_retrieval_and_extraction_require_published_annotations(job, tmp_path, fault):
    import extract_trf

    run, root, _ = job
    run()
    path = root / "manifest.json"
    manifest = load_json(path)
    if fault == "samples":
        manifest["settings"]["generation"]["samples"] = 4
        manifest["config_sha256"] = checkpoint_identity(manifest)
    elif fault == "unpublished":
        manifest.update(status="running", publication_status="postprocessing")
    elif fault == "missing_audit":
        manifest["results_sha256"].pop("aggregated/uncertainty_audit.jsonl")
    else:
        manifest.pop(fault)
    atomic_write_json(path, manifest)
    source, decisions = tmp_path / "source.json", root / "selected/decisions.jsonl"
    output = tmp_path / "trf.json"
    with pytest.raises(ValueError, match="cache|published|protocol"):
        extract_trf.run(source, decisions, output)
    with pytest.raises(ValueError, match="cache|published|protocol"):
        core.load_inputs(dict(demo_input=source, query_input=source, decisions=decisions))
    assert not output.exists() and load_json(path) == manifest


@pytest.mark.parametrize("change", ["bytes", "order", "sentence"])
def test_retrieval_and_extraction_bind_the_dataset_to_the_annotation_settings(tmp_path, change):
    import extract_trf

    paths = shared.SharedRetrievalTests().make_fixture(tmp_path)
    source, decisions = paths["demo_input"], paths["decisions"]
    if change == "bytes":
        source.write_bytes(source.read_bytes() + b" ")
    else:
        dataset = load_json(source)
        if change == "order":
            dataset.reverse()
        else:
            dataset[0]["sentence"] = "Changed sentence"
        atomic_write_json(source, dataset)
        # Match the new file digest while retaining the published order and sentences.
        rows = read_jsonl(decisions)
        digest = sha256_file(source)
        for row in rows:
            row["source_sha256"] = digest
        atomic_write_jsonl(decisions, rows)
        shared.publish_decisions(decisions)
    output = tmp_path / "trf.json"
    with pytest.raises(ValueError, match="Example dataset or selected rows differ"):
        extract_trf.run(source, decisions, output)
    with pytest.raises(ValueError, match="Example dataset or selected rows differ"):
        core.load_inputs(paths)
    assert not output.exists()


@pytest.mark.parametrize("rule", ["span_f1", "span_jaccard"])
def test_different_audit_rejected(tmp_path, rule):
    paths = shared.SharedRetrievalTests().make_fixture(tmp_path)
    audit = tmp_path / "evidence.jsonl"
    rows = [{"idx": i, "valid_sample_indexes": list(range(5)),
             "sample_label_ids": {str(k): (["a", "b"] if i == 1 else []) for k in range(5)}}
            for i in (1, 2, 3)]
    atomic_write_jsonl(audit, rows)
    shared.publish_decisions(paths["decisions"], audit)
    paths["uncertainty_audit"] = audit
    core.load_inputs(paths, ranking_rule=rule)
    rows[0]["sample_label_ids"]["1"] = ["a", "c"]
    atomic_write_jsonl(audit, rows)
    with pytest.raises(ValueError, match="evidence.jsonl"):
        core.load_inputs(paths, ranking_rule=rule)


def test_annotation_origin_has_exact_fields_and_rejects_retired_keys(tmp_path):
    from common.provenance import annotation_origin, check_origin

    paths = shared.SharedRetrievalTests().make_fixture(tmp_path)
    manifest = load_json(paths["decisions"].parent.parent / "manifest.json")
    origin = annotation_origin(manifest)
    assert set(origin) == {"run_id", "dataset_id"}
    assert origin == {"run_id": manifest["run_id"], "dataset_id": manifest["settings"]["dataset_id"]}
    check_origin(origin)
    for key in origin:
        with pytest.raises(ValueError, match="source identity"):
            check_origin({k: v for k, v in origin.items() if k != key})
        for invalid in ("", "   ", None, 1):
            with pytest.raises(ValueError, match="source identity"):
                check_origin({**origin, key: invalid})
    for key in ("consensus_schema", "decisions_sha256", "audit_sha256", "input_sha256",
                "selected_count", "selected_indexes_sha256", "selected_sentences_sha256",
                "aggregation", "aggregation_sha256", "unexpected"):
        with pytest.raises(ValueError, match="source identity"):
            check_origin({**origin, key: manifest["settings"].get(key, "0" * 64)})


@pytest.mark.parametrize("name", ["records.json", "selected_vectors.json"])
def test_snapshot_replacement(tmp_path, name):
    paths = shared.SharedRetrievalTests().make_fixture(tmp_path)
    root = tmp_path / "snapshot"
    snapshot.save_snapshot(root, core.load_inputs(paths), sources=paths,
                           parameters={"neighbors": 2, "examples": 2, "ranking_rule": "exact_votes"})
    path = root / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="contents differ"):
        snapshot.load_snapshot(root, paths["query_input"])


@pytest.mark.parametrize("bad", ["schema", "words", "vectors", "model", "dimension", "preprocessing"])
def test_trf_provenance_and_rank_reuse(tmp_path, bad):
    trf.TrfRunTests().make_fixture(tmp_path)
    paths = {key: tmp_path / trf.FIXTURE_PATHS[key] for key in ("trf_input", "trf_embeddings")}
    value = load_json(paths["trf_input"])
    value["trfs"][0]["rank"], value["trfs"][1]["rank"] = 2, 1
    atomic_write_json(paths["trf_input"], value)
    assert load_trf_inputs(paths, 2)["trf_words"] == ["skill", "sql"]
    if bad == "schema":
        value["annotation"]["consensus_schema"] = "old"
    elif bad == "words":
        value["trfs"][0]["word"] = "other"
    elif bad == "vectors":
        paths["trf_embeddings"].write_bytes(b"corrupt")
    else:
        meta = metadata_path(paths["trf_embeddings"])
        assert load_json(meta)["preprocessing"] == "literal_word"
        replacement = "literal-word-v1" if bad == "preprocessing" else "different"
        atomic_write_json(meta, {**load_json(meta), bad: replacement})
    atomic_write_json(paths["trf_input"], value)
    error = "source identity" if bad == "schema" else "TRF vector provenance"
    with pytest.raises(ValueError, match=error):
        load_trf_inputs(paths, 2)


@pytest.mark.parametrize("damage", ["index", "vote"])
def test_t26_check_positions_and_exact_counts_even_with_matching_digest(tmp_path, damage):
    paths = shared.SharedRetrievalTests().make_fixture(tmp_path)
    path = tmp_path / "audit.jsonl"
    rows = [{"idx": i, "valid_sample_indexes": list(range(5)),
             "sample_label_ids": {str(k): (["a", "b"] if i == 1 else []) for k in range(5)}}
            for i in (1, 2, 3)]
    if damage == "index":
        rows[0]["valid_sample_indexes"][-1] = 5
        rows[0]["sample_label_ids"]["5"] = rows[0]["sample_label_ids"].pop("4")
    else:
        rows[0]["sample_label_ids"]["3"] = ["a"]
    atomic_write_jsonl(path, rows)
    shared.publish_decisions(paths["decisions"], path)
    paths["uncertainty_audit"] = path
    with pytest.raises(ValueError, match="positions|exact_votes"):
        core.load_inputs(paths, ranking_rule="span_jaccard")


def test_t14_annotation_to_fusion_without_prebuilt_manifests(job, tmp_path, monkeypatch):
    import extract_trf
    from embedding import embed_trfs
    from embedding.pickle_io import atomic_write_pickle
    from fusion_agent import runner as fusion
    from helpfulness_inference import runner as helpful_baseline
    from trf_inference import runner as trf_baseline
    from tests import test_helpfulness_sampling as hs, test_trf_sampling as ts
    from tests.test_fusion_agent import response

    run, annotation, annotation_client = job
    reads = Mock(wraps=rules.load_consensus_config)
    monkeypatch.setattr(rules, "load_consensus_config", reads)
    run()
    reads.assert_called_once()
    assert len(annotation_client.calls) == 15
    source = tmp_path/"source.json"
    query = tmp_path/"query.json"
    decisions = annotation/"selected/decisions.jsonl"
    words = tmp_path/"trf.json"
    vectors = tmp_path/"trf.pkl"
    reads.reset_mock()
    extracted = extract_trf.run(source, decisions, words)
    reads.assert_called_once()
    assert extracted["trfs"] and extracted["annotation"]["run_id"] == "trial"
    assert set(extracted) == {"mode", "parameters", "corpus", "trfs", "annotation", "inputs"}
    assert extracted["mode"] == "trf"
    assert set(extracted["annotation"]) == {"run_id", "dataset_id"}
    assert extracted["inputs"] == {
        "sentences": str(source.resolve()), "sentences_sha256": sha256_file(source),
        "decisions": str(decisions.resolve()), "decisions_sha256": sha256_file(decisions),
    }
    embedder = Mock()
    vector = [1.] + [0.] * (embed_trfs.DIMENSIONS - 1)
    embedder.embeddings.create.return_value = {"data": [
        {"index": i, "embedding": vector} for i, _ in enumerate(extracted["trfs"])
    ]}
    reads.reset_mock()
    assert embed_trfs.run(words, vectors, client=embedder) == len(extracted["trfs"])
    reads.assert_not_called()
    assert embedder.embeddings.create.call_count == 1
    assert load_json(metadata_path(vectors))["preprocessing"] == "literal_word"

    atomic_write_json(query, [{"idx": 11, "sentence": "Use SQL ."}])
    run(run_id="targets", source=query)
    reads.assert_called_once()
    target_decisions = tmp_path/"runs/targets/selected/decisions.jsonl"
    assert len(annotation_client.calls) == 20
    demos, queries = tmp_path/"demos.pkl", tmp_path/"query.pkl"
    atomic_write_pickle(demos, {i: vector for i in (1, 2, 3)})
    atomic_write_pickle(queries, {11: vector})
    paths = dict(demo_input=source, query_input=query, decisions=decisions,
                 demo_embeddings=demos, query_embeddings=queries)
    for rule in ("exact_votes", "span_f1", "span_jaccard"):
        if rule != "exact_votes":
            paths["uncertainty_audit"] = annotation/"aggregated/uncertainty_audit.jsonl"
        reads.reset_mock()
        data = core.load_inputs(paths, ranking_rule=rule)
        reads.assert_called_once()
        assert data["annotation"] == extracted["annotation"] and len(data["demos"]) == 3
        snap = tmp_path/rule
        reads.reset_mock()
        snapshot.save_snapshot(snap, data, sources=paths, parameters={
            "neighbors": 3, "examples": 3, "ranking_rule": rule,
        })
        saved = snapshot.load_snapshot(snap, query)
        reads.assert_not_called()
        assert saved["manifest"]["annotation"] == data["annotation"]
        assert saved["by_idx"][11] == core.retrieve(data["queries"][0], data, neighbors=3, examples=3)

    credentials = lambda *_: ("offline", "https://example.invalid")
    sources = {}
    for name, baseline, branch, client, flags in (
        ("trf", trf_baseline, ts, ts.SamplingClient,
         ["--retrieval-input", str(snap), "--trf-input", str(words), "--trf-embeddings", str(vectors)]),
        ("helpfulness", helpful_baseline, hs, hs.FakeClient,
         ["--example-set", str(source), "--decisions", str(decisions), "--demo-embeddings", str(demos),
          "--query-embeddings", str(queries), "--ranking-rule", "span_f1"]),
    ):
        monkeypatch.setattr(baseline, "PROJECT_ROOT", tmp_path)
        monkeypatch.setattr(baseline, "require_credentials", credentials)
        monkeypatch.setattr(branch.runner, "PROJECT_ROOT", tmp_path)
        monkeypatch.setattr(branch.sampling_runner, "require_credentials", credentials)
        evidence = ('{"trfs":["SQL"]}' if name == "trf" else {"helpfulness": [
            {"example_id": n, "score": 4, "reason": "Relevant"} for n in range(1, 4)]})
        final = '{"annotated_sentence":"Use <skill>SQL</skill> ."}'
        api = client({i: evidence if i % 2 else final for i in range(1, 13)})
        opts = baseline.parse_args(["--run-id", "base", "--test-set", str(query),
                                    "--query-decisions", str(target_decisions),
                                    "--config", str(tmp_path/"config.json"), *flags])
        reads.reset_mock()
        assert baseline.run(opts, client_factory=lambda **_: api)["statuses"] == {"complete": 1}
        reads.assert_called_once()
        assert [len(messages) for messages in api.messages] == [1, 3]
        assert 'Preliminary annotation: {"has_skill": true, "skills": ["SQL"]}' in api.messages[0][0]["content"]
        root = tmp_path/"output"/baseline.__package__/"base"
        opts = branch.runner.parse_args(["--run-id", "batch", "--variant", "multi_sample",
                                         "--samples", "5", f"--{name}-run", str(root)])
        reads.reset_mock()
        result = branch.runner.run(opts, client_factory=lambda **_: api)
        reads.assert_called_once()
        sources[name] = result["run_root"]
        assert len(api.messages) == 12 and api.messages == api.messages[:2] * 6
        assert result["summary"]["final_sources"] == {"consensus": 1}
        manifest = load_json(Path(sources[name])/"manifest.json")
        assert manifest["settings"]["upstream"]["annotation"] == extracted["annotation"]
        assert manifest["settings"]["upstream"]["query_annotation"]["run_id"] == "targets"
        assert set(manifest["settings"]["upstream"]["query_annotation"]) == {"run_id", "dataset_id"}

    monkeypatch.setattr(fusion, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(fusion, "require_credentials", credentials)
    atomic_write_json(tmp_path/"sources.json", sources)
    judge = Mock()
    judge.chat.return_value = response("Use <skill>SQL</skill> .")
    args = fusion.parse_args(["--run-id", "final", "--sources-config", "sources.json"])
    reads.reset_mock()
    result = fusion.run(args, client_factory=lambda **_: judge)
    reads.assert_called_once()
    assert result["planned_logical_calls"] == judge.chat.call_count == 1
    final, = read_jsonl(tmp_path/"output/fusion_agent/final/predictions.jsonl")
    assert final["idx"] == 11 and final["prediction"] == ts.POSITIVE
