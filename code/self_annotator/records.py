"""Check identity at the boundary between sampling, replay and publication."""

from common.run_contract import bind_checkpoint, checked_checkpoint, require_run, valid_digest
from common.io_utils import (append_jsonl, atomic_write_jsonl, jsonl_sha256, require,
                             sha256_json, utc_now)
from common.io_utils import indexed, load_json, read_jsonl, read_recoverable_jsonl, sha256_file
from self_annotator.parse_answers import PARSER_VERSION
from self_annotator.consensus import AGGREGATION_OUTPUT_VERSION, VOTE_BASIS


def frozen_records(root, manifest):
    path = root / "prompts/records.json"
    return load_json(path)[:manifest["settings"]["limit"]]


def request_group_status(samples):
    """Classify a sampling attempt for retry, independently of parsing and voting."""
    statuses = {sample["status"] for sample in samples}
    if statuses == {"ok"}:
        return "complete"
    return "partial_failed" if "ok" in statuses else "failed"


class AttemptLog:
    """Immutable slot attempts. A snapshot is only a deterministic projection of these rows."""

    def __init__(self, root, manifest, prompts):
        self.path = root / "raw/sample_attempts.jsonl"
        self.snapshot = root / "raw/responses.jsonl"
        self.manifest = manifest
        self.prompts = indexed(list(prompts), "Frozen self-annotation prompts")
        settings = manifest["settings"]
        require(len(prompts) == settings["selected_count"]
                and sha256_json(list(self.prompts)) == settings["selected_indexes_sha256"]
                and sha256_json(sorted((r["idx"], r["sentence"]) for r in prompts))
                == settings["selected_sentences_sha256"], "Frozen sentence identity differs")
        self.latest = {}
        self.created = {}
        self.prompt_text = {}
        self.digests = []
        self.tokens = 0
        self.targets = {}

    def pending(self):
        for idx in self.prompts:
            for pos in range(5):
                row = self.latest.get((idx, pos))
                if row is None or row["sample"]["status"] == "failed":
                    yield [idx, pos, row["attempt_no"] + 1 if row else 1]

    def begin(self):
        rounds = self.manifest.setdefault("rounds", [])
        targets = list(self.pending())
        rounds.append({"start": len(self.digests), "targets": targets})
        self.targets = {(i, p): a for i, p, a in targets}
        self.manifest["checkpoint_progress"] = self.progress()

    def progress(self):
        return {"count": len(self.digests), "prefix_sha256": sha256_json(self.digests),
                "rounds_sha256": sha256_json(self.manifest["rounds"]),
                "positions": [[row.get("attempt_no", 0), int(row.get("sample", {}).get("status") == "ok")]
                              for idx in self.prompts for p in range(5)
                              for row in [self.latest.get((idx, p), {})]]}

    def _apply(self, row, number, *, append=False):
        data = checked_checkpoint(row.copy(), self.manifest["config_sha256"], "self_annotation")
        idx, pos, attempt = data.get("idx"), data.get("sample_index"), data.get("attempt_no")
        sample = data.get("sample")
        require(all(type(x) is int for x in (idx, pos, attempt, data.get("round"))) and
                data["round"] == number and self.targets.get((idx, pos)) == attempt
                and data.get("run_id") == self.manifest["run_id"]
                and data.get("sentence") == self.prompts[idx]["sentence"]
                and isinstance(data.get("prompt"), str) and data["prompt"].strip()
                and isinstance(data.get("created_at"), str) and isinstance(sample, dict)
                and type(sample.get("sample_index")) is int and sample["sample_index"] == pos,
                f"Invalid or duplicate raw attempt at idx={idx}")
        ok = sample.get("status") == "ok"
        require((ok and isinstance(sample.get("content"), str) and sample.get("error") is None)
                or (sample.get("status") == "failed" and sample.get("content") is None
                    and isinstance(sample.get("error"), dict)), f"Invalid raw status at idx={idx}")
        tokens = sample.get("usage", {}).get("total_tokens", 0)
        require(type(tokens) is int and tokens >= 0, "Invalid token count")
        if append:
            append_jsonl(self.path, row)
        self.tokens += tokens
        self.digests.append(row["checkpoint_sha256"])
        self.latest[idx, pos] = data
        self.created[idx] = data["created_at"]
        self.prompt_text[idx] = data["prompt"]
        del self.targets[idx, pos]

    def commit(self, idx, sample):
        pos = sample["sample_index"]
        number = len(self.manifest["rounds"])
        row = dict(idx=idx, sample_index=pos, attempt_no=self.targets[idx, pos], round=number,
                   run_id=self.manifest["run_id"], sentence=self.prompts[idx]["sentence"],
                   sample=sample, prompt=self.prompts[idx]["prompt"], created_at=utc_now())
        self._apply(bind_checkpoint(row, self.manifest["config_sha256"], "self_annotation"),
                    number, append=True)

    def replay(self, *, repair=False):
        phase = self.manifest["publication_status"]
        progress = self.manifest.get("checkpoint_progress")
        rounds = self.manifest.get("rounds")
        require(isinstance(rounds, list) and rounds and isinstance(progress, dict)
                and type(progress.get("count")) is int, "Missing attempt progress")
        rows, fix = read_recoverable_jsonl(self.path)
        count = progress["count"]
        require(0 <= count <= len(rows) and (phase == "collecting" or count == len(rows)),
                "Missing or regressed raw checkpoint progress")
        for number, plan in enumerate(rounds, 1):
            expected = {"start": len(self.digests), "targets": list(self.pending())}
            require(sha256_json(plan) == sha256_json(expected), "Inconsistent attempt round")
            self.targets = {(i, p): a for i, p, a in plan["targets"]}
            stop = rounds[number]["start"] if number < len(rounds) else len(rows)
            require(type(stop) is int and len(self.digests) <= stop <= len(rows),
                    "Invalid attempt round boundary")
            for row in rows[len(self.digests):stop]:
                self._apply(row, number)
                if len(self.digests) == count:
                    require(sha256_json(self.progress()) == sha256_json(progress),
                            "Inconsistent raw checkpoint progress")
        if not count:
            require(sha256_json(progress) == sha256_json({
                "count": 0, "prefix_sha256": sha256_json([]), "rounds_sha256": sha256_json(rounds),
                "positions": [[0, 0]] * (5 * len(self.prompts))}), "Invalid initial progress")
        if phase != "collecting":
            check_artifact(self.path, self.manifest.get("attempts_sha256"))
            require(not self.targets, "Missing committed positions")
            answers = list(self.records().values())
            require(jsonl_sha256(answers) == self.manifest.get("raw_sha256"),
                    "Raw snapshot differs from attempt log")
            if self.snapshot.is_file() or not repair:
                check_artifact(self.snapshot, self.manifest["raw_sha256"])
            else:
                atomic_write_jsonl(self.snapshot, answers)
        elif repair:
            fix()
        return self

    def records(self):
        require(not self.targets, "Uncommitted sample positions")
        results = {}
        for idx, prompt in sorted(self.prompts.items()):
            samples = [self.latest[idx, pos]["sample"] for pos in range(5)]
            results[idx] = {**prompt, "prompt": self.prompt_text[idx], "run_id": self.manifest["run_id"],
                            "model": self.manifest["settings"]["model"]["name"],
                            "status": request_group_status(samples),
                            "created_at": self.created[idx], "samples": samples}
        return results


def annotation_source(path):
    """Read completed decisions for retrieval. Publication checks belong to the validator."""
    manifest = load_json(path.parent.parent / "manifest.json")
    verify_publication(manifest)
    if not path.is_file():
        raise FileNotFoundError(f"Missing self-annotation decisions: {path}")
    return manifest, checked_decisions(path, manifest)


def check_reference(paths, manifest):
    settings = manifest["settings"]
    reference = load_json(paths.raw / "source_reference.json")
    require(reference.get("network_called") is False
            and type(reference.get("source_record_count")) is int
            and reference["source_record_count"] == settings["selected_count"]
            and all(reference.get(key) == settings[key] for key in (
                "source_run_id", "source_raw_sha256", "source_manifest_sha256", "source_attempts_sha256")),
            "Derived source reference differs from manifest")


def check_artifact(path, digest):
    if not path.is_file() or sha256_file(path) != digest:
        raise ValueError(f"File differs from the published run: {path.name}")


ARTIFACTS = {
    "aggregation_audit_sha256": "aggregated/aggregation_audit.jsonl",
    "parsed_sha256": "parsed/samples.jsonl",
    "consensus_sha256": "aggregated/consensus.jsonl",
    "audit_sha256": "aggregated/uncertainty_audit.jsonl",
    "decisions_sha256": "selected/decisions.jsonl",
    "annotations_sha256": "selected/annotations.json",
}


def published_hashes(paths):
    return {key: sha256_file(paths.root / name) for key, name in ARTIFACTS.items()}


def checked_decisions(path, manifest, audit=None):
    settings = manifest.get("settings", {})
    if not path.is_file() or sha256_file(path) != manifest.get("decisions_sha256"):
        raise ValueError("Decisions differ from the published self-annotation run")
    if audit is not None and (not audit.is_file() or sha256_file(audit) != manifest.get("audit_sha256")):
        raise ValueError("Uncertainty audit differs from the published self-annotation run")
    rows = read_jsonl(path)
    if len(indexed(rows, "Selected decisions")) != settings.get("selected_count"):
        raise ValueError("Decision count differs from the run manifest")
    if (not settings.get("dataset_id") or not settings.get("input_sha256")
            or any(not isinstance(r.get("sentence"), str) or r.get("record_id") != str(r["idx"])
                   or r.get("dataset_id") != settings["dataset_id"]
                   or r.get("source_sha256") != settings["input_sha256"] for r in rows)):
        raise ValueError("Selected decisions do not carry the run identity contract")
    require(sha256_json(sorted((r["idx"], r["sentence"]) for r in rows))
            == settings["selected_sentences_sha256"], "Decision sentences differ from selected input")
    return rows


def _checked_cache(manifest):
    cache = manifest.get("postprocessing")
    require(isinstance(cache, dict) and cache.get("vote_basis") == VOTE_BASIS and
            cache.get("parser_version") == PARSER_VERSION and
            cache.get("aggregation_output_version") == AGGREGATION_OUTPUT_VERSION and
            cache.get("aggregation_sha256") == manifest["settings"]["aggregation_sha256"] and
            manifest.get("cache_sha256") == sha256_json(cache) and
            isinstance(cache.get("files"), dict) and isinstance(cache.get("responses"), dict) and
            isinstance(cache.get("result"), dict), "Invalid postprocessing cache")
    return cache


def check_resume_manifest(manifest):
    if isinstance(manifest, dict) and manifest.get("publication_status") == "published":
        verify_publication(manifest)
    else:
        require_run(manifest, "self_annotation")
        # A retry may carry the previous cache. First publication has none yet.
        if "postprocessing" in manifest or "cache_sha256" in manifest:
            _checked_cache(manifest)
    return manifest


def verify_publication(manifest):
    from self_annotator.config import ANNOTATION_SCHEMA
    require_run(manifest, "self_annotation")
    settings = manifest["settings"]
    require(settings.get("annotation_schema") == ANNOTATION_SCHEMA and
            settings.get("parser") == PARSER_VERSION and
            manifest.get("publication_status") == "published" and
            all(valid_digest(manifest.get(k)) for k in ARTIFACTS),
            "Missing published self-annotation evidence")
    if manifest["run_kind"] == "offline_reaggregation":
        return
    cache = _checked_cache(manifest)
    files = cache["files"]
    required = {**ARTIFACTS, "raw_sha256": "raw/responses.jsonl",
                "attempts_sha256": "raw/sample_attempts.jsonl"}
    require(set(files) == {*required.values(), "selected/summary.json"} and
            valid_digest(files["selected/summary.json"]) and
            valid_digest(manifest.get("raw_sha256")) and valid_digest(manifest.get("attempts_sha256")) and
            all(manifest[key] == files[name] for key, name in required.items()) and
            len(cache["responses"]) == settings["selected_count"] and
            cache["result"].get("run_id") == manifest["run_id"] and
            cache["result"].get("decisions_sha256") == manifest["decisions_sha256"],
            "Publication cache differs from manifest")
