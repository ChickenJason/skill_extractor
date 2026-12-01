"""Offline acceptance tests for synchronous, cumulative two-branch interaction."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

CODE_ROOT = Path(__file__).resolve().parents[1] / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.io_utils import atomic_write_json, atomic_write_jsonl, load_json, read_jsonl
from common.skill_spans import parse_response_with_reconstruction
from bidirectional_interaction import runner
from bidirectional_interaction.prompts import BRANCHES, MAINLINE, prediction_payload


SENTENCE = "Use SQL and Python ."
ANSWERS = [
    '{"annotated_sentence":"Use <skill>SQL</skill> and Python ."}',
    '{"annotated_sentence":"Use SQL and <skill>Python</skill> ."}',
    '{"annotated_sentence":"Use <skill>SQL</skill> and <skill>Python</skill> ."}',
    '{"annotated_sentence":"Use SQL and Python ."}',
]


def prediction(content):
    return parse_response_with_reconstruction("stage3", content, SENTENCE)[0]


def make_sources(root, count=1):
    roots = {}
    for branch_index, branch in enumerate(BRANCHES):
        directory = root / branch
        settings = {
            "model": {"name": branch + "-model", "enable_thinking": False, "structured_output": True},
            "generation": {"temperature": branch_index * .5, "max_tokens": 1024 + branch_index,
                           "timeout_seconds": 120., "max_retries": 2},
        }
        atomic_write_json(directory / "manifest.json", {"run_id": branch, "compatibility": settings})
        rows = {key: [] for key in ("predictions", "statuses", "process", "prompts")}
        snapshots = []
        for idx in range(1, count + 1):
            prompts = {f"stage{i}": f"PRIVATE {branch} idx={idx} actual-stage{i}" for i in (1, 2, 3)}
            raw = {f"stage{i}": {"content": f"PRIVATE {branch} response{i}"} for i in (1, 2)}
            raw["stage3"] = {"content": ANSWERS[branch_index]}
            rows["predictions"].append({"idx": idx, "sentence": SENTENCE,
                                        "prediction": prediction(ANSWERS[branch_index])})
            rows["statuses"].append({"idx": idx, "status": "complete", "error": None})
            rows["process"].append({"idx": idx, "responses": raw})
            rows["prompts"].append({"idx": idx, "prompts": prompts})
            snapshots.append({"idx": idx, "sentence": SENTENCE, "prompts": {
                **prompts, "stage3": prompts["stage3"] if branch == "trf" else "UNUSED TEMPLATE"}})
        for name, records in rows.items():
            atomic_write_jsonl(directory / f"{name}.jsonl", records)
        atomic_write_json(directory / "prompts/records.json", snapshots)
        roots[branch] = directory
    return roots


class Client:
    def __init__(self, branch, actions=None):
        self.branch, self.actions = branch, actions or {}
        self.messages, self.parameters = [], []

    def chat(self, messages, **kwargs):
        self.messages.append(deepcopy(messages))
        self.parameters.append(kwargs)
        action = self.actions.get(len(self.messages), ANSWERS[BRANCHES.index(self.branch)])
        if isinstance(action, BaseException):
            raise action
        return {"content": action}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    roots = make_sources(tmp_path / "sources")
    monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: ("fake-secret", "https://invalid.local"))
    clients = {branch: Client(branch) for branch in BRANCHES}
    factory_calls = []
    def factory(**kwargs):
        factory_calls.append(kwargs)
        return clients[kwargs["settings"].chat_model.removesuffix("-model")]
    return roots, clients, factory, factory_calls


def args(roots=None, *extra):
    cli = ["--run-id", "experiment"]
    if roots:
        cli += ["--trf-run", str(roots["trf"]), "--helpfulness-run", str(roots["helpfulness"])]
    return runner.parse_args([*cli, *extra])


def root_of(result):
    return Path(result.get("run_root", result.get("preview_root")))


def change_rows(path, edit):
    rows = read_jsonl(path)
    edit(rows)
    atomic_write_jsonl(path, rows)


def test_synchronous_answers_private_cumulative_histories_and_mainline(setup, monkeypatch):
    roots, clients, factory, factories = setup
    clients["trf"].actions = {1: ANSWERS[2], 2: ANSWERS[3], 3: ANSWERS[0]}
    clients["helpfulness"].actions = {1: ANSWERS[3], 2: ANSWERS[1], 3: ANSWERS[2]}
    result = runner.run(args(roots, "--interaction-rounds", "3"), client_factory=factory)
    assert result["planned_logical_calls"] == 6 and not result["has_errors"]
    root = root_of(result)
    snapshot = load_json(root / "input_snapshot.json")["records"][0]
    steps = read_jsonl(root / "checkpoints.jsonl")[0]["rounds"]
    previous = {branch: snapshot["branches"][branch]["prediction"] for branch in BRANCHES}
    for i in range(3):
        for branch, peer in (("trf", "helpfulness"), ("helpfulness", "trf")):
            messages = clients[branch].messages[i]
            assert len(messages) == 7 + 2 * i
            assert messages[:6] == snapshot["branches"][branch]["history"]
            assert f"PRIVATE {peer}" not in json.dumps(messages)
            assert "UNUSED TEMPLATE" not in json.dumps(messages)
            assert MAINLINE in messages[-1]["content"]
            own = json.dumps(prediction_payload(SENTENCE, previous[branch]))
            other = json.dumps(prediction_payload(SENTENCE, previous[peer]))
            assert f"Your previous prediction:\n{own}" in messages[-1]["content"]
            assert f"Other branch ({peer}) previous prediction:\n{other}" in messages[-1]["content"]
            if i:
                assert messages[:-2] == clients[branch].messages[i - 1]
                assert messages[-2]["content"] == steps[i - 1][branch]["content"]
        previous = {branch: steps[i][branch]["prediction"] for branch in BRANCHES}
    for i, branch in enumerate(BRANCHES):
        assert all(parameters == {"temperature": i * .5, "max_tokens": 1024 + i}
                   for parameters in clients[branch].parameters)
        assert read_jsonl(root / branch / "predictions.jsonl")[0]["prediction"] == previous[branch]
    assert len(factories) == 2
    assert len(read_jsonl(root / "rounds.jsonl")) == 3
    assert "actual-stage3" in clients["helpfulness"].messages[0][4]["content"]
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Completed resume calls credentials"))
    assert runner.run(args(None, "--resume"))["status"] == "completed"


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("round_number", [1, 2, 3])
@pytest.mark.parametrize("kind", ["request", "format"])
def test_single_branch_failure_resumes_frozen_input_only(setup, branch, round_number, kind):
    roots, clients, factory, _ = setup
    clients[branch].actions[round_number] = (RuntimeError("fake-secret unavailable")
                                           if kind == "request" else '{"annotated_sentence":"rewritten"}')
    result = runner.run(args(roots, "--interaction-rounds", "3"), client_factory=factory)
    root = root_of(result)
    assert result["has_errors"]
    assert all(len(client.messages) == round_number for client in clients.values())
    assert len(read_jsonl(root / "rounds.jsonl")) == round_number - 1
    assert read_jsonl(root / "trf/predictions.jsonl")[0]["prediction"] is None
    assert "fake-secret" not in (root / "checkpoints.jsonl").read_text(encoding="utf-8")
    failed_messages = deepcopy(clients[branch].messages[-1])
    for directory in roots.values():
        (directory / "manifest.json").unlink()
        (directory / "process.jsonl").unlink()
    for key in BRANCHES:
        clients[key] = Client(key)
    result = runner.run(args(None, "--resume"), client_factory=factory)
    assert not result["has_errors"]
    assert clients[branch].messages[0] == failed_messages
    assert len(clients[branch].messages) == 4 - round_number
    peer = next(key for key in BRANCHES if key != branch)
    assert len(clients[peer].messages) == 3 - round_number
    assert "rewritten" not in json.dumps([client.messages for client in clients.values()])


@pytest.mark.parametrize("persisted", [1, 2, 3, 5, 6])
@pytest.mark.parametrize("after_commit", [False, True])
def test_interruption_on_each_side_preserves_only_durable_responses(setup, monkeypatch, persisted, after_commit):
    roots, clients, factory, _ = setup
    write = runner.atomic_write_jsonl
    interrupted = False
    def crash(path, rows):
        nonlocal interrupted
        successful = (sum(step[b]["status"] == "complete" for row in rows
                          for step in row["rounds"] for b in BRANCHES)
                      if path.name == "checkpoints.jsonl" else -1)
        if successful == persisted and not interrupted:
            interrupted = True
            if after_commit:
                write(path, rows)
            raise KeyboardInterrupt()
        write(path, rows)
    monkeypatch.setattr(runner, "atomic_write_jsonl", crash)
    with pytest.raises(KeyboardInterrupt):
        runner.run(args(roots, "--interaction-rounds", "3"), client_factory=factory)
    monkeypatch.setattr(runner, "atomic_write_jsonl", write)
    for branch in BRANCHES:
        clients[branch] = Client(branch)
    result = runner.run(args(None, "--resume"), client_factory=factory)
    assert not result["has_errors"]
    assert sum(len(client.messages) for client in clients.values()) == 6 - persisted + (not after_commit)
    assert len(read_jsonl(root_of(result) / "rounds.jsonl")) == 3


def test_invalid_source_is_skipped_and_other_queries_continue(setup):
    roots, clients, factory, _ = setup
    make_sources(roots["trf"].parent, count=3)
    change_rows(roots["helpfulness"] / "statuses.jsonl",
                lambda rows: rows[1].update(status="request_error", error={"message": "source failed"}))
    clients["trf"].actions[1] = RuntimeError("query 1 failed")
    result = runner.run(args(roots, "--interaction-rounds", "2"), client_factory=factory)
    statuses = read_jsonl(root_of(result) / "statuses.jsonl")
    assert [row["status"] for row in statuses] == ["request_error", "skipped_source_invalid", "complete"]
    assert [row["completed_rounds"] for row in statuses] == [0, 0, 2]
    assert len(clients["trf"].messages) == len(clients["helpfulness"].messages) == 3


def test_agreement_does_not_stop_early(setup):
    roots, clients, factory, _ = setup
    clients["helpfulness"].actions = {i: ANSWERS[0] for i in range(1, 4)}
    result = runner.run(args(roots, "--interaction-rounds", "3"), client_factory=factory)
    assert len(clients["trf"].messages) == len(clients["helpfulness"].messages) == 3
    assert all(row["agrees"] for row in read_jsonl(root_of(result) / "rounds.jsonl"))


def test_preview_default_round_count_and_prepared_run_without_credentials(setup, monkeypatch):
    roots, _, factory, _ = setup
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Preview credentials"))
    preview = runner.run(args(roots), preview=True)
    assert preview["interaction_rounds"] == 1 and preview["planned_logical_calls"] == 2
    assert not preview["has_errors"]
    assert ".previews" in root_of(preview).parts
    steps = read_jsonl(root_of(preview) / "checkpoints.jsonl")[0]["rounds"]
    assert all(MAINLINE in steps[0][branch]["prompt"] for branch in BRANCHES)
    def missing(*_args, **_kwargs):
        raise ValueError("Missing credentials")
    monkeypatch.setattr(runner, "require_credentials", missing)
    with pytest.raises(ValueError, match="Missing credentials"):
        runner.run(args(roots), client_factory=factory)
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: ("fake-secret", "https://invalid.local"))
    assert not runner.run(args(None, "--resume"), client_factory=factory)["has_errors"]


def test_all_invalid_sources_need_no_credentials_or_client(setup, monkeypatch):
    roots, clients, factory, _ = setup
    change_rows(roots["trf"] / "statuses.jsonl",
                lambda rows: rows[0].update(status="pending"))
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("No eligible queries"))
    result = runner.run(args(roots), client_factory=factory)
    assert result["statuses"] == {"skipped_source_invalid": 1}
    assert result["has_errors"] and result["planned_logical_calls"] == 0
    assert not any(client.messages for client in clients.values())


@pytest.mark.parametrize("malformed", [None, "not JSON", "[]", '{"annotated_sentence":3}'])
def test_malformed_model_content_becomes_resumable_format_error(setup, malformed):
    roots, clients, factory, _ = setup
    clients["trf"].actions[1] = malformed
    result = runner.run(args(roots), client_factory=factory)
    status = read_jsonl(root_of(result) / "statuses.jsonl")[0]
    assert status["status"] == "format_error" and status["completed_rounds"] == 0
    assert status["branches"]["helpfulness"]["status"] == "complete"


@pytest.mark.parametrize("damage", ["sentence", "duplicate", "missing_prompt", "missing_stage3", "span", "tags"])
def test_bad_sources_fail_before_writes_or_calls(setup, damage):
    roots, clients, factory, _ = setup
    peer = roots["helpfulness"]
    if damage == "sentence":
        change_rows(peer / "predictions.jsonl", lambda rows: rows[0].update(sentence="Different"))
    elif damage == "duplicate":
        change_rows(peer / "statuses.jsonl", lambda rows: rows.append(deepcopy(rows[0])))
    elif damage == "missing_prompt":
        (peer / "prompts.jsonl").unlink()
    elif damage == "missing_stage3":
        change_rows(peer / "prompts.jsonl", lambda rows: rows[0]["prompts"].update(stage3=None))
    elif damage == "span":
        change_rows(peer / "predictions.jsonl", lambda rows: rows[0]["prediction"]["spans"][0].update(start=0))
    else:
        for directory in roots.values():
            change_rows(directory / "predictions.jsonl", lambda rows: rows[0].update(
                sentence="literal <skill> text", prediction={"has_skill": False, "spans": []}))
    with pytest.raises((ValueError, FileNotFoundError)):
        runner.run(args(roots), client_factory=factory)
    assert not (runner.PROJECT_ROOT / "output/bidirectional_interaction/experiment").exists()
    assert not any(client.messages for client in clients.values())


@pytest.mark.parametrize("extra", [("--interaction-rounds", "2"), ("--limit", "1"), ("--trf-run", "elsewhere")])
def test_resume_conflicts_do_not_modify_outputs(setup, extra):
    roots, _, factory, _ = setup
    result = runner.run(args(roots), client_factory=factory)
    root = root_of(result)
    before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="conflict"):
        runner.run(args(None, "--resume", *extra), client_factory=factory)
    assert before == {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("damage", ["prompt", "prediction", "status", "idx", "version"])
def test_damaged_checkpoints_rejected_before_calls(setup, damage):
    roots, clients, factory, _ = setup
    result = runner.run(args(roots), client_factory=factory)
    root = root_of(result)
    if damage == "version":
        manifest = load_json(root / "manifest.json")
        manifest["prompt_version"] = "skill-bidirectional-v1-cumulative-three-stage-anchor"
        atomic_write_json(root / "manifest.json", manifest)
    else:
        rows = read_jsonl(root / "checkpoints.jsonl")
        slot = rows[0]["rounds"][0]["trf"]
        if damage == "prompt":
            slot["prompt"] += "CHANGED"
        elif damage == "prediction":
            slot["prediction"] = prediction(ANSWERS[3])
        elif damage == "status":
            slot["status"] = "pending"
        else:
            rows.append(deepcopy(rows[0]))
        atomic_write_jsonl(root / "checkpoints.jsonl", rows)
    with pytest.raises(ValueError):
        runner.run(args(None, "--resume"), client_factory=factory)
    assert all(len(client.messages) == 1 for client in clients.values())


@pytest.mark.parametrize("extra", [("--interaction-rounds", "0"), ("--interaction-rounds", "-1"), ("--limit", "0")])
def test_invalid_parameters(setup, extra):
    with pytest.raises(SystemExit):
        args(setup[0], *extra)


def test_no_overwrite_and_failure_exit_status(setup, monkeypatch):
    roots, clients, factory, _ = setup
    runner.run(args(roots), client_factory=factory)
    with pytest.raises(FileExistsError):
        runner.run(args(roots), client_factory=factory)
    monkeypatch.setattr(runner, "run", lambda *a, **kw: {"has_errors": True})
    assert runner.main(["--run-id", "experiment", "--resume", "--no-progress"]) == 1


def test_powershell_script_forwards_options(setup, tmp_path):
    executable = shutil.which("pwsh") or shutil.which("powershell")
    if not executable:
        pytest.skip("PowerShell is unavailable")
    scripts = tmp_path / "app/scripts/bidirectional_interaction"
    scripts.mkdir(parents=True)
    original = CODE_ROOT.parent / "scripts/bidirectional_interaction/run.ps1"
    shutil.copyfile(original, scripts / "run.ps1")
    package = tmp_path / "app/code/bidirectional_interaction"
    package.mkdir(parents=True)
    for name in ("preview.py", "runner.py"):
        (package / name).write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
    def invoke(*options):
        result = subprocess.run([executable, "-NoProfile", "-File", str(scripts / "run.ps1"),
                                 "-RunId", "script-test", "-PythonExecutable", sys.executable, *options],
                                capture_output=True, text=True, check=True)
        return json.loads(result.stdout)
    actual = invoke("-TrfRun", "trf source", "-HelpfulnessRun", "peer source",
                    "-InteractionRounds", "3", "-Limit", "1", "-Preview", "-NoProgress")
    assert actual == ["--run-id", "script-test", "--trf-run", "trf source", "--helpfulness-run", "peer source",
                      "--interaction-rounds", "3", "--limit", "1", "--no-progress"]
    assert invoke("-Resume") == ["--run-id", "script-test", "--resume"]
