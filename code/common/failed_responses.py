"""Failure-only diagnostics for reflection and independent sampling."""

from common.io_utils import append_jsonl, read_recoverable_jsonl, redact_secrets, utc_now


def _failure(status, stage, error, content, secrets):
    """Carry the rejected text to the writer without putting it in the checkpoint error."""
    result = {
        "status": status,
        "error": {
            "stage": stage,
            "type": type(error).__name__,
            "message": redact_secrets(str(error), secrets or []),
        },
    }
    if isinstance(content, str):
        result["raw_response"] = redact_secrets(content, secrets or [])
    return result


def format_failure(stage, error, content, secrets):
    return _failure("format_error", stage, error, content, secrets)


def request_failure(stage, error, secrets):
    return _failure("request_error", stage, error, getattr(error, "response_content", None), secrets)


class FailedResponses:
    """Append once per live failure on the caller thread. Never replay into model state."""

    def __init__(self, root, manifest):
        self.path = root / "failed_responses.jsonl"
        self.run_id = manifest["run_id"]
        self.branch = manifest["branch"]
        self.started = False

    def record(self, group, record, result, **position):
        content = result.get("raw_response")
        if result["status"] not in ("format_error", "request_error") or not isinstance(content, str):
            return
        if not self.started:
            # Recover a torn final line only when a new failure needs appending.
            _, repair = read_recoverable_jsonl(self.path)
            repair()
            self.started = True
        append_jsonl(self.path, {
            "created_at": utc_now(), "run_id": self.run_id, "branch": self.branch,
            "group": group, "idx": record["idx"], "sentence": record["sentence"],
            **position, "stage": result["error"]["stage"], "status": result["status"],
            "error": result["error"], "raw_response": content,
        })
