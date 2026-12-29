from __future__ import annotations

import json
import pickle
import sys
import tempfile
import unittest
from tests.run_fixtures import origin
from pathlib import Path
from types import SimpleNamespace


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from embedding.context_embedding import DIMENSIONS, embed_text, embed_texts  # noqa: E402
from embedding.embed_sentences import run, validate_records  # noqa: E402
from embedding.embed_trfs import run as run_trfs, validate_trfs  # noqa: E402


class FakeEmbeddings:
    def __init__(self, *, malformed: str | None = None) -> None:
        self.calls: list[dict[str, object]] = []
        self.malformed = malformed

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        if self.malformed == "api_error":
            raise RuntimeError("API unavailable")
        texts = kwargs["input"]
        assert isinstance(texts, list)
        items = [
            SimpleNamespace(index=index, embedding=[float(int(text.rsplit("-", 1)[-1]))] * DIMENSIONS)
            for index, text in enumerate(texts)
        ]
        if self.malformed == "missing":
            items.pop()
        elif self.malformed == "duplicate":
            items[-1].index = 0
        elif self.malformed == "dimension":
            items[-1].embedding.pop()
        return SimpleNamespace(data=list(reversed(items)))


class FakeClient:
    def __init__(self, *, malformed: str | None = None) -> None:
        self.embeddings = FakeEmbeddings(malformed=malformed)


class ContextEmbeddingTests(unittest.TestCase):
    def test_single_text_uses_requested_model_and_dimensions(self) -> None:
        fake = FakeClient()
        vector = embed_text("word-7", client=fake)
        self.assertEqual(vector, [7.0] * DIMENSIONS)
        self.assertEqual(fake.embeddings.calls[0], {
            "model": "qwen3.7-text-embedding",
            "input": ["word-7"],
            "dimensions": 1536,
            "encoding_format": "float",
        })

    def test_response_indices_restore_input_order(self) -> None:
        self.assertEqual(
            [vector[0] for vector in embed_texts(["word-3", "word-1"], client=FakeClient())],
            [3.0, 1.0],
        )

    def test_bad_responses_are_rejected(self) -> None:
        for malformed in ("missing", "duplicate", "dimension"):
            with self.subTest(malformed=malformed):
                with self.assertRaises(ValueError):
                    embed_texts(["word-1", "word-2"], client=FakeClient(malformed=malformed))

    def test_input_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            embed_text("  ", client=FakeClient())
        with self.assertRaisesRegex(ValueError, "at most 20"):
            embed_texts(["word-1"] * 21, client=FakeClient())
        with self.assertRaisesRegex(ValueError, "Duplicate idx"):
            validate_records([{"idx": 1, "sentence": "a"}, {"idx": 1, "sentence": "b"}])


class EmbedSentencesTests(unittest.TestCase):
    def test_batches_and_writes_in_numeric_idx_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.json"
            output_path = root / "output.pkl"
            source = [{"idx": idx, "sentence": f"word-{idx}"} for idx in range(23, 0, -1)]
            input_path.write_text(json.dumps(source), encoding="utf-8")
            fake = FakeClient()

            self.assertEqual(run(input_path, output_path, client=fake), 23)

            with output_path.open("rb") as handle:
                vectors = pickle.load(handle)
            self.assertEqual(list(vectors), list(range(1, 24)))
            self.assertEqual([vector[0] for vector in vectors.values()], list(range(1, 24)))
            self.assertTrue(all(len(vector) == DIMENSIONS for vector in vectors.values()))
            self.assertTrue(all(isinstance(key, int) for key in vectors))
            self.assertEqual([len(call["input"]) for call in fake.embeddings.calls], [20, 3])

    def test_empty_input_writes_empty_file_without_api_call(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.json"
            output_path = root / "output.pkl"
            input_path.write_text("[]", encoding="utf-8")
            fake = FakeClient()
            self.assertEqual(run(input_path, output_path, client=fake), 0)
            with output_path.open("rb") as handle:
                self.assertEqual(pickle.load(handle), {})
            self.assertEqual(fake.embeddings.calls, [])

    def test_failure_leaves_existing_output_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.json"
            output_path = root / "output.pkl"
            input_path.write_text('[{"idx": 1, "sentence": "word-1"}]', encoding="utf-8")
            output_path.write_bytes(b"previous result\n")
            with self.assertRaises(ValueError):
                run(input_path, output_path, client=FakeClient(malformed="dimension"))
            self.assertEqual(output_path.read_bytes(), b"previous result\n")

    def test_api_failure_does_not_create_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.json"
            output_path = root / "output.pkl"
            input_path.write_text('[{"idx": 1, "sentence": "word-1"}]', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "API unavailable"):
                run(input_path, output_path, client=FakeClient(malformed="api_error"))
            self.assertFalse(output_path.exists())

    def test_input_cannot_be_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.json"
            input_path.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must differ"):
                run(input_path, input_path)
            self.assertEqual(input_path.read_text(encoding="utf-8"), "[]")

    def test_default_dataset_has_expected_shape(self) -> None:
        source = json.loads((PROJECT_ROOT / "data/raw/skill_sentences.json").read_text(encoding="utf-8"))
        records = validate_records(source)
        self.assertEqual(len(records), 326)
        self.assertEqual([record["idx"] for record in records], list(range(1, 327)))

    def test_output_must_be_pickle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.json"
            input_path.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "pkl extension"):
                run(input_path, root / "output.jsonl")


class EmbedTrfsTests(unittest.TestCase):
    def test_batches_rank_order_and_pickle_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "trf.json"
            output_path = root / "trf.pkl"
            input_path.write_text(
                json.dumps({"mode": "trf", "parameters": {}, "corpus": {}, "inputs": {}, "annotation": origin(), "trfs": [{"rank": rank, "word": f"word-{rank}"} for rank in range(23, 0, -1)]}),
                encoding="utf-8",
            )
            fake = FakeClient()
            self.assertEqual(run_trfs(input_path, output_path, client=fake), 23)
            with output_path.open("rb") as handle:
                vectors = pickle.load(handle)
            self.assertEqual(list(vectors), [f"word-{rank}" for rank in range(1, 24)])
            self.assertEqual([vector[0] for vector in vectors.values()], list(range(1, 24)))
            self.assertTrue(all(len(vector) == DIMENSIONS for vector in vectors.values()))
            self.assertEqual([len(call["input"]) for call in fake.embeddings.calls], [20, 3])

    def test_saved_trfs_require_the_complete_field_set(self) -> None:
        core = {"mode": "trf", "parameters": {}, "corpus": {}, "trfs": [{"rank": 1, "word": "sql"}]}
        saved = {**core, "annotation": origin(), "inputs": {}}
        self.assertEqual(validate_trfs(saved), ["sql"])
        for invalid in (core, dict(core, annotation=origin()), dict(core, inputs={}),
                        dict(saved, mode="other"), dict(saved, schema_version=1), dict(saved, future=True)):
            with self.subTest(fields=set(invalid)), self.assertRaisesRegex(ValueError, "current TRF file"):
                validate_trfs(invalid)

    def test_invalid_trfs_are_rejected(self) -> None:
        invalid_lists = [
            [{"rank": 1, "word": "word-1"}, {"rank": 1, "word": "word-2"}],
            [{"rank": 1, "word": "word-1"}, {"rank": 2, "word": "word-1"}],
            [{"rank": 2, "word": "word-2"}],
            [{"rank": 1, "word": " "}],
        ]
        for trfs in invalid_lists:
            with self.subTest(trfs=trfs), self.assertRaises(ValueError):
                validate_trfs({"mode": "trf", "parameters": {}, "corpus": {}, "inputs": {}, "annotation": origin(), "trfs": trfs})

    def test_api_failure_does_not_change_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "trf.json"
            output_path = root / "trf.pkl"
            input_path.write_text(json.dumps({"mode": "trf", "parameters": {}, "corpus": {}, "inputs": {}, "annotation": origin(), "trfs": [{"rank": 1, "word": "word-1"}]}), encoding="utf-8")
            output_path.write_bytes(b"previous result")
            with self.assertRaisesRegex(RuntimeError, "API unavailable"):
                run_trfs(input_path, output_path, client=FakeClient(malformed="api_error"))
            self.assertEqual(output_path.read_bytes(), b"previous result")

    def test_empty_trfs_write_empty_mapping_without_api(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "trf.json"
            output_path = root / "trf.pkl"
            input_path.write_text(json.dumps({"mode": "trf", "parameters": {}, "corpus": {}, "inputs": {}, "annotation": origin(), "trfs": []}), encoding="utf-8")
            fake = FakeClient()
            self.assertEqual(run_trfs(input_path, output_path, client=fake), 0)
            with output_path.open("rb") as handle:
                self.assertEqual(pickle.load(handle), {})
            self.assertEqual(fake.embeddings.calls, [])
