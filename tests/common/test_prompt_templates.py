"""Module-local prompts preserve literal markup, JSON and arbitrary input text."""

import pytest

from common.prompt_templates import render_template


def test_render_is_single_pass_and_independent_of_working_directory(tmp_path, monkeypatch):
    templates = tmp_path / "branch" / "prompt_template"
    templates.mkdir(parents=True)
    module = str(templates.parent / "core.py")
    (templates / "stage.txt").write_bytes(
        b'{"answer":"<skill>SQL</skill>"}\r\n<examples>\r\n<sentence_json>\r\n'
    )
    monkeypatch.chdir(tmp_path)
    examples = '原文 <sentence_json> "\\\\1"'
    sentence = '"<examples> $value {x}"'
    result = render_template(module, "stage", examples=examples, sentence_json=sentence)
    assert result == '{"answer":"<skill>SQL</skill>"}\n' + examples + "\n" + sentence


@pytest.mark.parametrize("content", [" \n", "<missing>", "<sentence_json> <unknown>"])
def test_incomplete_templates_fail_before_inference(tmp_path, content):
    templates = tmp_path / "prompt_template"
    templates.mkdir()
    (templates / "stage.txt").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=r"stage\.txt"):
        render_template(str(tmp_path / "core.py"), "stage", sentence_json='"SQL"')
