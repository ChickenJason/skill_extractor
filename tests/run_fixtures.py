"""Current-format headers for isolated offline experiments."""

from common.run_contract import RUN_SCHEMA, prompt_hashes


def header(mode="inference", branch=None, records=()):
    if mode == "inference":
        if branch == "trf":
            from trf_inference.core import template_material
        else:
            from helpfulness_inference.core import template_material
        templates = template_material()
    else:
        templates = "fixture"
    return {
        "schema_version": RUN_SCHEMA, "mode": mode,
        **({"branch": branch} if branch else {}),
        "provider": {"resolved": "qwen"},
        **prompt_hashes(templates, records),
    }
