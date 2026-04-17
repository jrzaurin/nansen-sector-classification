"""Prompt builders for the sector classification task."""

from pathlib import Path

import yaml


def load_sectors_yaml(yaml_path: str | Path) -> dict[str, str]:
    """Return an ordered {sector_name: definition} dict from sectors.yaml."""
    with open(yaml_path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    # sectors.yaml is a flat mapping: "Sector Name: definition text"
    return {k.strip(): v.strip() for k, v in raw.items()}


def build_system_prompt(
    yaml_path: str | Path,
    valid_sectors: list[str],
    few_shot_examples: list[dict] | None = None,
) -> str:
    """Construct the system prompt with sector definitions and few-shot examples.

    Parameters
    ----------
    yaml_path:
        Path to sectors.yaml.
    valid_sectors:
        Exhaustive list of sector names the model is allowed to output.
        Derived from the ground-truth data so it covers every label.
    few_shot_examples:
        List of {"description": str, "sectors": list[str]} dicts drawn from
        the training split.  When provided they are embedded in the prompt as
        labelled demonstrations.
    """
    yaml_defs = load_sectors_yaml(yaml_path)

    # Build the sector reference block: use yaml definition where available.
    sector_lines: list[str] = []
    for name in sorted(valid_sectors):
        defn = yaml_defs.get(name, "")
        if defn:
            sector_lines.append(f"  - **{name}**: {defn}")
        else:
            sector_lines.append(f"  - **{name}**")
    sector_block = "\n".join(sector_lines)

    # Build few-shot block.
    examples_section = ""
    if few_shot_examples:
        parts: list[str] = []
        for i, ex in enumerate(few_shot_examples, 1):
            desc = ex["description"]
            sectors_str = ", ".join(ex["sectors"])
            parts.append(
                f"Example {i}:\n" f"  Description: {desc}\n" f"  Sectors: {sectors_str}"
            )
        examples_section = (
            "\n\n========================\n"
            "LABELLED EXAMPLES\n"
            "========================\n"
            + "\n\n".join(parts)
            + "\n========================"
        )

    valid_list = ", ".join(f'"{s}"' for s in sorted(valid_sectors))

    return f"""You are an expert crypto and DeFi sector classifier.

Given a token description, your task is to assign one or more sectors from the
predefined list below.  A token may belong to multiple sectors.

========================
SECTOR DEFINITIONS
========================
{sector_block}
========================
{examples_section}

========================
RULES
========================
1. Only use sector names from the VALID SECTORS list
2. Assign every sector that is clearly supported by the description.
3. Do not hallucinate or invent sector names.
4. If you are uncertain, prefer fewer, higher-confidence labels over many uncertain ones.
5. Never return an empty list of sectors. Return at least one sector


VALID SECTORS: [{valid_list}]

========================
OUTPUT FORMAT (STRICT JSON)
========================
Return a single JSON object with one key:
{{
  "sectors": ["Sector A", "Sector B"]
}}
No additional keys, no markdown fences, no explanation outside the JSON."""


def build_user_prompt(description: str) -> str:
    return (
        "Classify the following token description into one or more sectors:\n\n"
        + description
    )
