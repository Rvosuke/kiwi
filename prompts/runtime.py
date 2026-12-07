"""Load and render the three prompt contracts used by KIWI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
ROLE_FILES = {
    "generator": "key_interval_generator_en.txt",
    "verifier": "key_interval_verifier_en.txt",
    "scorer": "key_interval_scorer_en.txt",
}
DEFINITION_FILE = "key_interval_interaction_definition_en.txt"
ROLE_INPUT_EXAMPLES = {
    "generator": {
        "task": "...",
        "video": {"fps": 10, "duration": "..."},
        "previous": [{"start": "...", "end": "..."}],
    },
    "verifier": {
        "task": "...",
        "sequence": {"fps": 10, "duration": "..."},
        "candidates": [{"id": "...", "span": ["...", "..."]}],
        "selected": ["..."],
    },
    "scorer": {
        "task": "...",
        "images": {"history": "...", "head": "...", "left_wrist": "...", "right_wrist": "..."},
    },
}
ROLE_SCHEMAS = {
    "generator": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "key_intervals": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "start": {"type": "number"},
                        "end": {"type": "number"},
                        "reason": {"type": "string"},
                        "confidence": {"type": "number"},
                    },
                    "required": ["start", "end", "reason", "confidence"],
                },
            }
        },
        "required": ["key_intervals"],
    },
    "verifier": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "decision": {"type": "string"},
            "issues": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "interval_id": {"type": "string"},
                        "evidence": {"type": "string"},
                    },
                    "required": ["interval_id", "evidence"],
                },
            },
        },
        "required": ["decision", "issues"],
    },
    "scorer": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "decision": {"type": "string", "enum": ["ON", "OFF"]},
            "on_score": {"type": "number"},
            "confidence": {"type": "number"},
        },
        "required": ["decision", "on_score", "confidence"],
    },
}
ROLE_RESPONSE_NAMES = {
    "generator": "key_intervals",
    "verifier": "verifier",
    "scorer": "scorer",
}
RUNTIME_FIELDS = ("{{INTERACTION DEFINITION}}",)


def _container_shape(value: Any, example: Any, path: str) -> None:
    """Check field names while leaving scalar examples free-form."""
    if isinstance(example, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{path} must be an object")
        expected = set(example)
        actual = set(value)
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        if missing or unexpected:
            detail = []
            if missing:
                detail.append(f"missing {missing}")
            if unexpected:
                detail.append(f"unexpected {unexpected}")
            raise ValueError(f"{path} has the wrong fields ({', '.join(detail)})")
        for key, child in example.items():
            _container_shape(value[key], child, f"{path}.{key}")
    elif isinstance(example, list):
        if not isinstance(value, list):
            raise ValueError(f"{path} must be an array")
        if example:
            for index, child in enumerate(value):
                _container_shape(child, example[0], f"{path}[{index}]")


class PromptTemplate:
    """A role prompt with its shared definition and response schema."""

    def __init__(self, role: str, prompt_path: Path | None = None,
                 definition_path: Path | None = None):
        if role not in ROLE_FILES:
            raise ValueError(f"unknown prompt role: {role}")
        self.role = role
        prompt_file = prompt_path or ROOT / ROLE_FILES[role]
        definition_file = definition_path or ROOT / DEFINITION_FILE
        self.source = Path(prompt_file).read_text(encoding="utf-8")
        self.definition = Path(definition_file).read_text(encoding="utf-8").strip()
        if not self.definition:
            raise ValueError(f"{definition_file} is empty")
        if any(self.source.count(field) != 1 for field in RUNTIME_FIELDS):
            raise ValueError(f"{prompt_file} must contain one interaction-definition field")
        self.input_example = ROLE_INPUT_EXAMPLES[role]
        self.schema = ROLE_SCHEMAS[role]

    def render(self, input_schema: dict[str, Any]) -> str:
        _container_shape(input_schema, self.input_example, "input")
        rendered = self.source.replace("{{INTERACTION DEFINITION}}", self.definition).rstrip()
        rendered += "\n\nInput\n" + json.dumps(input_schema, indent=2, ensure_ascii=False)
        if any(field in rendered for field in RUNTIME_FIELDS):
            raise ValueError(f"{self.role} prompt contains an unresolved template field")
        return rendered

    def response_format(self) -> dict[str, Any]:
        return {
            "format": {
                "type": "json_schema",
                "name": ROLE_RESPONSE_NAMES[self.role],
                "strict": True,
                "schema": self.schema,
            }
        }


def load_prompt(role: str) -> PromptTemplate:
    return PromptTemplate(role)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=sorted(ROLE_FILES), required=True)
    args = parser.parse_args()
    template = load_prompt(args.role)
    examples = {
        "generator": {"task": "example", "video": {"fps": 10, "duration": "0 seconds"}, "previous": []},
        "verifier": {"task": "example", "sequence": {"fps": 10, "duration": "0 seconds"}, "candidates": [], "selected": []},
        "scorer": {"task": "example", "images": {"history": "", "head": "", "left_wrist": "", "right_wrist": ""}},
    }
    print(template.render(examples[args.role]))


if __name__ == "__main__":
    main()
