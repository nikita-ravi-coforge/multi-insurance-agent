"""The lookup tools as the model sees them: name, purpose and argument names."""

from typing import Any

from casefile.llm.port import ToolSpec
from casefile.lookups.errors import InvalidLookupArguments, UnknownLookupTool

_ADDRESS = ("street", "zip")

# Tool name -> (description, argument names). Every argument is a string.
TOOLS: dict[str, tuple[str, tuple[str, ...]]] = {
    "property_record": (
        "Public property registry record for a street address: year built, construction "
        "type, sprinklers, kitchen suppression and the last inspection.",
        _ADDRESS,
    ),
    "claims_history": (
        "Insurance claims registry for a street address: how many claims, and how many "
        "fire claims, fall inside the lookback window.",
        _ADDRESS,
    ),
    "location_hazard": (
        "Hazard table for a zip code: flood zone, fire protection class and crime index.",
        ("zip",),
    ),
}


def tool_spec(name: str) -> ToolSpec:
    description, arguments = TOOLS[name]
    parameters = {
        "type": "object",
        "properties": {argument: {"type": "string"} for argument in arguments},
        "required": list(arguments),
        "additionalProperties": False,
    }
    return ToolSpec(name=name, description=description, parameters=parameters)


def argument_problems(expected: tuple[str, ...], arguments: dict[str, Any]) -> list[str]:
    missing = [name for name in expected if name not in arguments]
    extra = [name for name in arguments if name not in expected]
    wrong = [n for n in expected if n in arguments and not isinstance(arguments[n], str)]
    problems = [f"missing argument {name}" for name in missing]
    problems += [f"unexpected argument {name}" for name in extra]
    return problems + [f"{name} must be a string" for name in wrong]


def check_call(tool: str, arguments: dict[str, Any]) -> None:
    """Raise unless `tool` exists and `arguments` are exactly its string arguments."""
    if tool not in TOOLS:
        raise UnknownLookupTool(f"unknown lookup tool {tool!r}; the tools are {', '.join(TOOLS)}")
    expected = TOOLS[tool][1]
    problems = argument_problems(expected, arguments)
    if problems:
        raise InvalidLookupArguments(
            f"{tool} takes exactly the string arguments {', '.join(expected)}: "
            + "; ".join(problems)
        )
