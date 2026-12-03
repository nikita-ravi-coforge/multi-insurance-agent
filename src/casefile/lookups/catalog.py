"""The lookup tools as the model sees them: name, purpose and argument names."""

from casefile.llm.port import ToolSpec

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
