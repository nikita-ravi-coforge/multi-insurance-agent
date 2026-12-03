"""Errors a lookup call can raise. The message is written for the model to act on."""


class LookupCallError(LookupError):
    """The call itself was wrong, so nothing was looked up. Asking again differently can help."""


class UnknownLookupTool(LookupCallError):
    """No lookup tool has this name."""


class InvalidLookupArguments(LookupCallError):
    """The arguments are missing a name, have an extra one or hold a value that is not a string."""


class LookupUnavailable(Exception):
    """The lookup data could not be read, so there is no answer. Asking again will not help.

    Not a `LookupCallError`: the model did nothing wrong and cannot fix this, so it is
    never handed back as a tool result. The step fails and the case goes to a person.
    """

    def __init__(self, tool: str, reason: str) -> None:
        super().__init__(f"the {tool} lookup data could not be read: {reason}")
        self.tool = tool
