"""Errors a lookup call can raise. The message is written for the model to act on."""


class LookupCallError(LookupError):
    """The call itself was wrong, so nothing was looked up. Asking again differently can help."""


class UnknownLookupTool(LookupCallError):
    """No lookup tool has this name."""


class InvalidLookupArguments(LookupCallError):
    """The arguments are missing a name, have an extra one or hold a value that is not a string."""
