"""Warning category of the package. It is public as `toho.TohoRegimeWarning`."""


class TohoRegimeWarning(UserWarning):
    """Warning emitted when small-N site counts trigger a harmonization regime guardrail."""
