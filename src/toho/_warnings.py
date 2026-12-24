"""Warning category of the package, which is public as `toho.TohoRegimeWarning`, and how to raise it."""

from __future__ import annotations

import os
import sys
import warnings

import joblib
import sklearn

# Frames in these packages are not the line of the user. `Pipeline` and `cross_val_score` call `fit`.
_SKIPPED = tuple(
    os.path.dirname(os.path.abspath(path)) + os.sep for path in (__file__, sklearn.__file__, joblib.__file__)
)


class TohoRegimeWarning(UserWarning):
    """Warning emitted when small-N site counts trigger a harmonization regime guardrail."""


def warn_user(message: str) -> None:
    """Raise a `TohoRegimeWarning` that points to the line that called into the package."""
    # The `skip_file_prefixes` argument of `warnings.warn` needs Python 3.12
    frame = sys._getframe(1)
    level = 2
    while frame.f_back is not None and frame.f_code.co_filename.startswith(_SKIPPED):
        frame = frame.f_back
        level += 1
    warnings.warn(message, TohoRegimeWarning, stacklevel=level)
