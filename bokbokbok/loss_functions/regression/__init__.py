"""Import required losses."""


from .regression_loss_functions import (
    LogCoshLoss,
    SPELoss,
    ExpectileLoss,
    LINEXLoss,
)

__all__ = [
    "LogCoshLoss",
    "SPELoss",
    "ExpectileLoss",
    "LINEXLoss",
]