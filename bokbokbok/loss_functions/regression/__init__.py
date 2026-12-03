"""Import required losses."""


from .regression_loss_functions import (
    LogCoshLoss,
    SPELoss,
    ExpectileLoss,
)

__all__ = [
    "LogCoshLoss",
    "SPELoss",
    "ExpectileLoss",
]