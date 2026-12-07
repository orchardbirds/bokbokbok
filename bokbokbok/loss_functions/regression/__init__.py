"""Import required losses."""


from .regression_loss_functions import (
    LogCoshLoss,
    SPELoss,
    ExpectileLoss,
    LINEXLoss,
    SLELoss,
    HuberLoss,
    PseudoHuberLoss,
    QuantileLoss,
    FairLoss,
    AsymmetricHuberLoss,
)

__all__ = [
    "LogCoshLoss",
    "SPELoss",
    "ExpectileLoss",
    "LINEXLoss",
    "SLELoss",
    "HuberLoss",
    "PseudoHuberLoss",
    "QuantileLoss",
    "FairLoss",
    "AsymmetricHuberLoss",
]