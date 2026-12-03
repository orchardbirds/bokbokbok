"""Import required losses."""


from .classification_loss_functions import (
    WeightedCrossEntropyLoss,
    WeightedFocalLoss,
    MulticlassFocalLoss,
)

__all__ = [
    "WeightedCrossEntropyLoss",
    "WeightedFocalLoss",
    "MulticlassFocalLoss",
]