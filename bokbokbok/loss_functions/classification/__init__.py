"""Import required losses."""


from .classification_loss_functions import (
    WeightedCrossEntropyLoss,
    WeightedFocalLoss,
    MulticlassFocalLoss,
    MulticlassWeightedCrossEntropyLoss,
)

__all__ = [
    "WeightedCrossEntropyLoss",
    "WeightedFocalLoss",
    "MulticlassFocalLoss",
    "MulticlassWeightedCrossEntropyLoss",
]