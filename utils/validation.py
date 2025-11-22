import numpy as np
from utils.errors import InvalidInputError

def validate_features(payload):
    """Validate the incoming JSON payload for /predict."""

    if payload is None:
        raise InvalidInputError("Invalid JSON payload")

    if "features" not in payload:
        raise InvalidInputError("'features' field missing in JSON")

    data = payload["features"]

    if not isinstance(data, list):
        raise InvalidInputError("'features' must be a list")

    if len(data) != 4:
        raise InvalidInputError("Iris model requires exactly 4 features")

    # Check datatypes
    for v in data:
        if isinstance(v, bool):
            raise InvalidInputError("Boolean values are not allowed")

        if not isinstance(v, (int, float)):
            raise InvalidInputError("All features must be numeric (int/float)")

    arr = np.array(data, dtype=float)

    if np.isnan(arr).any():
        raise InvalidInputError("Features contain NaN values")

    if np.isinf(arr).any():
        raise InvalidInputError("Features contain infinite values")

    return data  # Return validated list
