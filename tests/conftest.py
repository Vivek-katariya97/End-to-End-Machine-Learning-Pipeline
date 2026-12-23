import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def raw():
    """Synthetic sessions with the real schema, where PageValues drives purchases. Needs no download."""
    rng = np.random.default_rng(0)
    n = 600
    page_values = rng.exponential(10, n) * (rng.random(n) < 0.4)
    exits = rng.uniform(0.01, 0.2, n)
    return pd.DataFrame({
        "Administrative": rng.integers(0, 10, n),
        "Administrative_Duration": rng.uniform(0, 300, n),
        "Informational": rng.integers(0, 4, n),
        "Informational_Duration": rng.uniform(0, 100, n),
        "ProductRelated": rng.integers(0, 80, n),
        "ProductRelated_Duration": rng.uniform(0, 3000, n),
        "BounceRates": exits * rng.random(n),
        "ExitRates": exits,
        "PageValues": page_values,
        "SpecialDay": rng.choice([0.0, 0.4, 0.8], n),
        "Month": rng.choice(["Mar", "May", "Nov"], n),
        "OperatingSystems": rng.integers(1, 4, n),
        "Browser": rng.integers(1, 4, n),
        "Region": rng.integers(1, 5, n),
        "TrafficType": rng.integers(1, 5, n),
        "VisitorType": rng.choice(["New_Visitor", "Returning_Visitor"], n),
        "Weekend": rng.random(n) < 0.3,
        "Revenue": page_values + rng.normal(0, 2, n) > 6,
    })
