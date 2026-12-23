"""Feature engineering. Every feature uses only its own row, so nothing leaks between splits."""

import pandas as pd

ENGINEERED = [
    "TotalPages", "TotalDuration", "SecondsPerProductPage", "ProductPageShare", "ExitMinusBounce",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    pages = df["Administrative"] + df["Informational"] + df["ProductRelated"]
    return df.assign(
        TotalPages=pages,
        TotalDuration=(
            df["Administrative_Duration"] + df["Informational_Duration"] + df["ProductRelated_Duration"]
        ),
        SecondsPerProductPage=df["ProductRelated_Duration"] / df["ProductRelated"].clip(lower=1),
        ProductPageShare=df["ProductRelated"] / pages.clip(lower=1),
        ExitMinusBounce=df["ExitRates"] - df["BounceRates"],
    )
