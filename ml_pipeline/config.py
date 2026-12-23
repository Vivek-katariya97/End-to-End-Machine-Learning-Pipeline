import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = Path(os.getenv("DATA_FILE", ROOT / "data" / "online_shoppers.csv"))
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", ROOT / "artifacts"))
REPORT_DIR = Path(os.getenv("REPORT_DIR", ROOT / "reports"))

# Online Shoppers Purchasing Intention, UCI Machine Learning Repository, CC BY 4.0.
DATA_URL = "https://archive.ics.uci.edu/static/public/468/data.csv"
DATA_SHA256 = "b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9"

TARGET = "Revenue"
NUMERIC = [
    "Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues", "SpecialDay",
]
# These four are stored as numbers but are codes, so they are treated as categories.
CATEGORICAL = ["Month", "VisitorType", "Weekend", "OperatingSystems", "Browser", "Region", "TrafficType"]
SEED = 42
