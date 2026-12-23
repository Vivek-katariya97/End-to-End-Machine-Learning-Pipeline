import pandas as pd
import pytest

from ml_pipeline.config import CATEGORICAL, TARGET
from ml_pipeline.data import clean
from ml_pipeline.features import ENGINEERED, add_features


def test_clean_drops_duplicates_and_fixes_types(raw):
    df = clean(pd.concat([raw, raw.head(5)]))
    assert len(df) == len(raw)
    assert set(df[TARGET]) == {0, 1}
    assert all(isinstance(v, str) for v in df[CATEGORICAL].iloc[0])


def test_clean_rejects_bad_data(raw):
    with pytest.raises(ValueError, match="PageValues"):
        clean(raw.drop(columns="PageValues"))
    with pytest.raises(ValueError, match="negative"):
        clean(raw.assign(ExitRates=-1))


def test_features_handle_sessions_without_pages(raw):
    empty = raw.head(1).assign(
        Administrative=0, Informational=0, ProductRelated=0, ProductRelated_Duration=0
    )
    out = add_features(empty)
    assert out[ENGINEERED].notna().all().all()
    assert out["ProductPageShare"].item() == 0


def test_features_depend_only_on_their_own_row(raw):
    pd.testing.assert_frame_equal(add_features(raw).head(3), add_features(raw.head(3)))
