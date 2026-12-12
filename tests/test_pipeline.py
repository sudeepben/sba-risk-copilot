"""
Tests run by GitHub Actions on every push (and locally with `pytest`).

LEARN: a test is a function whose name starts with `test_` and that uses
`assert`. If any assert fails, pytest reports it and CI turns red - so a
change that silently breaks the pipeline gets caught before it reaches main.
`pytest.importorskip` skips a test when an optional library isn't installed.
"""
import pandas as pd
import pytest

from src.data.make_dataset import label_loans
from src.data.synthetic import make_loans
from src.features.build_features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    LEAKAGE_COLUMNS,
    FeatureBuilder,
    _business_age,
    raw_to_features,
)


@pytest.fixture(scope="module")
def loans():
    return make_loans(4000, seed=1)


def test_labels_drop_unknown_outcomes():
    df = pd.DataFrame({"loanstatus": ["PIF", "CHGOFF", "EXEMPT", "COMMIT", "CANCLD", " chgoff "]})
    out = label_loans(df)
    assert len(out) == 3
    assert out["default"].tolist() == [0, 1, 1]


def test_no_leakage_features():
    assert not set(ALL_FEATURES) & LEAKAGE_COLUMNS


def test_features_shape_and_ranges(loans):
    X = raw_to_features(loans)
    assert list(X.columns) == ALL_FEATURES
    assert len(X) == len(loans)
    gp = X["guarantee_pct"].dropna()
    assert gp.between(0, 1).all()
    assert X.loc[loans["program_type"] == "504", "is_504"].eq(1).all()


def test_business_age_buckets():
    s = pd.Series(["Startup, Loan Funds will Open Business", "New Business or 2 years or less",
                   "Existing or more than 2 years old", "Change of Ownership", None])
    assert _business_age(s).tolist() == ["STARTUP", "NEW_LE_2Y", "EXISTING_GT_2Y", "CHANGE_OF_OWNERSHIP", "UNKNOWN"]


def test_unseen_categories_map_to_other(loans):
    fb = FeatureBuilder(min_count=10).fit(loans)
    new = loans.head(1).copy()
    new["projectstate"] = "ZZ"
    X = fb.transform(new)
    assert X["project_state"].iloc[0] == "OTHER"
    for c in CATEGORICAL_FEATURES:
        assert str(X[c].dtype) == "category"


def test_feature_builder_roundtrip(tmp_path, loans):
    fb = FeatureBuilder(min_count=10).fit(loans)
    fb.save(tmp_path / "fb.json")
    fb2 = FeatureBuilder.load(tmp_path / "fb.json")
    pd.testing.assert_frame_equal(fb.transform(loans), fb2.transform(loans))


def test_baseline_learns_signal(loans):
    from sklearn.metrics import roc_auc_score

    from src.models.train import _as_object, build_baseline

    fb = FeatureBuilder(min_count=10).fit(loans)
    X, y = fb.transform(loans), loans["default"]
    pipe = build_baseline().fit(_as_object(X.iloc[:3000]), y.iloc[:3000])
    auc = roc_auc_score(y.iloc[3000:], pipe.predict_proba(_as_object(X.iloc[3000:]))[:, 1])
    assert auc > 0.6


@pytest.fixture(scope="module")
def trained_model_dir(tmp_path_factory, loans):
    xgb = pytest.importorskip("xgboost")
    d = tmp_path_factory.mktemp("models")
    fb = FeatureBuilder(min_count=10).fit(loans)
    fb.save(d / "feature_builder.json")
    model = xgb.XGBClassifier(n_estimators=50, max_depth=3, tree_method="hist", enable_categorical=True)
    model.fit(fb.transform(loans)[ALL_FEATURES], loans["default"])
    model.save_model(d / "xgb_model.json")
    return d


def test_scorer_returns_probability_and_drivers(trained_model_dir, loans):
    from src.models.predict import RiskScorer
    scorer = RiskScorer(trained_model_dir)
    res = scorer.score(loans.iloc[0].to_dict(), top_k=3)
    assert 0 <= res.default_probability <= 1
    assert len(res.drivers) == 3
    assert res.risk_band in {"LOW", "MODERATE", "ELEVATED", "HIGH"}


def test_api_score_endpoint(trained_model_dir):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from src.api.main import STATE, LoanApplication, app
    from src.models.predict import RiskScorer

    with TestClient(app) as client:
        STATE["scorer"] = RiskScorer(trained_model_dir)
        example = LoanApplication.model_config["json_schema_extra"]["example"]
        r = client.post("/score", json=example)
        assert r.status_code == 200
        body = r.json()
        assert 0 <= body["default_probability"] <= 1
        bad = client.post("/score", json={**example, "gross_approval": -5})
        assert bad.status_code == 422
