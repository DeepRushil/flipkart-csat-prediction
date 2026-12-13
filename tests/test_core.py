"""Unit tests for the scenario logic. Run: pytest -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import core  # noqa: E402

MODEL, META = core.load_artifacts()


def scenario(**over):
    mg = sorted(META["hierarchy"])[0]
    sp = sorted(META["hierarchy"][mg])[0]
    base = dict(channel="Inbound", category="Returns", sub="Reverse Pickup Enquiry", response_min=5.0, hour=12, dow=2, has_order=False,
                has_order_id=False, product="Mobile", price=1000.0, days_since_order=3.0, manager=mg, supervisor=sp,
                agent=META["hierarchy"][mg][sp][0], tenure=">90", shift="Evening")
    base.update(over)
    return base


def test_feature_row_matches_training_columns():
    assert list(core.build_row(scenario(), META).columns) == META["features"]


def test_probability_is_valid():
    assert 0.0 <= core.predict(MODEL, META, scenario()) <= 1.0


def test_slow_response_raises_risk():
    fast = core.predict(MODEL, META, scenario(response_min=2.0))
    slow = core.predict(MODEL, META, scenario(response_min=600.0))
    assert slow > fast + 0.05


def test_levers_only_offer_real_changes():
    s = scenario(response_min=600.0, channel="Email", tenure="On Job Training")
    p = core.predict(MODEL, META, s)
    labels = [x["label"] for x in core.levers(MODEL, META, s, p)]
    assert any("5 minutes" in l for l in labels) and any("phone" in l for l in labels)
    assert core.levers(MODEL, META, scenario(), 0.1) == [] or all("5 minutes" not in x["label"] for x in core.levers(MODEL, META, scenario(), 0.1))


def test_extreme_inputs_do_not_crash():
    p = core.predict(MODEL, META, scenario(response_min=10**7, price=10**9, has_order=True))
    assert 0.0 <= p <= 1.0


def test_band_boundaries():
    assert core.band(META["threshold"], META) == "high"
    assert core.band(META["overall_low_csat"] - 0.01, META) == "routine"


def test_project_brief_covers_key_facts():
    b = core.project_brief(META, "Deep Rushil", "https://www.linkedin.com/in/deeprushil/", "https://github.com/DeepRushil")
    for needle in ("Deep Rushil", "NOT real, live or current", "Email cancellations", "39.1%", "Flipkart", "LightGBM"):
        assert needle in b
