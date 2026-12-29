from pathlib import Path
from src.analyze import run_analysis


def test_marketing_ecommerce_eda():
    root = Path(__file__).resolve().parent.parent
    res = run_analysis(root)
    assert res["rows"] == 3000
    assert res["missing_values"] == 0
    assert res["vip_mean_clv_usd"] > res["at_risk_mean_clv_usd"]
    assert res["omnichannel_mean_clv_usd"] > res["single_channel_mean_clv_usd"]
    for fname in [
        "summary.json",
        "rfm_segment_summary.csv",
        "channel_ltv_summary.csv",
        "marketing_rfm_segment_clv.png",
        "marketing_channel_ltv_response.png",
        "marketing_omnichannel_engagement.png",
    ]:
        assert (root / "outputs" / fname).exists()
