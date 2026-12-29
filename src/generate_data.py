from pathlib import Path
import numpy as np
import pandas as pd


def generate_marketing_ecommerce_dataset(n_rows: int = 3000, seed: int = 109) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    channels = ["Email", "Organic Search", "Paid Social", "Affiliate", "Direct"]
    segments = ["VIP", "Loyal", "Promising", "At-Risk"]
    cats = ["Apparel", "Beauty", "Electronics", "Home Goods", "Fitness"]

    rows = []
    for i in range(n_rows):
        seg = str(rng.choice(segments, p=[0.14, 0.28, 0.34, 0.24]))
        chan = str(rng.choice(channels, p=[0.24, 0.26, 0.23, 0.14, 0.13]))
        cat = str(rng.choice(cats, p=[0.26, 0.21, 0.19, 0.18, 0.16]))
        age = int(np.clip(rng.normal(36, 11), 19, 68))
        income = round(float(np.clip(rng.normal(68000 + (22000 if seg == "VIP" else 0), 21000), 22000, 185000)), 0)

        if seg == "VIP":
            rec, freq, aov = int(rng.integers(2, 22)), int(rng.integers(14, 34)), float(rng.normal(148, 28))
            web_v, app_s, open_r = int(rng.poisson(12)), int(rng.poisson(11)), float(rng.uniform(0.45, 0.85))
        elif seg == "Loyal":
            rec, freq, aov = int(rng.integers(8, 45)), int(rng.integers(7, 16)), float(rng.normal(105, 22))
            web_v, app_s, open_r = int(rng.poisson(8)), int(rng.poisson(6)), float(rng.uniform(0.32, 0.65))
        elif seg == "Promising":
            rec, freq, aov = int(rng.integers(12, 75)), int(rng.integers(2, 7)), float(rng.normal(78, 18))
            web_v, app_s, open_r = int(rng.poisson(5)), int(rng.poisson(2)), float(rng.uniform(0.18, 0.45))
        else:
            rec, freq, aov = int(rng.integers(90, 280)), int(rng.integers(1, 5)), float(rng.normal(62, 16))
            web_v, app_s, open_r = int(rng.poisson(2)), int(rng.poisson(0.6)), float(rng.uniform(0.05, 0.25))

        aov = round(float(np.clip(aov, 24, 340)), 2)
        clv = round(freq * aov * rng.uniform(0.92, 1.12), 2)
        omnichannel = bool(web_v >= 4 and app_s >= 3)
        promo_sens = round(float(np.clip(rng.normal(0.55 if chan in ("Email", "Affiliate") else 0.42, 0.18), 0.05, 0.99)), 2)
        resp_p = 0.08 + 0.35 * open_r + (0.12 if omnichannel else 0.0) + (0.10 if seg in ("VIP", "Loyal") else -0.04)
        accepted = bool(rng.random() < np.clip(resp_p, 0.03, 0.85))

        rows.append({
            "customer_id": f"MKT_{i+1:05d}",
            "acquisition_channel": chan,
            "customer_segment": seg,
            "category_affinity": cat,
            "age": age,
            "annual_income_usd": income,
            "recency_days": rec,
            "frequency_orders": freq,
            "aov_usd": aov,
            "monetary_clv_usd": clv,
            "web_visits_month": web_v,
            "app_sessions_month": app_s,
            "omnichannel_active": omnichannel,
            "email_open_rate": round(open_r, 3),
            "promo_sensitivity": promo_sens,
            "campaign_accepted": accepted,
        })

    return pd.DataFrame(rows)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out = root / "data" / "marketing_ecommerce_behavior.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_marketing_ecommerce_dataset()
    df.to_csv(out, index=False)
    print(f"Generated {out} with shape {df.shape}")


if __name__ == "__main__":
    main()
