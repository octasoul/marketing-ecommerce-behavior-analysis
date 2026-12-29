import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


def run_analysis(project_root: Path | None = None) -> dict:
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(root / "data" / "marketing_ecommerce_behavior.csv")
    seg_order = ["VIP", "Loyal", "Promising", "At-Risk"]
    df["customer_segment"] = pd.Categorical(df["customer_segment"], categories=seg_order, ordered=True)

    seg_summary = (
        df.groupby("customer_segment", observed=False)
        .agg(
            customers=("customer_id", "count"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency_orders", "mean"),
            avg_clv_usd=("monetary_clv_usd", "mean"),
            total_clv_usd=("monetary_clv_usd", "sum"),
            campaign_accept_pct=("campaign_accepted", lambda s: s.mean() * 100),
        )
        .round(2)
    )
    seg_summary["clv_share_pct"] = (seg_summary["total_clv_usd"] / seg_summary["total_clv_usd"].sum() * 100).round(2)
    seg_summary.to_csv(out_dir / "rfm_segment_summary.csv")

    chan_summary = (
        df.groupby("acquisition_channel")
        .agg(
            customers=("customer_id", "count"),
            avg_clv_usd=("monetary_clv_usd", "mean"),
            campaign_accept_pct=("campaign_accepted", lambda s: s.mean() * 100),
            avg_email_open_rate=("email_open_rate", "mean"),
        )
        .round(2)
        .sort_values("avg_clv_usd", ascending=False)
    )
    chan_summary.to_csv(out_dir / "channel_ltv_summary.csv")

    omni_clv = df.loc[df["omnichannel_active"], "monetary_clv_usd"]
    single_clv = df.loc[~df["omnichannel_active"], "monetary_clv_usd"]
    _, omni_p = stats.mannwhitneyu(omni_clv, single_clv, alternative="greater")

    sns.set_theme(style="whitegrid", context="notebook")

    # Chart 1: RFM Segment share & mean CLV
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    ss = seg_summary.reset_index()
    sns.barplot(data=ss, x="customer_segment", y="clv_share_pct", hue="customer_segment", palette="viridis", legend=False, ax=axes[0])
    for idx, val in enumerate(ss["clv_share_pct"]):
        axes[0].text(idx, val + 0.8, f"{val:.1f}%", ha="center", fontweight="bold")
    axes[0].set_ylim(0, ss["clv_share_pct"].max() + 8)
    axes[0].set_title("Share of Total Lifetime Revenue by RFM Segment", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("CLV Revenue Share (%)")

    sns.barplot(data=ss, x="customer_segment", y="campaign_accept_pct", hue="customer_segment", palette="Blues_r", legend=False, ax=axes[1])
    for idx, val in enumerate(ss["campaign_accept_pct"]):
        axes[1].text(idx, val + 0.8, f"{val:.1f}%", ha="center", fontweight="bold")
    axes[1].set_ylim(0, ss["campaign_accept_pct"].max() + 8)
    axes[1].set_title("Campaign Acceptance Rate by RFM Segment", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Campaign Response (%)")
    plt.tight_layout()
    fig.savefig(out_dir / "marketing_rfm_segment_clv.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Channel CLV & Response
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    cs = chan_summary.reset_index()
    sns.barplot(data=cs, x="avg_clv_usd", y="acquisition_channel", hue="acquisition_channel", palette="crest", legend=False, ax=axes[0])
    axes[0].set_title("Average Customer Lifetime Value by Channel", fontweight="bold")
    axes[0].set_xlabel("Mean CLV (USD)")
    axes[0].set_ylabel("")

    sns.scatterplot(data=df.sample(900, random_state=42), x="email_open_rate", y="monetary_clv_usd", hue="customer_segment", alpha=0.6, s=30, ax=axes[1])
    axes[1].set_title("Email Engagement vs. Customer Lifetime Value", fontweight="bold")
    axes[1].set_xlabel("Email Open Rate")
    axes[1].set_ylabel("Monetary CLV (USD)")
    plt.tight_layout()
    fig.savefig(out_dir / "marketing_channel_ltv_response.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Chart 3: Omnichannel lift
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    plot_df = df.assign(channel_mode=df["omnichannel_active"].map({False: "Single-Channel", True: "Omnichannel (Web+App)"}))
    sns.boxplot(data=plot_df, x="channel_mode", y="monetary_clv_usd", hue="channel_mode", palette=["#94A3B8", "#2563EB"], legend=False, ax=axes[0])
    axes[0].set_title(f"Omnichannel CLV Premium (p = {omni_p:.2e})", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Lifetime Value (USD)")

    resp_omni = (plot_df.groupby("channel_mode")["campaign_accepted"].mean() * 100).reset_index()
    sns.barplot(data=resp_omni, x="channel_mode", y="campaign_accepted", hue="channel_mode", palette=["#94A3B8", "#0D9488"], legend=False, ax=axes[1])
    for idx, val in enumerate(resp_omni["campaign_accepted"]):
        axes[1].text(idx, val + 0.8, f"{val:.1f}%", ha="center", fontweight="bold")
    axes[1].set_ylim(0, resp_omni["campaign_accepted"].max() + 8)
    axes[1].set_title("Campaign Conversion: Single-Channel vs. Omnichannel", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Campaign Acceptance (%)")
    plt.tight_layout()
    fig.savefig(out_dir / "marketing_omnichannel_engagement.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "vip_clv_share_pct": float(seg_summary.loc["VIP", "clv_share_pct"]),
        "vip_mean_clv_usd": float(seg_summary.loc["VIP", "avg_clv_usd"]),
        "at_risk_mean_clv_usd": float(seg_summary.loc["At-Risk", "avg_clv_usd"]),
        "omnichannel_mean_clv_usd": round(float(omni_clv.mean()), 2),
        "single_channel_mean_clv_usd": round(float(single_clv.mean()), 2),
        "omnichannel_mannwhitney_p": float(omni_p),
        "overall_campaign_accept_pct": round(float(df["campaign_accepted"].mean() * 100), 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_analysis(), indent=2))
