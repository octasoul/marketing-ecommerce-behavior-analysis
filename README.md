# Marketing & E-Commerce Behavior Analysis

> **The Manhattan Project · Data Science & EDA Portfolio — EDA Project 9**

Customer lifecycle & RFM cohort analytics over **3,000 retail shoppers**, evaluating VIP revenue concentration, channel lifetime value (`CLV`), email open-rate response, and omnichannel (`Web + App`) revenue lift.

## Verified Key Findings & Metrics

| Metric | Value |
|---|---|
| Rows | `3000` |
| Columns | `16` |
| Missing Values | `0` |
| Vip Clv Share Pct | `50.76` |
| Vip Mean Clv Usd | `3,535.78` |
| At Risk Mean Clv Usd | `154.18` |
| Omnichannel Mean Clv Usd | `1,702.53` |
| Single Channel Mean Clv Usd | `300.15` |
| Omnichannel Mannwhitney P | `0.0` |
| Overall Campaign Accept Pct | `28.77` |

## Visualizations

![Marketing Rfm Segment Clv](outputs/marketing_rfm_segment_clv.png)

![Marketing Channel Ltv Response](outputs/marketing_channel_ltv_response.png)

![Marketing Omnichannel Engagement](outputs/marketing_omnichannel_engagement.png)

## Project Structure

```text
├── data/marketing_ecommerce_behavior.csv
├── notebooks/marketing_ecommerce_behavior_eda.ipynb
├── outputs/
│   ├── channel_ltv_summary.csv
│   ├── marketing_channel_ltv_response.png
│   ├── marketing_omnichannel_engagement.png
│   ├── marketing_rfm_segment_clv.png
│   ├── rfm_segment_summary.csv
│   └── summary.json
├── src/
│   ├── __init__.py
│   ├── generate_data.py
│   └── analyze.py
├── tests/test_eda.py
├── requirements.txt
└── README.md
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.generate_data
python -m src.analyze
python -m pytest -v
```
