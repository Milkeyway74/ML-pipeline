# Business Report: Fraud Detection Model

## Executive Summary
- **Model**: xgboost
- **Status**: READY
- **ROC-AUC**: 0.9801
- **Business Impact**: $132.00
- **Recommendation**: Модель отличного качества. Рекомендуется к немедленному внедрению.

## Performance Metrics
| Metric | Value |
|--------|-------|
| ROC-AUC | 0.9801 |
| Average Precision | 0.8959 |
| Precision | 0.8776 |
| Recall | 0.8776 |
| F1-Score | 0.8776 |

## Business Impact
| Metric | Value |
|--------|-------|
| Fraud Capture Rate | 87.76% |
| False Alarm Rate | 0.02% |
| Frauds Caught | 86 |
| Frauds Missed | 12 |
| False Alarms | 12 |

## Cost Analysis
| Cost Type | Amount |
|-----------|--------|
| False Positive Cost (per case) | $1.00 |
| False Negative Cost (per case) | $10.00 |
| Total FP Cost | $12.00 |
| Total FN Cost | $120.00 |
| **Total Cost** | **$132.00** |
| Cost per Transaction | $0.0023 |

## Threshold Analysis
- **Current Threshold**: 0.200
- **Cost-Optimal Threshold**: 0.190
- **Suggested Action**: Порог 0.200 сбалансирован. Рекомендуется оставить как есть.

---

*Report generated on: 2026-01-29T13:32:26.499568*
