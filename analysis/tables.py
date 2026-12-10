"""Small aggregate table views shared by the notebook and review tooling."""

import pandas as pd

from analysis.common import NUMERIC

FEATURE_HIGHLIGHT_FIELDS = (
    "sensor_consistency", "handshake_ms", "retry_count", "step_ratio", "ua_major",
    "permission_count", "sensor_count", "noise_a", "process_count",
)


def weekday_table(audit):
    """Align integer/float JSON keys to the production Monday=0 convention."""
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    table = pd.DataFrame(0, index=days + ['Missing timestamp'], columns=['train', 'stream'])
    for dataset in table:
        for key, count in audit[dataset]['temporal']['utc_weekday']['counts'].items():
            if key == '<missing>':
                name = 'Missing timestamp'
            else:
                day = float(key)
                if not day.is_integer() or not 0 <= day <= 6:
                    raise ValueError('Unexpected weekday key in audit aggregates')
                name = days[int(day)]
            table.loc[name, dataset] += count
    return table.astype(int)


def feature_highlights(audit):
    """An illustrative descriptive subset, not predictive feature selection."""
    measures = {
        "Spearman rho (all train)": "session_spearman_with_label",
        "Spearman rho (outside top-six positive accounts)": "session_spearman_excluding_top6_positive_accounts",
        "Between-account variance share": "between_account_variance_fraction",
        "Within-account Pearson r": "within_account_pearson_with_label",
    }
    return pd.DataFrame([
        {"Feature": name, **{title: audit["train"]["dependence"][name][key]
                             for title, key in measures.items()}}
        for name in FEATURE_HIGHLIGHT_FIELDS
    ]).set_index("Feature")


def integrity_table(audit):
    return pd.DataFrame({name: {key: audit["integrity"][name][key] for key in
                        ("logical_records", "columns", "unique_sessions", "unique_accounts",
                         "duplicate_id_excess", "duplicate_record_excess", "anomalous_records")}
                         for name in ("train", "stream")})


def numeric_table(audit):
    records=[]
    for name in NUMERIC:
        item=audit["train"]["numeric"][name]
        d=item["all"]
        records.append({"field":name,"finite":d["finite"],"missing":item["missing"],
                        "min":d["quantiles"]["0.0"],"p01":d["quantiles"]["0.01"],
                        "median":d["quantiles"]["0.5"],"p99":d["quantiles"]["0.99"],
                        "max":d["quantiles"]["1.0"],"mean":d["mean"],"SD":d["std_ddof1"],
                        "skew":d["skew"],"IQR_outliers":d["iqr_outliers"],
                        "top_value_share":d["top_value_share"],"unique":d["unique"]})
    return pd.DataFrame(records).set_index("field")


def class_table(audit, fields):
    return pd.DataFrame([{
        "field":name, "label0_mean":audit["train"]["numeric"][name]["by_class"]["0"]["mean"],
        "label1_mean":audit["train"]["numeric"][name]["by_class"]["1"]["mean"],
        **{k:audit["train"]["dependence"][name][k] for k in
           ("session_spearman_with_label", "session_spearman_excluding_top6_positive_accounts",
            "between_account_variance_fraction", "within_account_pearson_with_label")}}
        for name in fields]).set_index("field")


def categorical_table(audit, fields):
    records=[]
    for name in fields:
        data=audit["train"]["categorical"][name]
        for category,counts in data["by_class"].items():
            records.append({"field":name,"category":category,"sessions":counts["negative"]+counts["positive"],
                            "positives":counts["positive"],"prevalence":counts["prevalence"],
                            "Cramers_V":data["cramers_v_unadjusted"]})
    return pd.DataFrame(records)


def split_table(splits):
    return pd.DataFrame([{"split":r["split"], "fold":str(r["fold"]),
                          **{f"{side}_{key}":r[side][key] for side in ("train","validation")
                             for key in ("sessions","accounts","positive","negative","prevalence","positive_containing_accounts","positive_heavy_accounts_present")},
                          **{key:r[key] for key in ("account_overlap","strict_temporal_separation","utilization_fraction","unseen_account_class_feasible")}}
                         for r in splits["candidates"]])


def missing_table(audit):
    records=[]
    for name in ("sensor_consistency","battery_level"):
        for label in ("0","1"):
            table=audit["train"]["missingness"]["by_class"][name][label]
            records.append({"field":name,"label":label,"blank":table.get("1",0),
                            "class_sessions":sum(table.values()),"blank_rate":table.get("1",0)/sum(table.values())})
    return pd.DataFrame(records)


def shift_table(audit):
    return pd.DataFrame(audit["train_stream"]["numeric"]).T.sort_values("ks_statistic",ascending=False)
