"""Reproducible raw-value audit and descriptive EDA. No model fitting."""

from __future__ import annotations

import argparse
import itertools
import platform
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import ks_2samp, wasserstein_distance

from analysis.common import (
    CATEGORICAL, COUNT_FIELDS, NUMERIC, analytical_frame, categorical_summary,
    distribution, number, parse_sensor, parse_ua, private_directory, read_raw,
    sha256, timestamp, write_json,
)


def association(a, b, method="pearson"):
    paired = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(paired) < 2 or paired.a.nunique() < 2 or paired.b.nunique() < 2:
        return None
    return paired.a.corr(paired.b, method=method)


def raw_audit(rows, info, labelled):
    issues = []
    states = {name: Counter() for name in info["header"]}
    numeric_states = {name: Counter() for name in NUMERIC}
    numeric_bad_tokens = {name: Counter() for name in NUMERIC}
    lexical = {name: Counter() for name in NUMERIC}
    sensor_issues, timestamp_states, ua_formats = Counter(), Counter(), Counter()
    permission_quality, timezone_forms = Counter(), Counter()
    nested_keys, sensor_types, sensor_stat_types = Counter(), Counter(), Counter()
    os_mismatch = channel_mismatch = 0
    normalized_ua = Counter()
    raw_ua = Counter()
    normalized_formats, version_counts = {}, Counter()
    for i, row in enumerate(rows, 1):
        found = []
        for name, raw in row.items():
            # All input values remain strings until field-specific validation.
            state = ("blank" if raw == "" else "whitespace_only" if not raw.strip()
                     else "literal_N/A" if raw == "N/A" else "literal_dash" if raw == "-"
                     else "literal_null" if raw.lower() in {"null", "none", "nan"} else "nonempty")
            states[name][state] += 1
        for name in NUMERIC:
            value, state = number(row[name])
            numeric_states[name][state] += 1
            if state == "finite":
                form = ("integer_literal" if re.fullmatch(r"[+-]?\d+", row[name]) else
                        "decimal_literal" if re.fullmatch(r"[+-]?\d+\.\d+", row[name]) else "other_float_literal")
                lexical[name][form] += 1
            if state in {"malformed", "nonfinite"}:
                numeric_bad_tokens[name][row[name]] += 1
                found.append({"field": name, "kind": state, "raw": row[name]})
            elif state == "blank" and name not in {"sensor_consistency", "battery_level"}:
                found.append({"field": name, "kind": "unexpected_blank", "raw": ""})
            if value is not None and name in COUNT_FIELDS and (value < 0 or not value.is_integer()):
                found.append({"field": name, "kind": "count_domain_review", "raw": row[name]})
            if value is not None and name == "hour_of_day" and (not value.is_integer() or not 0 <= value < 24):
                found.append({"field": name, "kind": "hour_domain", "raw": row[name]})
        dt, state = timestamp(row["event_ts"])
        timestamp_states[state] += 1
        if state != "valid":
            found.append({"field": "event_ts", "kind": state, "raw": row["event_ts"]})
        else:
            raw = row["event_ts"]
            timezone_forms["Z" if raw.endswith("Z") else raw[-6:]] += 1
        payload, errors = parse_sensor(row["sensor_payload"])
        if payload == {}:
            sensor_issues["valid_empty"] += 1
        for error in errors:
            sensor_issues[error] += 1
            found.append({"field": "sensor_payload", "kind": error, "raw": row["sensor_payload"]})
        if payload is not None:
            for sensor, stats in payload.items():
                sensor_types[sensor] += 1
                if isinstance(stats, dict):
                    nested_keys[";".join(sorted(stats))] += 1
                    for stat, value in stats.items():
                        sensor_stat_types[f"{stat}:{type(value).__name__}"] += 1
        raw = row["granted_permissions"]
        parts = raw.split(";") if raw else []
        tokens = [part.strip().lower() for part in parts]
        if not raw:
            permission_quality["blank_ambiguous_empty_or_missing"] += 1
        if any(not part for part in tokens):
            permission_quality["empty_token_rows"] += 1
        if any(not part.replace(".", "").replace("_", "").isalnum() for part in tokens):
            permission_quality["lexically_unusual_rows"] += 1
            found.append({"field": "granted_permissions", "kind": "lexically_unusual", "raw": raw})
        if len(tokens) != len(set(tokens)):
            permission_quality["duplicate_token_rows"] += 1
        if parts != tokens:
            permission_quality["normalization_changed_rows"] += 1
        if tokens != sorted(tokens):
            permission_quality["not_lexicographically_sorted_rows"] += 1
        ua = parse_ua(row["client_ua"])
        if ua is None:
            ua_formats["unparsed"] += 1
            found.append({"field": "client_ua", "kind": "unparsed", "raw": row["client_ua"]})
        else:
            ua_formats[str(ua["format"])] += 1
            os_mismatch += ua["os"] != row["os_family"].lower()
            channel_mismatch += ua["channel"] != row["app_build_channel"].lower()
            normalized_ua[(ua["major"], ua["minor"], ua["patch"], ua["os"], ua["channel"])] += 1
            key = (ua["major"], ua["minor"], ua["patch"], ua["os"], ua["channel"])
            normalized_formats.setdefault(key, set()).add(ua["format"])
            version_counts[f'{ua["major"]}.{ua["minor"]}.{ua["patch"]}'] += 1
        raw_ua[row["client_ua"]] += 1
        for identity in ("session_id", "account_id"):
            if not row[identity].strip():
                found.append({"field": identity, "kind": "missing_identity", "raw": row[identity]})
        if labelled and row["label"] not in {"0", "1"}:
            found.append({"field": "label", "kind": "invalid_label", "raw": row["label"]})
        if found:
            issues.append({"record_index": i, "session_id": row["session_id"], "issues": found})
    session_counts = Counter(row["session_id"] for row in rows)
    values = [tuple(row[name] for name in info["header"]) for row in rows]
    nonid = [tuple(row[name] for name in info["header"] if name not in {"session_id", "account_id"}) for row in rows]
    info.update({"unique_sessions": len(session_counts),
                 "unique_accounts": len({r["account_id"] for r in rows}),
                 "duplicate_id_excess": sum(n-1 for n in session_counts.values()),
                 "duplicate_record_excess": len(values)-len(set(values)),
                 "duplicate_without_identifiers_excess": len(nonid)-len(set(nonid)),
                 "raw_representations": states, "numeric_states": numeric_states,
                 "numeric_lexical_forms": lexical,
                 "numeric_bad_tokens": numeric_bad_tokens,
                 "timestamp_states": timestamp_states, "timezone_forms": timezone_forms,
                 "sensor_issues": sensor_issues, "sensor_vocabulary": sensor_types,
                 "sensor_nested_key_sets": nested_keys, "sensor_stat_types": sensor_stat_types,
                 "permission_quality": permission_quality, "ua_formats": ua_formats,
                 "ua_os_mismatch": os_mismatch, "ua_channel_mismatch": channel_mismatch,
                 "ua_raw_cardinality": len(raw_ua), "ua_normalized_cardinality": len(normalized_ua),
                 "ua_equivalent_format_coverage_counts": Counter(len(v) for v in normalized_formats.values()),
                 "ua_version_counts": version_counts,
                 "anomalous_records": len(issues),
                 "anomalies_by_field": Counter(x["field"] for r in issues for x in r["issues"])})
    if labelled:
        info["labels"] = Counter(r["label"] for r in rows)
    return info, issues


def dependence(frame, fields):
    """Aggregate within/between-account descriptors; no significance claims."""
    result = {}
    groups = frame.groupby("account_id", sort=True)
    heavy = groups.label.sum().sort_values(ascending=False).head(6).index
    account_means = groups[list(fields) + ["label"]].mean()
    for name in fields:
        x = frame[name].astype(float)
        centered = x - groups[name].transform("mean")
        observed = x.notna()
        paired_labels = frame.label.where(observed)
        label_centered = paired_labels - paired_labels.groupby(frame.account_id).transform("mean")
        total_ss = ((x - x.mean())**2).sum()
        within_ss = (centered**2).sum()
        rest = frame.loc[~frame.account_id.isin(heavy)]
        result[name] = {
            "between_account_variance_fraction": 1-within_ss/total_ss if total_ss else None,
            "accounts_constant_observed": int(groups[name].nunique().le(1).sum()),
            "accounts_with_observations": int(groups[name].count().gt(0).sum()),
            "within_account_pearson_with_label": association(centered[observed], label_centered[observed]),
            "between_account_mean_spearman_with_prevalence": association(account_means[name], account_means.label, "spearman"),
            "session_spearman_with_label": association(x, frame.label, "spearman"),
            "session_spearman_excluding_top6_positive_accounts": association(rest[name], rest.label, "spearman"),
            "class_means_equal_account_weight": {
                str(label): part.groupby("account_id")[name].mean().mean()
                for label, part in frame.groupby("label")},
        }
    return result


def temporal_summary(frame, labelled):
    valid = frame.timestamp.dropna()
    offsets = frame.groupby("account_id").hour_offset
    result = {"minimum_utc": valid.min(), "maximum_utc": valid.max(),
              "valid_count": len(valid), "adjacent_decreases_ignoring_missing": int(valid.diff().lt(pd.Timedelta(0)).sum()),
              "tied_timestamp_excess": len(valid)-valid.nunique(),
              "exact_hour_matches": int(frame.hour_offset.eq(0).sum()),
              "offset_modulo24_counts": frame.hour_offset.value_counts().sort_index().to_dict(),
              "accounts_single_offset": int(offsets.nunique().eq(1).sum()),
              "offset_cardinality_per_account": distribution(offsets.nunique()),
              "maximum_modal_offset_share": offsets.apply(lambda x: x.value_counts(normalize=True).max()).max()}
    for name in ("utc_hour", "utc_weekday", "hour_of_day", "hour_offset"):
        result[name] = categorical_summary(frame, name, labelled)
    if labelled:
        daily = frame.assign(day=frame.timestamp.dt.floor("D")).groupby("day").label.agg(["size", "sum", "mean"])
        result["daily_counts"] = daily.to_dict(orient="index")
    return result


def cooccurrence(frame, fields):
    x = frame[list(fields)].fillna(0).astype(int)
    # Invalid payloads are excluded, not interpreted as absent sensors.
    valid = frame[list(fields)].notna().all(axis=1)
    x = x.loc[valid]
    joint = x.T.dot(x)
    counts = x.sum()
    union = counts.to_numpy()[:, None] + counts.to_numpy()[None, :] - joint.to_numpy()
    jaccard = np.divide(joint.to_numpy(), union, out=np.zeros_like(union, dtype=float), where=union>0)
    return {"denominator_valid_rows": len(x), "joint_counts": joint.to_dict(),
            "jaccard": pd.DataFrame(jaccard, index=fields, columns=fields).to_dict()}


def eta_squared(frame, numeric, categorical):
    sub = frame[[numeric, categorical]].dropna()
    grand = sub[numeric].mean()
    grouped = sub.groupby(categorical)[numeric].agg(["size", "mean"])
    total = ((sub[numeric]-grand)**2).sum()
    return (((grouped["mean"]-grand)**2)*grouped["size"]).sum()/total if total else None


def categorical_pair_v(frame, a, b):
    table = pd.crosstab(frame[a], frame[b]).to_numpy()
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / table.sum()
    chi = np.divide((table-expected)**2, expected, out=np.zeros_like(expected), where=expected>0).sum()
    denom = table.sum()*min(table.shape[0]-1, table.shape[1]-1)
    return np.sqrt(chi/denom) if denom else None


def explore(rows, frame, labelled):
    derived = [c for c in frame if c.startswith(("sensor_", "sensor:", "permission:", "ua_"))
               and pd.api.types.is_numeric_dtype(frame[c])]
    fields = list(dict.fromkeys(list(NUMERIC) + ["utc_hour", "utc_weekday", "hour_offset", "permission_count"] + derived))
    numeric = {}
    for name in fields:
        numeric[name] = {"all": distribution(frame[name]), "missing": int(frame[name].isna().sum())}
        if labelled:
            numeric[name]["by_class"] = {str(label): distribution(part[name]) for label, part in frame.groupby("label")}
    categories = list(CATEGORICAL) + ["ua_format", "ua_major", "ua_minor", "ua_patch", "permission_count", "sensor_count"]
    categorical = {name: categorical_summary(frame, name, labelled) for name in categories}
    for prefix in ("sensor_present:", "permission:"):
        for name in (c for c in frame if c.startswith(prefix)):
            categorical[name] = categorical_summary(frame, name, labelled)
    combinations = Counter(";".join(sorted(set(r["granted_permissions"].split(";")))) if r["granted_permissions"] else "<blank>" for r in rows)
    ordered = Counter(r["granted_permissions"] for r in rows)
    canonical_orders = {}
    for raw in ordered:
        canonical = ";".join(sorted(set(raw.split(";"))))
        canonical_orders.setdefault(canonical, set()).add(raw)
    result = {"numeric": numeric, "categorical": categorical,
              "permission_combinations": {"unique_sets": len(combinations), "unique_ordered_strings": len(ordered),
                                          "sets_with_multiple_orders": sum(len(v)>1 for v in canonical_orders.values()),
                                          "top20_set_counts": dict(combinations.most_common(20)),
                                          "count_distribution": frame.permission_count.value_counts().sort_index().to_dict()},
              "temporal": temporal_summary(frame, labelled),
              "sensor_cooccurrence": cooccurrence(frame, [c for c in frame if c.startswith("sensor_present:")]),
              "permission_cooccurrence": cooccurrence(frame, [c for c in frame if c.startswith("permission:")]),
              "pearson": frame[fields].corr().to_dict(),
              "spearman": frame[fields].corr(method="spearman").to_dict(),
              "structured_category_pairs_cramers_v": {f"{a}|{b}": categorical_pair_v(frame, a, b) for a,b in itertools.combinations(CATEGORICAL, 2)},
              "structured_numeric_category_eta_squared": {f"{a}|{b}": eta_squared(frame, a, b) for a in NUMERIC for b in CATEGORICAL}}
    if labelled:
        missing = frame[["sensor_consistency", "battery_level"]].isna().astype(int)
        result["missingness"] = {
            "patterns": missing.value_counts().rename("count").reset_index().to_dict(orient="records"),
            "phi": missing.corr().iloc[0,1],
            "by_class": {name: pd.crosstab(missing[name], frame.label).to_dict() for name in missing},
            "by_category_missing_rates": {name: frame.assign(missing=missing[name]).groupby(list(CATEGORICAL)).missing.agg(["size", "mean"]).reset_index().to_dict(orient="records") for name in missing},
            "account_missing_rate_distributions": {name: distribution(missing[name].groupby(frame.account_id).mean()) for name in missing},
            "missing_indicator_spearman": {name: {field: association(frame[field], missing[name], "spearman") for field in NUMERIC} for name in missing},
        }
        result["dependence"] = dependence(frame, fields)
        cat_dependence = {}
        positive_totals = frame.groupby("account_id").label.sum()
        heavy = positive_totals.nlargest(6).index
        for name in list(CATEGORICAL) + [c for c in frame if c.startswith(("sensor_present:", "permission:"))] + ["ua_format", "ua_major"]:
            rest = frame.loc[~frame.account_id.isin(heavy)]
            cat_dependence[name] = {
                "account_cardinality_distribution": distribution(frame.groupby("account_id")[name].nunique()),
                "association_excluding_top6": categorical_summary(rest, name),
                "class_category_equal_account_mean_shares": {
                    str(label): pd.crosstab(part.account_id, part[name], normalize="index").mean().to_dict()
                    for label, part in frame.groupby("label")},
            }
        result["categorical_account_dependence"] = cat_dependence
    return result


def accounts(frame):
    table = frame.groupby("account_id").label.agg(sessions="size", positives="sum", prevalence="mean")
    table["negatives"] = table.sessions - table.positives
    positives = table.positives.sort_values(ascending=False)
    result = {"accounts": len(table), "sessions_per_account": distribution(table.sessions),
              "positive_sessions_per_account": distribution(table.positives),
              "negative_sessions_per_account": distribution(table.negatives),
              "positive_prevalence_per_account": distribution(table.prevalence),
              "positive_containing_accounts": int(table.positives.gt(0).sum()),
              "all_positive_accounts": int(table.negatives.eq(0).sum()),
              "mixed_label_accounts": int((table.positives.gt(0)&table.negatives.gt(0)).sum()),
              "top_positive_account_counts_ranked": positives.head(10).tolist(),
              "top6_positives": int(positives.head(6).sum()),
              "top6_share": positives.head(6).sum()/positives.sum(),
              "outside_top6_positives": int(positives.iloc[6:].sum()),
              "effective_positive_account_count_inverse_simpson": 1/((positives/positives.sum())**2).sum(),
              "account_prevalence_bins": pd.cut(table.prevalence, [-.001, 0, .01, .05, .5, .9, 1]).value_counts(sort=False).astype(int).rename(index=str).to_dict()}
    return result, table


def shift(train, stream, train_rows, stream_rows):
    numeric = {}
    fields = list(NUMERIC) + [c for c in train if c.startswith(("sensor", "permission", "ua_", "utc_")) and c in stream and pd.api.types.is_numeric_dtype(train[c])]
    for name in fields:
        a, b = train[name].dropna(), stream[name].dropna()
        if a.empty or b.empty:
            continue
        scale = a.quantile(.75)-a.quantile(.25)
        numeric[name] = {"train_count": len(a), "stream_count": len(b),
                         "missing_rate_difference_stream_minus_train": stream[name].isna().mean()-train[name].isna().mean(),
                         "ks_statistic": ks_2samp(a, b).statistic,
                         "wasserstein": wasserstein_distance(a, b),
                         "wasserstein_over_train_iqr": wasserstein_distance(a, b)/scale if scale else None,
                         "train_mean": a.mean(), "stream_mean": b.mean(),
                         "train_median": a.median(), "stream_median": b.median()}
    categories = {}
    for name in CATEGORICAL:
        a, b = train[name].value_counts(normalize=True), stream[name].value_counts(normalize=True)
        categories[name] = {"train_shares": a.to_dict(), "stream_shares": b.to_dict(),
                            "total_variation": .5*(a.subtract(b, fill_value=0)).abs().sum(),
                            "unseen_stream_categories": sorted(set(b.index)-set(a.index))}
    vocab = {}
    for prefix in ("sensor_present:", "permission:"):
        vocab[prefix] = {"train": sorted(c.removeprefix(prefix) for c in train if c.startswith(prefix)),
                         "stream": sorted(c.removeprefix(prefix) for c in stream if c.startswith(prefix))}
        vocab[prefix]["unseen_stream"] = sorted(set(vocab[prefix]["stream"])-set(vocab[prefix]["train"]))
    for name in ("sensor_count", "permission_count", *NUMERIC):
        if name in numeric:
            numeric[name]["account_equal_mean_train"] = train.groupby("account_id")[name].mean().mean()
            numeric[name]["account_equal_mean_stream"] = stream.groupby("account_id")[name].mean().mean()
    return {"numeric": numeric, "categorical": categories, "raw_vocabulary": vocab,
            "sessions_per_stream_account": distribution(stream.groupby("account_id").size()),
            "timestamp_ranges_overlap": bool(max(train.timestamp.min(), stream.timestamp.min()) <= min(train.timestamp.max(), stream.timestamp.max())),
            "ua_normalized_unseen_combinations": len({tuple(parse_ua(r["client_ua"])[k] for k in ("major","minor","patch","os","channel")) for r in stream_rows if parse_ua(r["client_ua"])} - {tuple(parse_ua(r["client_ua"])[k] for k in ("major","minor","patch","os","channel")) for r in train_rows if parse_ua(r["client_ua"])})}


def run(train_path, stream_path, out, private_dir):
    out = Path(out)
    private_dir = private_directory(private_dir)
    train_rows, train_info = read_raw(train_path, True)
    stream_rows, stream_info = read_raw(stream_path, False)
    train_info, train_issues = raw_audit(train_rows, train_info, True)
    stream_info, stream_issues = raw_audit(stream_rows, stream_info, False)
    train, stream = analytical_frame(train_rows), analytical_frame(stream_rows)
    account_summary, account_table = accounts(train)
    overlap = {key: len(set(train[key]) & set(stream[key])) for key in ("session_id", "account_id")}
    result = {"method": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                         "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                         "purpose": "Descriptive development EDA; no predictive models, hypothesis tests or preprocessing fit.",
                         "outliers": "Tukey 1.5 IQR descriptive flags, not invalidity or removal rules.",
                         "near_constant_review": "Top value share >= 0.99 is a descriptive review threshold only.",
                         "unknown": "No external sensor/permission vocabulary is supplied; unseen relative to train is descriptive only.",
                         "account_diagnostic": "Top six accounts ranked by observed positive count, selected solely for concentration sensitivity description; never a feature-selection rule."},
              "integrity": {"train": train_info, "stream": stream_info, "cross_dataset_overlap": overlap,
                            "train_only_columns": sorted(set(train_info["header"])-set(stream_info["header"])),
                            "stream_only_columns": sorted(set(stream_info["header"])-set(train_info["header"]))},
              "train": explore(train_rows, train, True), "stream": explore(stream_rows, stream, False),
              "accounts": account_summary, "train_stream": shift(train, stream, train_rows, stream_rows)}
    histograms = {}
    for name in NUMERIC:
        values = train[name].dropna()
        edges = np.histogram_bin_edges(values, bins=30)
        histograms[name] = {"edges": edges.tolist(),
                            "label0": np.histogram(train.loc[train.label.eq(0), name].dropna(), bins=edges)[0].tolist(),
                            "label1": np.histogram(train.loc[train.label.eq(1), name].dropna(), bins=edges)[0].tolist(),
                            "train": np.histogram(values, bins=edges)[0].tolist(),
                            "stream": np.histogram(stream[name].dropna(), bins=edges)[0].tolist(),
                            "stream_outside_train_range": int(((stream[name]<edges[0]) | (stream[name]>edges[-1])).sum())}
    result["histograms"] = histograms
    # Sensitive evidence never enters the public result object.
    write_json(private_dir / "anomalies.json", {"train": train_issues, "stream": stream_issues})
    account_table.to_csv(private_dir / "accounts.csv")
    write_json(private_dir / "temporal_accounts.json", {
        name: frame.groupby("account_id").hour_offset.value_counts().to_dict()
        for name, frame in (("train", train), ("stream", stream))})
    write_json(out / "audit.json", result)
    if sha256(train_path) != train_info["sha256"] or sha256(stream_path) != stream_info["sha256"]:
        raise RuntimeError("Source changed during analysis")
    return result, train, stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/sessions_train.csv")
    parser.add_argument("--stream", default="data/stream_sessions.csv")
    parser.add_argument("--out", default="reports/phase1")
    parser.add_argument("--private-dir", required=True)
    args = parser.parse_args()
    result, _, _ = run(args.train, args.stream, args.out, args.private_dir)
    print({name: {k: result["integrity"][name][k] for k in ("logical_records", "columns", "anomalous_records")}
           for name in ("train", "stream")})


if __name__ == "__main__":
    main()
