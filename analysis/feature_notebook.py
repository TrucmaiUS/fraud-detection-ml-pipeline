"""Generate and fresh-kernel execute the Phase 2 feature/preprocessing walkthrough.

Only public aggregate evidence and synthetic row examples are used. Optional external
narrative JSON reuses every code cell for a private translated edition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

import nbformat as nbf
from nbclient import NotebookClient

CELLS = []


def md(key, text):
    CELLS.append(("markdown", key, text.strip()))


def code(text):
    CELLS.append(("code", None, text.strip()))


md("title", r"""
# Feature engineering and preprocessing: from a raw session to model-ready inputs

**Phase 2 supplementary walkthrough — accepted implementation: `40e3f79`.**

This notebook explains the implemented 69-slot source contract, recovery and eligibility,
then the fitted representations for Logistic Regression, Random Forest, HistGradientBoosting,
MLP and the Dummy reference. Every row-level example is **synthetic**. Actual-data results
are read from the accepted, publication-safe Phase 1/2 aggregate evidence. No original CSV,
private identity, frozen assignment or intermediate fitted object is loaded or displayed.

Read each explanation, inspect the executed table or chart, then read its interpretation.
The cells call production functions; presentation helpers create fixtures and tables only.
There is no notebook-specific feature parser or preprocessing algorithm.

**Scope:** deterministic extraction and preprocessing-only demonstrations. No classifier
training, predictions, performance metrics, imbalance experiment or predictive ablation.
Feature-level parity is verified; full classifier-score/artifact parity T08 is deferred.
""")
code(r"""
import hashlib
import json
import math
import pickle
import platform
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from IPython.display import display

from fraud_pipeline.features import extract_record
from fraud_pipeline.validation import IdentityPolicy, RawRecord, process_record, validate_header
from fraud_pipeline.schema import (FEATURE_NAMES, NUMERIC, CATEGORICAL, STREAM_COLUMNS,
    SENSORS, SENSOR_FEATURES, TIME_FEATURES, PERMISSION_FEATURES, UA_FEATURES,
    canonical_frame, feature_names_for, load_contract)
from fraud_pipeline.preprocessing import ModelPreprocessor, MISSING_CATEGORY

root = Path.cwd()
schema = load_contract()
policy = json.loads((root / 'configs/preprocessing.v1.json').read_text())
evidence = json.loads((root / 'reports/phase2/verification.json').read_text())
audit = json.loads((root / 'reports/phase1/audit.json').read_text())
freeze = json.loads((root / 'reports/phase1/evaluation_freeze.json').read_text())
pd.set_option('display.max_rows', 80)
pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', None)
pd.set_option('display.float_format', lambda value: f'{value:.6g}')
plt.rcParams.update({'figure.dpi': 110, 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titleweight': 'bold'})
COLORS = ['#247B8E', '#E7A33E', '#6E64A5', '#4E9D74', '#CC6B55', '#718092']
assert platform.python_version() == policy['runtime']['python']
assert schema['schema_version'] == evidence['schema_version'] == '1.0.0'
rebinding = json.loads((root / 'artifacts/compatibility_rebinding.a20.json').read_text())['binding_change']
for name, expected in evidence['implementation_sha256'].items():
    # The retained feature report predates the parser fix; verify its exact old
    # binding and the documented current binding without rewriting that report.
    if name == 'features.py':
        assert expected == rebinding['before_sha256']
        expected = rebinding['after_sha256']
    assert hashlib.sha256((root / 'src/fraud_pipeline' / name).read_bytes()).hexdigest() == expected
display(pd.DataFrame({'version': {'Python': platform.python_version(),
    'scikit-learn': version('scikit-learn'), 'pandas': version('pandas'),
    'NumPy': version('numpy'), 'canonical schema': schema['schema_version']}}))
""")
md("overview", r"""
## 1. What Phase 1 changed about the design

The raw columns are not interchangeable with ready-to-fit predictors. The audit found
eight sensor types with nested statistics, ten permission tokens and three equivalent UA
layouts. UA OS/channel matched structured copies, so only version components add UA base
slots. Structured `hour_of_day` usually disagreed with UTC hour; its business meaning is
uncertain, so neither source overwrites the other. Ordinary blanks occur in sensor
consistency/battery, while eight stream records have separate damaged fields.

Repeated-account dependence changes evaluation: 140 training accounts are disjoint from
40 stream accounts, and six accounts contain 583/646 positives. Unseen-account S03 grouping
is therefore essential. EDA associations are descriptive; they did not authorize dropping
noise fields or asserting predictive contribution. The 69-slot design is an approved
representation, not a conclusion about feature importance.

The following table reads retained findings rather than rerunning EDA or validation.
""")
code(r"""
display(pd.DataFrame({
    'Finding': ['Training / stream accounts', 'Cross-file account overlap',
                'Positive sessions outside six dominant accounts', 'UTC / structured-hour exact matches',
                'UA formats', 'Damaged stream records'],
    'Retained evidence': [
        f"{audit['integrity']['train']['unique_accounts']} / {audit['integrity']['stream']['unique_accounts']}",
        audit['integrity']['cross_dataset_overlap']['account_id'],
        audit['accounts']['outside_top6_positives'],
        '616 / 15,368 train; 207 / 4,428 valid-timestamp stream',
        '3 layouts; normalized OS/channel agree with structured sources',
        sum(evidence['datasets']['stream']['issue_counts'].values())],
    'Design implication': ['Group-aware evaluation', 'Stream is never training data',
        'Uncertain generalization from few positive-heavy groups', 'Keep separate provenance',
        'UA version only; compare OS/channel as metadata', 'Recover fields, preserve usable sources']
}))

def flow(ax, labels, colors=None):
    ax.set_xlim(0, len(labels)); ax.set_ylim(0, 1); ax.axis('off')
    for i, label in enumerate(labels):
        color = (colors or ['#E7F1F3'] * len(labels))[i]
        ax.add_patch(FancyBboxPatch((i+.04, .2), .88, .6, boxstyle='round,pad=0.02',
                                   facecolor=color, edgecolor='#526B73'))
        ax.text(i+.48, .5, label, ha='center', va='center', fontsize=9)
        if i < len(labels)-1:
            ax.annotate('', (i+1.03, .5), (i+.93, .5), arrowprops={'arrowstyle': '->'})
fig, ax = plt.subplots(figsize=(14, 2.1))
flow(ax, ['Raw 24 / 25\nfields', 'Validate identity\nand source states',
          'Deterministic\n69 base slots', 'Eligibility before\nimputation',
          'Train-fitted\npreprocessing', 'Classifier\n(deferred)'])
ax.set_title('Implemented feature boundary and future classifier — architecture illustration')
plt.show(); plt.close(fig)
""")
md("overview_after", r"""
**Interpretation.** Extraction is deterministic and does not learn medians, means or a
vocabulary from data. Preprocessing learns those quantities only from a training partition.
An inference call reuses fitted state. The classifier box is a future step, not an executed
component of this notebook. Metadata travels alongside the vector and never becomes a
predictor automatically.
""")
md("raw", r"""
## 2. Inspect one raw session and the input boundary

The fixture below is invented for explanation. Its zeros and repeated permission are
intentional; its two expected blanks are not malformed. The label shown in the table is
synthetic training metadata and is never passed to `extract_record`.

Train headers contain exactly 25 names; serving headers exactly 24, without `label`.
Reorder is allowed, missing/duplicate/unexpected headers fail at dataset level. A mapped
record keeps its original identity. Wrong-width records with known boundaries are isolated;
loss of CSV boundaries is fatal. Missing labels/groups stop training preflight for review.
""")
code(r"""
def synthetic(**changes):
    row = {'session_id': 'synthetic-demo', 'account_id': 'synthetic-group',
        'event_ts': '2026-12-07T06:30:00Z',
        'sensor_payload': '{"accel":{"mean":2,"var":0.5,"n":12},"gyro":{"mean":-1,"var":1.5,"n":4}}',
        'granted_permissions': ' camera;wifi.state;CAMERA ',
        'client_ua': 'GCApp/4.6.6 (os_a; build=stable)',
        'handshake_ms': '2', 'retry_count': '0', 'sensor_consistency': '',
        'session_duration_s': '12', 'scan_duration_ms': '4', 'visible_network_count': '2',
        'battery_level': '', 'storage_free_ratio': '0.5', 'ram_used_ratio': '0.7',
        'process_count': '8', 'step_ratio': '0.2', 'hour_of_day': '23',
        'connection_type': 'wifi', 'os_family': 'os_a', 'app_build_channel': 'stable',
        'noise_a': '-2', 'noise_b': '0', 'noise_c': '3'}
    row.update(changes)
    return row

def minimal(**changes):
    row = dict.fromkeys(STREAM_COLUMNS, '')
    row.update(session_id='synthetic-minimal', account_id='synthetic-group')
    row.update(changes)
    return row

def frame_of(rows, index=None):
    return canonical_frame([extract_record(row) for row in rows], index=index)

raw = synthetic()
validate_header(list(reversed(raw)))
roles = {'session_id': 'identity / accounting only', 'account_id': 'grouping / metadata only',
         'label': 'training target only'}
display(pd.DataFrame([{'field': name, 'synthetic raw value': value,
    'role': roles.get(name, 'predictive source; validation metadata kept separately')}
    for name, value in {**raw, 'label': '0'}.items()]).set_index('field'))
canonical = frame_of([raw], index=['demo'])
assert canonical.shape == (1, 69)
assert not {'session_id', 'account_id', 'label', 'issue_codes'} & set(canonical.columns)
""")
md("raw_after", r"""
**Interpretation.** The raw session is 24 fields, not a 24-feature vector. The four structured
raw groups expand to explicit derived slots, while identities and label leave the predictor
path. `account_id` controls grouping, not prediction. The accepted input schema does not
imply that every field value must be populated.
""")
md("dictionary", r"""
## 3. Complete 69-feature dictionary

The six tables below read the authoritative schema and show **every slot once**, in canonical
order. `source_path` is its extraction location, `constraints` state the validation rule,
and `ablation_dependencies` carries group provenance. All numeric slots are nullable
float64; count/binary meaning survives that storage choice. Categories are nullable strings.

Group narratives supply the missing semantics, rationale and limitations shared by features
with the same meaning. No observed range, correlation or feature name establishes a
business validation limit or predictive usefulness.
""")
code(r"""
dictionary = pd.DataFrame(schema['features'])
group_order = ['structured_numeric', 'structured_categorical', 'sensor', 'timestamp', 'permissions', 'ua_version']
composition = dictionary.groupby('group', sort=False).size().reindex(group_order)
display(composition.rename('base dimensions').to_frame())
assert composition.tolist() == [15, 3, 33, 4, 11, 3] and composition.sum() == 69

def show_dictionary(group):
    view = dictionary.loc[dictionary.group.eq(group),
        ['order', 'name', 'source_path', 'meaning', 'dtype', 'constraints', 'ablation_dependencies']].copy()
    for name in ['constraints', 'ablation_dependencies']:
        view[name] = view[name].map(lambda items: '; '.join(items))
    display(view.set_index('order'))

fig, ax = plt.subplots(figsize=(9, 3))
ax.barh(composition.index[::-1], composition.values[::-1], color=COLORS[::-1])
for i, count in enumerate(composition.values[::-1]):
    ax.text(count+.3, i, str(count), va='center')
ax.set(xlabel='Canonical base slots (count)', title='69 canonical slots — authoritative schema v1.0.0', xlim=(0, 37))
fig.tight_layout(); plt.show(); plt.close(fig)
""")
md("dict_numeric", r"""
### 3.1 Structured numeric — 15 slots

Durations (`handshake_ms`, `session_duration_s`, `scan_duration_ms`) are finite/nonnegative.
`retry_count`, `visible_network_count`, `process_count` are nonnegative integral safe counts;
`hour_of_day` is integral 0..23. `sensor_consistency`, `battery_level`, storage/RAM/step
ratios and `noise_a/b/c` require finite numbers only: units/scales are insufficiently
specified for additional bounds. The noise names have **no confirmed business semantics**.
All remain in the baseline, including account-dependent `noise_a`.

Missing semantics: ordinary blanks in consistency/battery are expected; other blanks are
unexpected missing. Malformed tokens become NaN plus metadata; an observed 0 stays 0.
Rationale: preserve approved structured source information without clipping or supervised
elimination. Limits: incomplete semantics, skew and account dependence; retention is not
proof of contribution. Provenance: each original numeric column, group `structured_numeric`.
""")
code("show_dictionary('structured_numeric')")
md("dict_category", r"""
### 3.2 Structured categories — 3 slots

Connection type, OS family and build channel are ASCII-trimmed/lowercased identifier
tokens. Blank/malformed values are missing with distinct states; a syntactically valid
novel category is retained as a string. Semantic known vocabulary is a contract, while
encoder vocabulary is learned from the training fold. Literal connection `unknown` is a
legitimate category but cannot alone establish substantive information.

Rationale: retain supplied categories without duplicating/filling from UA. Limits: novel
categories may lack learned coefficients/branches; normalization does not prove trust.
Provenance: original categorical source, group `structured_categorical`.
""")
code("show_dictionary('structured_categorical')")
md("dict_sensor", r"""
### 3.3 Sensor-derived — 33 slots

One count + eight recognized presence flags + eight × (mean, variance, sample count)
gives **1 + 8 + 24 = 33**. Count/presence describe coverage even if nested statistics are
invalid. Each statistic remains attached to its own sensor; physical units are unspecified.
Variance must be nonnegative, sample counts integral/nonnegative/safe, means finite.

Absent sensors have presence 0 and NaN statistics. Genuine `{}` has known zero coverage;
missing/invalid payloads have NaN coverage and statistics. Unknown-only objects have known
flags/count but no substantive recognized coverage. Partial/ambiguous statistics remain
missing without discarding valid siblings. Rationale: preserve coverage and measurements
without mixing units. Limits: coverage is not fraud evidence, missing may have several
causes, and units/calibration are unknown. Provenance: `sensor_payload`, group `sensor`.
""")
code("show_dictionary('sensor')")
md("dict_time", r"""
### 3.4 Timestamp-derived — 4 slots

Normalize an aware calendar timestamp to UTC, take integer hour h and weekday d
(Monday=0), then compute sin/cos(2πh/24) and sin/cos(2πd/7). These are bounded cyclic
coordinates, not local time or absolute date. Missing/invalid/naive timestamps produce
four NaNs. Rationale: preserve cyclic adjacency without a date trend or filling structured
hour. Limits: coarse integer-hour resolution, uncertain source-hour semantics, and no
claim that daily/weekly cycles predict suspiciousness. Provenance: `event_ts`, group `timestamp`.
""")
code("show_dictionary('timestamp')")
md("dict_permission", r"""
### 3.5 Permission-derived — 11 slots

Ten known-token multi-hot flags plus distinct valid-token count. Count includes valid
unknown tokens, so it can exceed the sum of ten flags. Split `;`, ASCII trim/lowercase,
full grammar validation, deduplicate; order is irrelevant. Blank is missing, not a
confirmed zero-permission set. Unknown-only valid lists do not establish eligibility;
malformed-only lists produce missing values. Rationale: represent a set without a raw-string
category explosion or unsupported sensitive-permission rules. Limits: unknown identities
have no separate columns; possession of a permission does not imply suspicious intent.
Provenance: `granted_permissions`, group `permissions`.
""")
code("show_dictionary('permissions')")
md("dict_ua", r"""
### 3.6 UA-derived — 3 slots

The three supported layouts normalize to nonnegative safe integer major/minor/patch
components. Store those components only; parsed OS/channel are comparison metadata.
Blank/unrecognized/invalid versions yield three NaNs, with no version guessing or
cross-source filling. Rationale: retain version structure without redundant OS/channel
predictors or formatting artifacts. Limits: ordinal distances need not be meaningful;
versions were account-constant in train, raising generalization risk rather than proving
leakage. Provenance: `client_ua`, group `ua_version`.
""")
code("show_dictionary('ua_version')")
md("structured", r"""
## 4. Execute each feature-engineering boundary

### 4.1 Structured parsing: observed zero, expected blank and damaged text

Count integrality and the 2^53−1 representation bound are checked with exact decimal
arithmetic **before** float conversion. Thus a fractional string that rounds to an integer
as float64 is still rejected. Elapsed durations use justified nonnegative constraints;
unspecified ratios/noise are not clipped. The next output comes directly from the parser.
""")
code(r"""
numeric_cases = [('true zero', 'retry_count', '0'), ('integral exponent', 'retry_count', '2e1'),
    ('fraction hidden by float', 'retry_count', '1.0000000000000000001'),
    ('largest safe integer', 'retry_count', '9007199254740991'),
    ('unsafe integer', 'retry_count', '9007199254740992'), ('malformed', 'handshake_ms', 'N/A'),
    ('nonfinite', 'noise_b', 'Infinity'), ('expected missing', 'battery_level', ''),
    ('unexpected missing', 'handshake_ms', ''), ('no invented ratio bound', 'storage_free_ratio', '9')]
numeric_rows = []
for case, field, token in numeric_cases:
    result = extract_record(synthetic(**{field: token}))
    numeric_rows.append({'case': case, 'field': field, 'raw token': repr(token),
        'canonical': result.values[FEATURE_NAMES.index(field)], 'source state': result.states[field],
        'field issues': [issue for issue in result.issue_codes if issue.endswith(':'+field)]})
display(pd.DataFrame(numeric_rows).set_index('case'))
assert math.isnan(numeric_rows[2]['canonical']) and numeric_rows[0]['canonical'] == 0
category_rows = []
for token in [' WIFI ', '', 'future_network', 'bad-token', 'unknown']:
    result = extract_record(minimal(connection_type=token))
    category_rows.append({'raw': repr(token), 'canonical': result.values[FEATURE_NAMES.index('connection_type')],
        'state': result.states['connection_type'], 'substantive': result.has_substantive_information})
display(pd.DataFrame(category_rows))
""")
md("structured_after", r"""
**Interpretation.** Expected blank and damaged text can both yield NaN, but their metadata
and quality consequences differ. Zero is an observation, not an imputation token. Novel
category strings survive canonical extraction; how the fitted encoder treats them is a
later operation. Connection `unknown` is preserved without making an otherwise empty
record eligible.
""")
md("sensor", r"""
### 4.2 Sensor coverage, independent statistics and partial recovery

Recognized keys are case-sensitive. Duplicate outer recognized keys make that sensor's
measurements ambiguous; duplicate nested statistic keys invalidate only that measurement.
The parser never chooses a first/last conflicting value. Invalid/truncated JSON is not
reconstructed. Nonstandard NaN/Infinity constants invalidate the payload; numeric overflow
in otherwise valid JSON is an invalid measurement and does not discard valid siblings.

First inspect one invented JSON and all 33 canonical sensor slots, then compare edge cases.
""")
code(r"""
display(pd.DataFrame({'synthetic raw JSON': [raw['sensor_payload']]}))
sensor_result = extract_record(raw)
display(pd.DataFrame({'canonical value': [sensor_result.values[FEATURE_NAMES.index(n)] for n in SENSOR_FEATURES],
    'state': [sensor_result.states[n] for n in SENSOR_FEATURES]}, index=SENSOR_FEATURES))
sensor_cases = {
    'valid zero': '{"accel":{"mean":0,"var":0,"n":0}}',
    'genuine empty': '{}', 'unknown only': '{"future":{}}', 'missing payload': '',
    'present, missing stats': '{"accel":{}}',
    'partial recovery': '{"accel":{"mean":0,"var":-1,"n":3.5},"gyro":{"mean":7,"var":2,"n":4}}',
    'outer duplicate': '{"accel":{"mean":1},"accel":{"mean":9}}',
    'nested duplicate': '{"accel":{"mean":1,"mean":9,"var":2,"n":3}}',
    'truncated': '{"accel":{"mean":2',
    'overflow measurement': '{"accel":{"mean":1e999,"var":2,"n":3}}',
    'nonstandard constant': '{"accel":{"mean":NaN,"var":2,"n":3}}',
    'unrepresentable exponent, valid siblings': '{"accel":{"mean":1e9999999999999999999,"var":2,"n":3}}',
    'excessive nesting': '{"accel":'+'['*10000+'0'+']'*10000+'}'}
sensor_rows = []
for case, payload in sensor_cases.items():
    result = extract_record(minimal(sensor_payload=payload))
    row = {'case': case, 'source state': result.states['sensor_payload'],
           'substantive': result.has_substantive_information}
    for name in ['sensor_count', 'sensor_present_accel', 'sensor_accel_mean', 'sensor_accel_var', 'sensor_accel_n', 'sensor_gyro_mean']:
        row[name] = result.values[FEATURE_NAMES.index(name)]
    row['issues'] = list(result.issue_codes)
    sensor_rows.append(row)
sensor_view = pd.DataFrame(sensor_rows).set_index('case')
display(sensor_view[['source state','substantive','sensor_count','sensor_present_accel']])
display(sensor_view[['sensor_accel_mean','sensor_accel_var','sensor_accel_n','sensor_gyro_mean']])
print('Sensor issue codes (complete, by fixture):')
for case, issues in sensor_view['issues'].items():
    print(case + ': ' + (', '.join(issues) if issues else 'none'))
""")
md("sensor_after", r"""
**Interpretation.** Genuine empty and unknown-only containers both have zero count/flags,
but only genuinely observed empty coverage can establish substantive information. Presence
is certain even when a nested statistic is damaged. The partial-recovery row keeps valid
accel mean and gyro measurements, while ambiguous/invalid values stay NaN. Pooling accel
and gyro means would mix unspecified units; no such aggregate is created.
""")
md("time", r"""
### 4.3 UTC cycles and the independent structured hour

For integer UTC hour h and weekday d:

\[x_h=\sin(2\pi h/24),\quad y_h=\cos(2\pi h/24),\qquad
  x_d=\sin(2\pi d/7),\quad y_d=\cos(2\pi d/7).\]

23:00 and 00:00 are adjacent on the circle, although 23 and 0 are far apart as ordinary
numbers. Minutes/seconds do not change the integer-hour definition. A timezone offset may
move the UTC day. No local-time interpretation or timestamp-driven reorder is introduced.
""")
code(r"""
time_rows = []
for token in ['2026-12-07T06:30:00Z', '2026-12-07T08:30:00+02:00',
              '2026-12-07T00:30:00+01:00', '', '2026-12-07T06:30:00']:
    result = extract_record(synthetic(event_ts=token))
    time_rows.append({'raw timestamp': token, 'state': result.states['event_ts'], 'structured hour_of_day': 23,
                     **{n: result.values[FEATURE_NAMES.index(n)] for n in TIME_FEATURES}})
display(pd.DataFrame(time_rows))
hours = frame_of([synthetic(event_ts=f'2026-12-07T{h:02d}:00:00Z') for h in range(24)])
days = frame_of([synthetic(event_ts=f'2026-12-{d:02d}T00:00:00Z') for d in range(7, 14)])
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, matrix, prefix, labels in [(axes[0], hours, 'event_utc_hour', list(range(24))),
                                 (axes[1], days, 'event_utc_weekday', ['Mon','Tue','Wed','Thu','Fri','Sat','Sun'])]:
    x, y = matrix[prefix+'_cos'], matrix[prefix+'_sin']
    ax.plot(list(x)+[x.iloc[0]], list(y)+[y.iloc[0]], color='#247B8E', marker='o', markersize=3)
    for i, label in enumerate(labels):
        if len(labels) == 7 or i % 3 == 0:
            ax.annotate(str(label), (x.iloc[i]*1.12, y.iloc[i]*1.12), ha='center', va='center', fontsize=8)
    ax.set(xlabel='cos coordinate (unitless)', ylabel='sin coordinate (unitless)',
           title='UTC hour: period 24' if len(labels)==24 else 'UTC weekday: period 7, Monday=0',
           xlim=(-1.35,1.35), ylim=(-1.35,1.35), aspect='equal')
fig.suptitle('Cyclic encoding — executed production extraction on synthetic timestamps')
fig.tight_layout(); plt.show(); plt.close(fig)
""")
md("time_after", r"""
**Interpretation.** The first two rows normalize to the same UTC hour; the offset-boundary
row becomes Sunday at 23 UTC. Missing/naive inputs produce NaNs, without changing the
independent structured hour 23. The circles illustrate the implemented coordinates, not
an observed relationship with labels.
""")
md("permissions", r"""
### 4.4 Permission sets: normalize tokens, retain distinct valid information

The full token grammar is `[a-z][a-z0-9]*(?:[._][a-z0-9]+)*`. Empty segments or punctuation
outside it are damaged tokens; valid siblings survive. No blank is interpreted as a known
empty set. Ten fixed flags preserve known identity; count also includes unknown valid tokens.
""")
code(r"""
permission_cases = [' Camera;wifi.state;CAMERA ', 'wifi.state;camera', 'camera;future.token',
    'future.token;future.other', 'camera;;bad..token', ';;', '']
permission_rows = []
for token in permission_cases:
    result = extract_record(minimal(granted_permissions=token))
    permission_rows.append({'raw': repr(token), 'state': result.states['granted_permissions'],
        'substantive': result.has_substantive_information,
        **{n: result.values[FEATURE_NAMES.index(n)] for n in PERMISSION_FEATURES},
        'issues': list(result.issue_codes)})
permission_view = pd.DataFrame(permission_rows)
display(permission_view[['raw','state','substantive','permission_count']])
display(permission_view[['raw'] + list(PERMISSION_FEATURES[:-1])].set_index('raw').T)
print('Permission issue codes (complete, by fixture):')
for row in permission_rows:
    print(row['raw'] + ': ' + (', '.join(row['issues']) if row['issues'] else 'none'))
pd.testing.assert_frame_equal(frame_of([minimal(granted_permissions=permission_cases[0])]),
                              frame_of([minimal(granted_permissions=permission_cases[1])]))
""")
md("permissions_after", r"""
**Interpretation.** Order and duplicates do not change the vector. Unknowns increase count
without adding columns; unknown-only input is still non-substantive. Malformed-only input
has missing features rather than fabricated zero count. These are input semantics, not a
rule that any permission is suspicious.
""")
md("ua", r"""
### 4.5 UA: three layouts, one version representation

Normalize outer whitespace/case/horizontal spacing, match an entire supported layout,
and preserve major/minor/patch. Parsed OS/channel validate consistency only. A conflict
does not select an authoritative source, overwrite structured values or guess missing ones.
""")
code(r"""
ua_cases = [
    ('layout 1', 'GCApp/4.6.6 (os_a; build=stable)'),
    ('layout 2', 'gcapp-4.6.6-STABLE os_a'),
    ('layout 3', 'OS_A GCApp v4.6.6 [stable]'),
    ('unknown OS/channel', 'GCApp/4.6.6 (future_os; build=nightly)'),
    ('conflict', 'GCApp/4.6.6 (os_b; build=beta)'),
    ('invalid version', 'GCApp/4.6 (os_a; build=stable)'), ('unrecognized', 'other client')]
ua_rows = []
for case, token in ua_cases:
    result = extract_record(synthetic(client_ua=token))
    ua_rows.append({'case': case, 'raw UA': token,
        **{n: result.values[FEATURE_NAMES.index(n)] for n in UA_FEATURES},
        'structured OS/channel': 'os_a / stable', 'UA metadata': result.ua_metadata,
        'UA issues': [i for i in result.issue_codes if 'client_ua' in i]})
display(pd.DataFrame(ua_rows).set_index('case'))
no_fill = extract_record(minimal(client_ua=ua_cases[0][1]))
display(frame_of([minimal(client_ua=ua_cases[0][1])])[list(CATEGORICAL)+list(UA_FEATURES)])
assert no_fill.has_substantive_information  # Valid observed version; structured OS/channel stay missing.
""")
md("ua_after", r"""
**Interpretation.** The three layouts yield identical 4/6/6 components. A valid version
survives unknown/conflicting OS/channel metadata, while structured values remain unchanged.
The final table demonstrates that UA does not fill missing structured categories. Version
structure is retained for later evaluation; ordinal distances and account constancy remain risks.
""")
md("eligibility", r"""
## 5. Validation, recovery and source-state eligibility before imputation

An eligible record has valid first-occurrence identity **and** at least one substantive
observed source. Expected missing can stay clean; unexpected missing/malformed/unknown/
conflicting handling can produce feature-stage recovered quality. Absent sensors and genuine
empty coverage differ from missing/invalid payloads. A non-NaN feature count is not an
eligibility test: unknown-only containers can create finite counts/flags without recognized
information. No imputer is permitted to change that source-state decision.

The next examples use the real identity policy, including reservation when a first record
fails. Feature-stage quality is not a fraud class and is not yet a terminal scored status.
""")
code(r"""
eligibility_cases = {
    'expected missing, usable sources': synthetic(),
    'observed zero only': minimal(handshake_ms='0'),
    'genuine empty sensor only': minimal(sensor_payload='{}'),
    'unknown sensor only': minimal(sensor_payload='{"future":{}}'),
    'unknown permission only': minimal(granted_permissions='future.token'),
    'connection unknown only': minimal(connection_type='unknown'),
    'all substantive sources missing': minimal(),
    'missing identity': synthetic(session_id=' ')}
eligibility_rows = []
for case, row in eligibility_cases.items():
    outcome = process_record(RawRecord(1, row), IdentityPolicy())
    matrix = canonical_frame([outcome.features])
    eligibility_rows.append({'case': case, 'nonmissing canonical slots': int(matrix.notna().sum().sum()),
        'eligible': outcome.eligible, 'feature quality': outcome.quality,
        'substantive sources': list(outcome.features.substantive_sources)})
display(pd.DataFrame(eligibility_rows).set_index('case'))
empty_features = extract_record(eligibility_cases['genuine empty sensor only'])
unknown_features = extract_record(eligibility_cases['unknown sensor only'])
np.testing.assert_equal(empty_features.values, unknown_features.values)
identity = IdentityPolicy()
identity_demo = [minimal(session_id='synthetic-reserved'),
                 synthetic(session_id='synthetic-reserved'), synthetic(session_id='synthetic-next')]
display(pd.DataFrame([{'logical index': i, 'eligible': o.eligible, 'quality': o.quality,
    'identity issue': [c for c in o.issue_codes if 'identity' in c]}
    for i, row in enumerate(identity_demo, 1)
    for o in [process_record(RawRecord(i, row), identity)]]))
""")
md("eligibility_after", r"""
**Interpretation.** Genuine empty and unknown-only sensor inputs have equal canonical
vectors but different substantive source states. The unknown-only row is refused even
though nine count/presence cells are nonmissing. The failed first record reserves its exact
ID; the later duplicate cannot replace it. No rows are silently deduplicated and no fake
identity or score is created.
""")
md("actual", r"""
## 6. Actual supplied-data extraction evidence

Everything in this section comes from the accepted Phase 2 aggregate report; no original
CSV is opened and no full verification is rerun. The 15,368 × 69 training and 4,430 × 69
stream matrices are **described by aggregates**, never displayed as private rows.

Expected ordinary missing cells, absent-sensor statistics and malformed measurements are
different causes of canonical missingness. The tables and charts separate those causes.
""")
code(r"""
accounting = pd.DataFrame({name: {
    'input rows': data['input_records'], 'canonical rows': data['output_rows'],
    'base slots': data['canonical_shape'][1], 'eligible': data['eligible'], 'ineligible': data['ineligible'],
    'feature clean': data['quality'].get('clean', 0), 'feature recovered': data['quality'].get('recovered', 0),
    'expected battery blanks': data['expected_missing_cells'].get('battery_level', 0),
    'expected consistency blanks': data['expected_missing_cells'].get('sensor_consistency', 0)}
    for name, data in evidence['datasets'].items()})
display(accounting)
display(pd.DataFrame({name: data['issue_counts'] for name, data in evidence['datasets'].items()}).fillna(0).astype(int))
missingness = pd.DataFrame({name: data['canonical_missingness'] for name, data in evidence['datasets'].items()})
missingness = missingness.reindex(FEATURE_NAMES)
missingness['group'] = [next(f['group'] for f in schema['features'] if f['name']==n) for n in FEATURE_NAMES]
display(missingness.loc[(missingness[['train','stream']] > 0).any(axis=1)])
""")
md("actual_counts_after", r"""
**Interpretation.** Training has no issue records; consistency/battery blanks stay expected
missingness. The stream has exactly eight recovered feature-stage records, with two issues
in each damaged-field category. All records remain eligible; no frozen evaluation row was
dropped. Sensor statistic NaNs are often valid absence, so a large NaN count does not mean
an equally large number of damaged sessions. These counts do not certify predictive reliability.
""")
code(r"""
state_rows = []
source_names = ['sensor_payload','event_ts','granted_permissions','client_ua','battery_level','sensor_consistency','handshake_ms','retry_count']
for name, data in evidence['datasets'].items():
    for source in source_names:
        for state, count in data['source_and_feature_states'][source].items():
            state_rows.append({'dataset': name, 'source': source, 'state': state, 'records': count})
display(pd.DataFrame(state_rows).pivot_table(index=['source','state'], columns='dataset', values='records', fill_value=0))
availability = []
for dataset, data in evidence['datasets'].items():
    for sensor in SENSORS:
        states = data['source_and_feature_states'][f'sensor_present_{sensor}']
        availability.append({'dataset': dataset, 'sensor': sensor,
            'recognized present': states.get('OBSERVED_VALID', 0),
            'valid mean': data['input_records']-data['canonical_missingness'][f'sensor_{sensor}_mean'],
            'valid variance': data['input_records']-data['canonical_missingness'][f'sensor_{sensor}_var'],
            'valid sample count': data['input_records']-data['canonical_missingness'][f'sensor_{sensor}_n']})
availability = pd.DataFrame(availability)
display(availability.set_index(['dataset','sensor']))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
rates = missingness.groupby('group')[['train','stream']].sum().reindex(group_order)
for dataset in ['train', 'stream']:
    rates[dataset] = rates[dataset] / (composition * evidence['datasets'][dataset]['input_records']) * 100
rates.plot.barh(ax=axes[0], color=COLORS[:2])
axes[0].set(xlabel='Missing cells / group cells (%)', ylabel='', title='Canonical missingness by group — actual aggregate')
sensor_plot = availability.pivot(index='sensor', columns='dataset', values='recognized present').reindex(SENSORS)[['train','stream']]
for dataset in sensor_plot:
    sensor_plot[dataset] = sensor_plot[dataset]/evidence['datasets'][dataset]['input_records']*100
sensor_plot.plot.bar(ax=axes[1], color=COLORS[:2], rot=0)
axes[1].set(xlabel='Recognized sensor', ylabel='Records with recognized presence (%)', title='Sensor coverage — actual aggregate')
fig.tight_layout(); plt.show(); plt.close(fig)
""")
md("actual_states_after", r"""
**Interpretation.** Group missingness divides missing cells by all slots × rows in that
group, not by a count of issue records. Sensor coverage is roughly 62% per training sensor;
presence and valid-statistic counts agree in these supplied data. Synthetic partial-recovery
cases are still necessary because no such nested corruption was observed in the actual
files. Two invalid stream payloads lose coverage itself; expected absence does not.
""")
md("recovery", r"""
### 6.1 Understand the eight damaged records without publishing them

The accepted private reconciliation found exactly two blank timestamps, two truncated JSON
payloads, two malformed handshake tokens and two malformed retry tokens. Actual private
identities and telemetry are excluded. The next **synthetic equivalents** show the affected
canonical values and remaining substantive groups. Recovery means retaining usable siblings
and marking damaged values missing; it does not invent a timestamp or repair truncated JSON.
""")
code(r"""
damage_cases = {
    'blank timestamp (2 actual records)': ({'event_ts': ''}, list(TIME_FEATURES)),
    'truncated sensor JSON (2 actual records)': ({'sensor_payload': '{"accel":'}, ['sensor_count','sensor_present_accel','sensor_accel_mean']),
    'malformed handshake (2 actual records)': ({'handshake_ms': 'N/A'}, ['handshake_ms']),
    'malformed retry count (2 actual records)': ({'retry_count': '-'}, ['retry_count'])}
recovery_rows = []
baseline = frame_of([synthetic()])
for case, (damage, affected) in damage_cases.items():
    damaged_raw = synthetic(**damage)
    outcome = process_record(RawRecord(1, damaged_raw), IdentityPolicy())
    damaged_frame = canonical_frame([outcome.features])
    for feature in affected:
        recovery_rows.append({'synthetic equivalent': case, 'affected feature': feature,
            'undamaged reference': baseline.loc[0,feature], 'after field recovery': damaged_frame.loc[0,feature],
            'eligible': outcome.eligible, 'quality': outcome.quality,
            'usable source groups': sorted({next(f['group'] for f in schema['features'] if f['source']==source)
                for source in outcome.features.substantive_sources}),
            'issues': [i for i in outcome.issue_codes if i.startswith(('malformed:', 'unexpected_missing:'))]})
display(pd.DataFrame(recovery_rows))
display(pd.DataFrame(evidence['phase1_reconciliation']))
fig, ax = plt.subplots(figsize=(7, 2.8))
quality_counts = pd.DataFrame({name: {'clean': data['quality'].get('clean',0),
    'recovered': data['quality'].get('recovered',0), 'ineligible': data['ineligible']}
    for name, data in evidence['datasets'].items()}).T
quality_counts.plot.barh(stacked=True, ax=ax, color=[COLORS[0],COLORS[1],COLORS[4]])
for i, dataset in enumerate(quality_counts.index):
    ax.text(quality_counts.loc[dataset].sum()+150, i,
        ' / '.join(f'{k}={int(v)}' for k,v in quality_counts.loc[dataset].items()), va='center', fontsize=8)
ax.set(xlabel='Records (count)', ylabel='', title='Feature-stage coverage — actual aggregate', xlim=(0,23000))
fig.tight_layout(); plt.show(); plt.close(fig)
""")
md("recovery_after", r"""
**Interpretation.** Each synthetic damaged record loses only affected values and remains
eligible through other observed sources. The aggregate chart's recovered segment is small
but explicitly annotated. All 4,430 stream records are eligible at the feature boundary;
this is **zero risk scores**, not a successful scored replay. Final score validity and
predictive effects of corruption remain separate work.
""")
md("policy", r"""
## 7. Model-specific fitted preprocessing: same source information, different representation

Read the approved executable policy below. LR/MLP use medians + fixed 66 masks + numeric
StandardScaler + one-hot categories; RF omits scaling. HGB retains native numeric NaN and
uses dense one-hot categories without extra numeric masks/scaling. Dummy receives one
compatible constant input after the common eligibility gate, with no unnecessary fitting.

LR's regularized optimization and MLP's gradient-based training are sensitive to numeric
scale; StandardScaler gives their inputs a consistent training-fold scale. This is the
approved baseline, not a theorem that every LR/MLP dataset needs the same transform. Tree
thresholds in RF do not require that rescaling. HGB has native missing-value handling,
so external imputation/masks would change that baseline needlessly. These are end-to-end
approach comparisons, not a way to attribute all later differences to model family alone.
""")
code(r"""
display(pd.DataFrame(policy['models']).T.rename_axis('candidate'))
training_raw = [synthetic(session_id='synthetic-train-a', handshake_ms='2', connection_type='wifi', os_family='os_a', app_build_channel='stable'),
    synthetic(session_id='synthetic-train-b', handshake_ms='6', connection_type='cellular', os_family='os_b', app_build_channel='beta'),
    synthetic(session_id='synthetic-train-c', handshake_ms='', connection_type='ethernet', os_family='os_c', app_build_channel='internal'),
    synthetic(session_id='synthetic-train-d', handshake_ms='10', connection_type='unknown', os_family='os_a', app_build_channel='stable')]
X_train = frame_of(training_raw, index=['train-a','train-b','train-c','train-d'])
heldout_raw = synthetic(session_id='synthetic-heldout', handshake_ms='', battery_level='0.8', connection_type='future_network',
    sensor_payload='{"accel":{"mean":0,"var":0,"n":0},"baro":{"mean":9,"var":1,"n":2}}')
X_heldout = frame_of([heldout_raw], index=['heldout'])
preprocessors = {model: ModelPreprocessor(model).fit(X_train) for model in ['M02','M03','M04','M08','M01']}
ready = {model: pd.DataFrame(pre.transform(X_heldout), columns=pre.get_feature_names_out(), index=X_heldout.index)
         for model, pre in preprocessors.items()}
display(X_train[['handshake_ms','battery_level','sensor_baro_mean',*CATEGORICAL]])
display(X_heldout[['handshake_ms','battery_level','sensor_baro_mean',*CATEGORICAL]])
""")
md("policy_after", r"""
**Interpretation.** This tiny training fixture deliberately contains all contract-known
structured category values, reproducing the actual 13 one-hot columns without using stream
vocabulary. It is not an actual training fold and its fitted statistics are illustrative.
`battery_level` and barometer mean are all missing in this fixture's training rows; their
observed held-out values expose whether a fallback wrongly overwrites real information.
All five `.fit` calls fit preprocessors only; no classifier is instantiated.
""")
md("impute", r"""
### 7.1 Median imputation, fixed masks, all-missing fallback and scaling

1. Input: canonical numeric values with NaNs and separate source states.
2. Fitted state: medians from **training rows only**; 0 only when no observed median exists.
3. Operation: substitute missing positions, retaining observed values. Create each binary
   mask **before** substitution; every one of 66 numeric slots has a fixed mask for LR/RF/MLP.
4. LR/MLP then use z = (x − training mean) / training population standard deviation
   (`StandardScaler`, ddof=0); constant columns use scale 1. Masks are never standardized.
5. Output: scaled/imputed value block plus a separate unscaled binary mask block.
6. Trade-offs: median is a simple robust center, not recovered ground truth; masks may
   preserve useful missingness or learn dataset-specific collection artifacts. Constant 0
   fallback preserves dimensions but does not assert an observed source zero.

The imputed values below are read from the production RF transform; scaled values come
from the production LR transform. No second imputation/scaling algorithm is implemented here.
""")
code(r"""
lr, rf = preprocessors['M02'], preprocessors['M03']
rf_train = pd.DataFrame(rf.transform(X_train), columns=rf.get_feature_names_out(), index=X_train.index)
lr_train = pd.DataFrame(lr.transform(X_train), columns=lr.get_feature_names_out(), index=X_train.index)
handshake_steps = pd.DataFrame({'canonical': X_train.handshake_ms,
    'imputed (RF value block)': rf_train['value__handshake_ms'],
    'missing mask': rf_train['missing__handshake_ms'],
    'scaled (LR value block)': lr_train['value__handshake_ms']})
display(handshake_steps)
selected_numeric = ['handshake_ms','battery_level','sensor_baro_mean']
state_table = pd.DataFrame([{'feature': n, 'training median / fallback': lr.statistics_[NUMERIC.index(n)],
    'all missing in training': bool(lr.all_missing_[NUMERIC.index(n)]),
    'training mean after imputation': lr.scaler_.mean_[NUMERIC.index(n)],
    'training scale': lr.scaler_.scale_[NUMERIC.index(n)],
    'held-out canonical': X_heldout.loc['heldout',n], 'held-out imputed': ready['M03'].loc['heldout','value__'+n],
    'held-out scaled': ready['M02'].loc['heldout','value__'+n],
    'held-out missing mask': ready['M02'].loc['heldout','missing__'+n]} for n in selected_numeric])
display(state_table.set_index('feature'))
assert lr.statistics_[NUMERIC.index('handshake_ms')] == 6
assert lr.scaler_.mean_[NUMERIC.index('handshake_ms')] == 6
assert ready['M02'].loc['heldout','value__battery_level'] == 0.8
assert ready['M03'].loc['heldout','value__sensor_baro_mean'] == 9
fig, axes = plt.subplots(1,2,figsize=(11,3.5))
x = np.arange(len(X_train))
axes[0].scatter(x, handshake_steps['imputed (RF value block)'], label='After imputation', s=65, color=COLORS[1])
axes[0].scatter(x, handshake_steps['canonical'], label='Observed canonical', marker='x', s=75, color=COLORS[0])
axes[0].set(xticks=x, xticklabels=X_train.index, ylabel='Handshake duration (ms)', title='Missing value -> training median 6 ms')
axes[0].legend()
axes[1].bar(x, handshake_steps['scaled (LR value block)'], color=COLORS[0]); axes[1].axhline(0,color='#718092',linewidth=.8)
axes[1].set(xticks=x, xticklabels=X_train.index, ylabel='Standardized value (unitless)', title='StandardScaler: mean 6, scale sqrt(8)')
fig.suptitle('Before/after numeric preprocessing — executed synthetic example')
fig.tight_layout(); plt.show(); plt.close(fig)
""")
md("impute_after", r"""
**Interpretation.** Observed 2, 6 and 10 give median 6; the training blank becomes 6 and
has mask 1. The imputed four values have mean 6 and population scale √8. An all-missing
training battery/barometer column falls back to 0 only at missing positions; held-out 0.8
and 9 remain observed. Their masks are 0. StandardScaler does not turn those observations
back into fallback zeros. HGB follows a different policy shown below.
""")
md("encoding", r"""
### 7.2 Categorical one-hot: observed, missing and unseen are distinct

Input is a canonical nullable string. Training learns sorted distinct values, augmented
by fixed `__MISSING__` outside the canonical grammar. Missing always gets a dedicated
column even when absent in training; unseen nonmissing values use an all-zero block with
`handle_unknown='ignore'`. No stream/validation value changes vocabulary or dimension.
Output is dense float64. The trade-off is loss of specific identity for unseen categories;
an all-zero block is not evidence that the source was missing.
""")
code(r"""
category_examples = frame_of([synthetic(connection_type='wifi'), synthetic(connection_type=''),
    synthetic(connection_type='future_network')], index=['observed wifi','missing','unseen'])
encoded = pd.DataFrame(lr.transform(category_examples), columns=lr.get_feature_names_out(), index=category_examples.index)
connection_columns = [n for n in encoded if n.startswith('category__connection_type__')]
display(pd.DataFrame({'learned / reserved values': {n:list(v) for n,v in zip(lr.categorical_names_,lr.encoder_.categories_)}}))
display(category_examples[['connection_type']].join(encoded[connection_columns]))
fig, ax = plt.subplots(figsize=(10,2.6))
image = ax.imshow(encoded[connection_columns].to_numpy(), cmap='Blues', vmin=0, vmax=1, aspect='auto')
ax.set(xticks=range(len(connection_columns)), xticklabels=[n.split('__')[-1] if '__MISSING__' not in n else '__MISSING__' for n in connection_columns],
       yticks=range(3), yticklabels=encoded.index, title='One-hot block — executed synthetic missing/unseen example')
ax.set_xlabel('Training category or fixed missing sentinel'); ax.set_ylabel('Synthetic source state')
for (i,j), value in np.ndenumerate(encoded[connection_columns].to_numpy()):
    ax.text(j,i,str(int(value)),ha='center',va='center',color='white' if value else '#283D45')
fig.colorbar(image, ax=ax, label='Encoded value (binary)'); fig.tight_layout(); plt.show(); plt.close(fig)
""")
md("encoding_after", r"""
**Interpretation.** Missing activates the reserved column; unseen activates none. The missing
column exists despite no missing connection category in these training rows. Categories
learned only from held-out data never appear in `encoder_.categories_`. One-hot expands
three canonical categorical slots into 13 columns in the demonstrated and actual folds.
""")
md("matrices", r"""
## 8. Before-and-after matrices: inspect the values, not just shapes

The following grouped transposed views show the **entire canonical 69-slot vector** for
the same held-out synthetic session. Subsequent focused matrices expose imputed values,
masks, scaled values, one-hot columns and final candidate inputs. A transpose keeps the
feature names readable instead of squeezing 145 columns onto one screen.
""")
code(r"""
display(pd.DataFrame({'raw value': heldout_raw}).loc[['handshake_ms','battery_level','sensor_payload',*CATEGORICAL]])
for group in group_order:
    names = dictionary.loc[dictionary.group.eq(group), 'name'].tolist()
    print('Canonical before imputation:', group)
    display(X_heldout[names].T.rename(columns={'heldout':'synthetic held-out value'}))
display(ready['M03'][['value__'+n for n in selected_numeric]].T.rename(columns={'heldout':'after median / fallback'}))
display(ready['M03'][['missing__'+n for n in selected_numeric]].T.rename(columns={'heldout':'fixed pre-imputation mask'}))
display(ready['M02'][['value__'+n for n in selected_numeric]].T.rename(columns={'heldout':'after StandardScaler'}))
display(ready['M02'][[n for n in ready['M02'] if n.startswith('category__')]].T)
comparison_names = ['value__handshake_ms','value__battery_level','value__sensor_baro_mean','value__sensor_gyro_mean',
                    'missing__handshake_ms','missing__battery_level','category__connection_type____MISSING__']
display(pd.DataFrame({model: matrix.iloc[0].reindex(comparison_names) for model,matrix in ready.items()}).rename_axis('transformed feature'))
display(pd.DataFrame([{'candidate': model, 'rows': len(matrix), 'columns': matrix.shape[1],
    'dtype': str(matrix.to_numpy().dtype), 'NaN cells': int(matrix.isna().sum().sum()),
    'numeric masks': len(preprocessors[model].manifest()['fixed_mask_order'])} for model,matrix in ready.items()]).set_index('candidate'))
""")
md("matrices_after", r"""
**Interpretation.** Missing handshake becomes median 6 for RF and standardized 0 for LR/MLP,
with mask 1. HGB keeps handshake NaN and has no mask columns; NaNs in the cross-model
comparison can also mean a column does not exist, so inspect each candidate's schema.
Dummy has only its constant compatible input, not meaningful source-derived predictors.

For the actual folds: **145 = 66 numeric values + 66 fixed masks + 13 one-hot columns**;
**79 = 66 native-NaN numeric values + 13 one-hot columns**. The 13 columns are connection
(4 observed + 1 reserved missing), OS (3+1) and channel (3+1). This is a fold-vocabulary
outcome, not a universal encoded dimension. Canonical source dimension remains 69.
""")
code(r"""
fold_checks = pd.DataFrame(evidence['preprocessing_fold_checks'])
display(fold_checks[['fold','model_id','training_rows','validation_rows','encoded_dimension','numeric_missing_masks',
                     'validation_native_nan_cells']].set_index(['fold','model_id']))
actual_dims = fold_checks.groupby('model_id')['encoded_dimension'].agg(['min','max']).reindex(['M02','M03','M04','M08','M01'])
assert (actual_dims['min'] == actual_dims['max']).all()
assert actual_dims['min'].tolist() == [145,145,79,145,1]
assert [ready[m].shape[1] for m in actual_dims.index] == actual_dims['min'].tolist()
fig, ax = plt.subplots(figsize=(8,3))
ax.bar(actual_dims.index, actual_dims['min'], color=[COLORS[0],COLORS[1],COLORS[2],COLORS[3],COLORS[5]])
for i, value in enumerate(actual_dims['min']):
    ax.text(i, value+3, str(value), ha='center')
ax.set(xlabel='Candidate (M02 LR, M03 RF, M04 HGB, M08 MLP, M01 Dummy)',
       ylabel='Transformed columns (count)', title='Observed model-ready dimensions — actual Phase 2 folds', ylim=(0,170))
fig.tight_layout(); plt.show(); plt.close(fig)
""")
md("counterfactual", r"""
### 8.1 Imputation cannot create eligibility

The transformer-only call below is deliberately counterfactual: it demonstrates what
numeric substitution can produce, but a production eligibility gate refuses this record
**before** preprocessing. No classifier consumes it here. Metadata/source states are
unchanged by the fact that a compatible numeric matrix could be constructed.
""")
code(r"""
refused = process_record(RawRecord(1, minimal()), IdentityPolicy())
counterfactual = preprocessors['M03'].transform(canonical_frame([refused.features]))
display(pd.DataFrame({'eligible before': [refused.eligible],
    'numeric values finite after counterfactual transform': [int(np.isfinite(counterfactual[:,:66]).sum())],
    'eligible after (source decision unchanged)': [refused.eligible],
    'classifier calls': [0]}))
assert not refused.eligible
""")
md("folds", r"""
## 9. Fold-safe preprocessing and leakage prevention

S03 is approved StratifiedGroupKFold(3, shuffle=True, seed=42), grouped by account. Exact
saved assignments bind source bytes/order/index/config/runtime and must not be regenerated
to improve metrics. The notebook reads only the aggregate freeze manifest, not private indices.

Preprocessing is fit separately on each training fold. Fitting an imputer/scaler/encoder on
all labeled rows **before** splitting allows validation distributions to influence training
state, even without directly using labels. A vocabulary can leak held-out category presence;
a median/mean can leak numeric distribution. Validation stays original and unweighted.
""")
code(r"""
display(pd.DataFrame([{'fold': item['fold'], 'training rows': item['train']['sessions'],
    'validation rows': item['validation']['sessions'], 'validation positives': item['validation']['positive'],
    'validation positive-containing accounts': item['validation']['positive_containing_accounts'],
    'account overlap': item['account_overlap'], 'row overlap': item['row_overlap']} for item in freeze['folds']]).set_index('fold'))
fig, axes = plt.subplots(2,1,figsize=(13,3.7))
flow(axes[0], ['Frozen split', 'Training only:\nfit preprocessing', 'Validation:\ntransform only', 'Future classifier\nevaluation'], ['#E7F1F3']*4)
axes[0].set_title('Correct: training state never learns from held-out rows')
flow(axes[1], ['All labeled rows', 'Fit preprocessing\non all rows', 'Split afterward', 'Validation influenced\ntraining state'], ['#FAE7E2']*4)
axes[1].set_title('Incorrect: distribution/vocabulary leakage before the split')
fig.tight_layout(); plt.show(); plt.close(fig)
""")
md("fold_check", r"""
The next executed negative control alters only held-out numeric/category values. Fitted
state is compared before/after transform; an independent fit on identical training rows
must recover the same manifest. This is a small synthetic explanation of the actual Phase 2
checks, not a rerun of saved-fold verification or predictive evaluation.
""")
code(r"""
state_before = hashlib.sha256(pickle.dumps(lr, protocol=5)).hexdigest()
changed_heldout = X_heldout.copy(deep=True)
changed_heldout['noise_a'] = 123456.0
changed_heldout['connection_type'] = pd.array(['heldout_only_category'], dtype=pd.StringDtype(storage='python'))
lr.transform(changed_heldout)
state_after = hashlib.sha256(pickle.dumps(lr, protocol=5)).hexdigest()
independent_lr = ModelPreprocessor('M02').fit(X_train)
display(pd.DataFrame({'check': ['Held-out transform leaves fitted state unchanged',
    'Identical training-only fit gives identical manifest', 'Held-out-only category absent from vocabulary',
    'Original synthetic training index preserved'],
    'result': [state_before==state_after, lr.manifest()==independent_lr.manifest(),
        'heldout_only_category' not in lr.encoder_.categories_[0], X_train.index.tolist()==['train-a','train-b','train-c','train-d']]}))
assert state_before == state_after and lr.manifest() == independent_lr.manifest()
isolation_columns = ['training_only_fit','heldout_transform_state_unchanged','heldout_perturbation_negative_control',
    'repeated_training_fit_same_manifest','original_partition_indices_preserved','single_batch_transform_parity',
    'stream_transform_only_state_unchanged']
display(fold_checks.groupby('model_id')[isolation_columns].all())
display(pd.DataFrame({'accepted Phase 2 evidence': {'fold/candidate checks': len(fold_checks),
    'preprocessing-only fit calls including independent repeats': evidence['preprocessing_fit_calls'],
    'predictive estimator fits': evidence['predictive_estimators_fitted'], 'risk scores': evidence['risk_scores_produced'],
    'frozen binding verified': evidence['frozen_binding_verified'],
    'source and saved assignments unchanged': evidence['source_and_assignments_unchanged']}}))
""")
md("fold_after", r"""
**Interpretation.** The synthetic perturbation cannot change training medians, scaler or
vocabulary. Accepted actual evidence covers 3 folds × 5 candidates = 15 checks, each with
an independent training-only repeat (30 preprocessing fits), preserved indices and unchanged
state after held-out/stream transformation. Three similar positive counts do not imply
equal positive-account diversity: 11/19/24 validation accounts contain positives. S03 is
development evaluation after EDA/selection, not an untouched test or future-time guarantee.
""")
md("parity", r"""
## 10. Shared train/serve path, provenance and verification scope

Training strips the label/metadata predictor boundary and calls the same production
extractor used for a serving-compatible record. Dataset identity reservation is separate
from deterministic per-record features. Typed `canonical_frame` fixes names/order/dtypes;
fitted `transform` reuses state without refitting. The following executed synthetic checks
illustrate batch/single consistency, then show accepted all-record evidence.
""")
code(r"""
training_outcome = process_record(RawRecord(1, {**synthetic(), 'label':'0'}), IdentityPolicy(), training=True)
serving_outcome = process_record(RawRecord(1, synthetic()), IdentityPolicy())
pd.testing.assert_frame_equal(canonical_frame([training_outcome.features]), canonical_frame([serving_outcome.features]))
assert training_outcome.features.states == serving_outcome.features.states
assert training_outcome.eligible == serving_outcome.eligible
batch = frame_of([synthetic(), heldout_raw])
np.testing.assert_equal(lr.transform(batch), np.vstack([lr.transform(batch.iloc[[i]]) for i in range(2)]))
display(pd.DataFrame({'synthetic check': ['Canonical train/serve values, order and dtypes',
    'Source states and eligibility', 'Fitted batch/single transform parity'], 'result': ['PASS']*3}))
display(pd.DataFrame(evidence['feature_parity']))
ablation_rows = []
for variant in ['F00','F01','F02','F03','F04','F05']:
    names = feature_names_for(variant)
    ablation_rows.append({'variant': variant, 'retained base slots': len(names),
        'removed groups': sorted(set(dictionary.group)-set(dictionary.loc[dictionary.name.isin(names),'group']))})
display(pd.DataFrame(ablation_rows).set_index('variant'))
provenance = pd.DataFrame(lr.manifest()['provenance'])
display(provenance.loc[provenance['base_feature'].isin(['handshake_ms','sensor_accel_mean','connection_type'])])
""")
md("parity_after", r"""
**Interpretation.** A sensor ablation must remove sensor values and their numeric masks;
dropping only means while leaving presence/masks would retain that group's information.
Each output names its base feature, source and dependency. Structured sensor consistency,
structured hour and structured OS/channel legitimately remain when redundant raw groups
are removed. The table is a **static mapping**, not a fitted predictive ablation. F06 and
subgroup predictive diagnostics remain unauthorized.

Accepted verification at `40e3f79`: **142 production feature/preprocessing tests**, **160
combined tests**, actual extraction/reconciliation, frozen-fold isolation and feature-level
parity. These numbers are retained execution evidence, not tests rerun inside this notebook.
Full T08 requires a fitted classifier, scores and final artifact round-trip; T09–T17 runtime,
replay and final packaging remain deferred. Helper/feature parity cannot establish them.
""")
md("tradeoffs", r"""
## 11. Design trade-offs and interview questions

| Question | Implemented choice and its cost |
|---|---|
| Why a fixed canonical schema? | Stable order/types/provenance across records and artifacts; unknown keys cannot silently expand dimensions. Evolution requires a versioned contract. |
| Why exclude raw IDs? | IDs identify/account for rows and group evaluation; they are unavailable/generalize poorly as predictors and invite identity shortcuts. Exclusion does not remove all account-dependent proxies. |
| Why recover fields instead of rejecting every damaged record? | Preserve genuine observed siblings and coverage. A recovered record may still have uncertain predictive behavior. Never reconstruct absent telemetry. |
| Why model-specific preprocessing? | Optimization, native missing support and tree threshold behavior differ. Preserve source information and report end-to-end comparisons, accepting preprocessing as part of each approach. |
| What do missing masks add? | Distinguish substituted from observed values, including observed zero. They increase dimension and may learn collection artifacts; no predictive benefit is asserted yet. |
| What happens to all-missing training columns? | Preserve slots; imputed models use 0 only at missing positions, masks retain missingness. HGB keeps NaN. Observed held-out values survive; fallback does not claim a measured zero. |
| What is unresolved about account dependence? | Six groups dominate positives and UA versions are account-constant. Grouped folds reduce identity overlap but do not guarantee robustness across future accounts, times or telemetry shifts. |
| Which hypotheses need Phase 3? | Contribution/redundancy of the four raw groups; noise/account shortcuts; missing-mask benefit; nonlinear interactions; predictive effects of masked/recovered sources. None is feature importance established here. |
| Why does eligible not mean reliable? | Eligibility confirms identity and substantive observed information. Calibration, discrimination, generalization and robustness require labeled predictive evidence and later runtime checks. |

## 12. Key takeaways, reproduction and Phase 3 readiness

One shared extractor produces 69 typed base slots plus separate states/metadata. Eligibility
is a source-state decision before imputation. Approved fitted transforms preserve missing,
unknown and all-missing-fold distinctions; dimensions 145/79 are explained by values,
masks and one-hot vocabularies. Actual input accounting and feature parity are verified;
predictive utility and complete stream behavior remain untested.

Reproduce this English notebook from the repository root with the approved Docker engine,
GNU Make and pinned experiment image: `make dev-build` (if needed), then
`make feature-notebook`. No original CSV, private assignment or external service is needed.
The command creates a fresh kernel and saves all tables/charts. Narrative/code source is
`analysis/feature_notebook.py`; accepted evidence is `reports/phase2/verification.json`.
The private translated edition reuses these same code cells via an external narrative file.

Before any authorized Phase 3 run: load exact saved S03 indices; fix reasonable estimator
configs/seeds and relevant imbalance formulas/ratios; explicitly disable HGB automatic
early stopping and retain disabled MLP early stopping; use the approved metrics protocol.
Final selection/refit/artifact needs its own approval. This supplement stops for review
before A10/Phase 3 execution.
""")


def build(narrative=None):
    expected = {key for kind, key, _ in CELLS if kind == "markdown"}
    if narrative is not None and set(narrative) != expected:
        raise ValueError("Translated narrative must cover every Markdown key exactly")
    cells = []
    for index, (kind, key, source) in enumerate(CELLS):
        source = narrative[key] if narrative is not None and kind == "markdown" else source
        cell = nbf.v4.new_markdown_cell(source) if kind == "markdown" else nbf.v4.new_code_cell(source)
        cell.id = hashlib.sha256(f"{index}:{kind}:{source}".encode()).hexdigest()[:12]
        cells.append(cell)
    return nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {
        "display_name": "Python 3", "language": "python", "name": "python3"}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="notebooks/02_feature_engineering_and_preprocessing.ipynb")
    parser.add_argument("--narrative", help="External JSON of translated Markdown; never a production implementation")
    parser.add_argument("--export-narrative", help="Export English Markdown keys without executing")
    args = parser.parse_args()
    if args.export_narrative:
        Path(args.export_narrative).write_text(json.dumps({key: source for kind, key, source in CELLS if kind == "markdown"},
                                                       ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        return
    root = Path(__file__).resolve().parents[1]
    narrative = json.loads(Path(args.narrative).read_text(encoding="utf-8")) if args.narrative else None
    notebook = build(narrative)
    NotebookClient(notebook, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(root)}}).execute()
    notebook.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python", "version": platform.python_version()}}
    for cell in notebook.cells:
        cell.metadata = {}
        for output in cell.get("outputs", []):
            if "metadata" in output:
                output.metadata = {}
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    nbf.validate(notebook)
    nbf.write(notebook, output)
    print(json.dumps({"output": output.name, "cells": len(notebook.cells),
                      "executed_code_cells": sum(c.cell_type == "code" for c in notebook.cells),
                      "error_outputs": 0, "fresh_kernel": True}))


if __name__ == "__main__":
    main()
