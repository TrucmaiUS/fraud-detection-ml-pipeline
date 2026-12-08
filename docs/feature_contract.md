# Canonical feature and recovery contract v1.0.0

Authority: A8, following independent technical review. **Approved design, not an
implemented or tested production extractor.** The ordered machine-readable contract is
[feature_schema.v1.json](../configs/feature_schema.v1.json): 15 structured numeric +
3 structured categorical + 33 sensor + 4 UTC + 11 permission + 3 UA slots = **69**.
The encoded model dimension is model-specific. No additional predictive quality/missing
indicators are approved by this schema; such indicators need separate review.

Every feature entry specifies name, order, provenance, meaning, rationale, dtype,
nullability, units, constraints, parser-state rule and ablation dependencies. Canonical
numeric slots use nullable float64 (NaN before fitted preprocessing); categories use
nullable strings. Counts/flags retain integral/binary semantics despite float storage.
The safe-integer bound 2^53-1 is a float64 representation guard, not a business limit.
Missingness is never an observed zero. Parsing and eligibility must preserve source
states separately from the canonical vector.

## Input, identity and state ownership

Train requires exactly the 25 named columns in the schema; stream requires exactly 24.
Header order is free. Missing, duplicate and unexpected names are dataset-level errors;
the stream must not contain a label column. Duplicate headers are checked before mapping.
Unexpected CSV corruption that loses logical record boundaries is fatal. A known-boundary
row with wrong width is isolated as a failed record, without inventing missing columns,
IDs or row alignment. Replay never sorts/reorders/drops source rows.

Training targets must be the original binary labels 0/1, with no missing-target imputation.
Missing/invalid targets or grouping identity stop training/evaluation preflight for review;
they are not silently relabelled, resampled away or used to construct different folds.

`session_id` is an opaque original string: nonempty after a whitespace-only check, preserved
without ID case folding or trimming for output/deduplication. The first exact ID occurrence
reserves the ID even if its record subsequently fails; later occurrences fail under A2.
No new business ID pattern is imposed. `account_id` is grouping/operational metadata;
it must be present for training grouping. A missing per-record account at inference is a
recovery issue, not itself a predictor or automatic failure if other eligibility holds.

IDs, label, record index, operational timestamps, account aggregates, issue codes and
runtime metadata never enter predictors. Metadata contains deterministic, deduplicated
issue codes and parser states. Normalization alone is not a fraud signal.

| State | Meaning | Canonical representation | Can alone establish substantive information? |
|---|---|---|---|
| OBSERVED_VALID | Valid substantive source value, including true zero | Actual value | Yes |
| ABSENT | Recognized sensor/token absent in a valid observed container | Presence 0, missing sensor statistics | Only with genuinely observed recognized/empty coverage, not an unknown-only container |
| VALID_EMPTY | Valid empty outer sensor object `{}` | Sensor count 0, all recognized flags 0, statistics missing | Yes: genuine empty coverage |
| MISSING | Blank or absent source value/statistic | Missing; preserve missing state | No |
| UNKNOWN | Syntactically valid value outside semantic vocabulary | Stable value/known flags/count as specified; metadata | Unknown-only inputs do not qualify |
| MALFORMED / INVALID | Invalid syntax, type, nonfinite or semantically invalid value | Affected value(s) missing; recover valid siblings where defined | No for the damaged value; valid sibling information can qualify |
| IMPUTED | Later training-fitted substitution | Fitted transform output only | Never; eligibility precedes imputation |

No generic percentage-missing rule exists. State enums are metadata, not extra predictors.
There is no valid-empty permission representation in this CSV contract; a blank is missing.

## N — Structured numeric fields

Trim surrounding ASCII whitespace; blank/whitespace-only becomes missing. Parse numeric
text explicitly; literal `N/A` and `-` are malformed, not ordinary blanks. Reject nonfinite
values as damaged measurements. Booleans are not numeric text. No observed minimum/maximum,
IQR threshold, quantile or correlation determines a validation limit or feature removal.

| Fields | Valid-value rule and rationale |
|---|---|
| `handshake_ms`, `scan_duration_ms`, `session_duration_s` | Finite and nonnegative: elapsed durations cannot be negative. Zero is valid; no upper bound is invented. |
| `retry_count`, `visible_network_count`, `process_count` | Nonnegative integral safe float64 integer. Integral decimal/exponent forms are allowed; validate exact count integrality/range before lossy float conversion. Count semantics justify these constraints. |
| `hour_of_day` | Integral 0..23, justified by hour semantics; retain this structured source separately from UTC derivations. |
| `sensor_consistency`, `battery_level`, `storage_free_ratio`, `ram_used_ratio`, `step_ratio`, `noise_a/b/c` | Finite only. Scale/denominator details are not sufficiently specified to enforce observed 0..1 limits or other business ranges. Negative values are not automatically invalid for these unspecified measurements. |

Invalid measurement -> missing plus issue metadata; other numeric values survive. Ordinary
blanks in `sensor_consistency` and `battery_level` are expected missingness and can remain
clean under the later fitted policy. Blanks in other supplied numeric fields are unexpected
missingness/recovery issues. All three noise fields remain in the approved baseline.

## C — Structured categorical fields

Trim ASCII whitespace and lowercase ASCII letters. Accept full ASCII tokens matching
`[a-z][a-z0-9_]*`; this is a syntax policy, not a fraud/business rule. Reviewed semantic
vocabularies are recorded in the schema: connection wifi/cellular/ethernet/unknown;
OS os_a/os_b/os_c; channel stable/beta/internal. They define recognized semantic values,
not the training-fitted encoder vocabulary.

| Input | Canonical value / state | Eligibility |
|---|---|---|
| Recognized category | Normalized category, OBSERVED_VALID | Yes, except connection `unknown` alone |
| Literal `connection_type=unknown` | Keep the legitimate category; uninformative-unknown metadata | Not sufficient alone |
| Novel syntactically valid category | Preserve normalized string, UNKNOWN; fitted encoder must have stable unknown handling | Not sufficient alone |
| Blank | Missing / MISSING | No |
| Invalid token syntax | Missing / MALFORMED, issue | No |

No UA value fills or overwrites a structured category. No stream-fitted vocabulary or
automatic canonical dimension expansion is allowed. Exact fitted encoding remains deferred.

## S — Sensor JSON, 33 slots

Recognized **case-sensitive** keys: accel, gyro, grav, rot, mag, prox, baro, light, in
the explicit order in the schema. Outer JSON must be an object. Invalid/truncated syntax,
non-object roots and nonstandard literal NaN/Infinity give missing coverage/statistics;
never reconstruct a truncated object. A syntactically valid numeric overflow is an invalid
measurement, not permission to discard valid siblings. Unknown keys never add features.

For a valid outer object, `sensor_count` counts distinct recognized keys regardless of
whether their nested statistics are complete or valid. All eight presence flags are
known, and `sensor_count = sum(recognized presence flags)`. Unknown keys are excluded.
No mean/variance aggregation is performed across sensors or incompatible units.

| Outer/nested state | Count and flags | Per-sensor statistics | Metadata / substantive information |
|---|---|---|---|
| Missing/blank source | All missing | All missing | MISSING; no sensor information |
| Invalid/truncated JSON or non-object root | All missing | All missing | INVALID; no inferred coverage |
| Genuine `{}` | Count 0; flags all 0 | All missing | VALID_EMPTY; substantive empty coverage |
| Unknown-only object | Count 0; known flags all 0 | All missing | UNKNOWN_ONLY; **not** genuine empty coverage; not sufficient for eligibility |
| Recognized sensor absent in otherwise valid object | Its flag 0 | Its three statistics missing | ABSENT; no fabricated statistics |
| Recognized key with `{}` or missing expected stats | Its flag 1; included in count | Missing stats stay missing; valid existing stats retained | Recognized presence is substantive; missing-stat issue |
| Recognized key with null/list/string/number/bool instead of object | Its flag 1; included in count | Its three statistics missing | Invalid nested type; retain recognized presence and other sensors |
| Valid nested object | Its flag 1 | Retain each independently valid mean/var/n | Observed measurements |
| Mixed known and unknown sensor keys | Count/flags use recognized keys only | Retain valid known statistics | Record unknown-key metadata, no new columns |
| Repeated outer recognized key | Presence certain, flag 1, counted once | All stats for that ambiguous sensor missing | Do not choose a first/last measurement; retain unambiguous sensors |
| Repeated nested statistic key | Presence unchanged | Only that ambiguous statistic missing | Retain other unambiguous statistics |

Nested `mean` must be a finite JSON number; `var` a finite nonnegative JSON number;
`n` a nonnegative integral safe float64 JSON number. JSON booleans, numeric strings,
null, arrays/objects, nonfinite values, negative variance and fractional/negative counts
are invalid measurements. Validate each independently; a valid zero remains zero. Extra
nested keys are ignored with metadata, without adding predictors. No unreviewed relation
such as requiring n>1 for a variance is imposed from assumptions about the generator.

## T — UTC timestamp, 4 slots

Accept an explicit timezone-aware extended ISO 8601 calendar timestamp with date/time
separated by T/t, hour/minute/second, optional fractional seconds and Z/z or a signed
HH:MM offset. Calendar/offset validity must be checked; normalize to UTC. Naive timestamps,
blank, invalid dates and unparseable strings produce four missing features and metadata.
Do not infer a timezone, fill from neighbours or treat offset/hour disagreement as fraud.

Use the **integer UTC hour** (0..23) and UTC weekday (Monday=0..Sunday=6):
sin/cos(2*pi*hour/24), sin/cos(2*pi*weekday/7). Minutes/seconds do not change the hour
definition. Aware nonzero offsets may be normalized to UTC without implying a local-time
interpretation. Preserve `hour_of_day` independently; no absolute date/epoch feature or
timestamp-driven replay reordering is included.

## P — Permission set, 11 slots

Split on semicolon, trim ASCII whitespace, lowercase ASCII letters, validate the **entire**
token with `[a-z][a-z0-9]*(?:[._][a-z0-9]+)*`, then deduplicate. This technical identifier
grammar allows unknown dotted/underscored names but rejects empty segments, whitespace,
control characters and punctuation outside the grammar. Case/order/duplicate normalization
is benign and order-invariant, not a suspicious-behaviour rule.

Known vocabulary: accounts, camera, contacts, loc.coarse, loc.fine, net.state, phone.state,
sms, storage.read, wifi.state. Multi-hot flags use only these ten tokens. Count **all**
distinct syntactically valid tokens, including unknowns; count may exceed sum(known flags).

| Raw list | Count/known flags | State and eligibility |
|---|---|---|
| Blank/whitespace-only | All 11 missing | MISSING; not a valid zero-permission set |
| Known valid tokens | Distinct count; known flags 0/1 | Recognized permission information is substantive |
| Mixed known + unknown valid tokens | Count includes both; only known flags set | Substantive known information retained; unknown metadata |
| Unknown-only valid tokens | Positive count; all known flags 0 | UNKNOWN_ONLY; count must not alone satisfy eligibility |
| Valid tokens plus malformed/empty tokens | Count valid distinct tokens; flags from valid known tokens | Ignore damaged tokens with explicit issue; retain valid substantive information |
| Only malformed/empty tokens, such as `;;` | All 11 missing, not fabricated zero count | MALFORMED/NO_VALID_TOKENS; no substantive permission input |

Unknown tokens never expand the schema. No token is assigned a sensitive/suspicious role
from its name. Parser state must distinguish missing from unknown-only and damaged lists.

## U — UA version, 3 slots

Trim outer ASCII whitespace and collapse horizontal spaces/tabs to one space. Match the
entire string case-insensitively against the three verified layouts (M.m.p are nonnegative
decimal integer components; OS/channel are identifier tokens):

```text
GCApp/M.m.p (OS; build=CHANNEL)
gcapp-M.m.p-CHANNEL OS
OS GCApp vM.m.p [CHANNEL]
```

Store only `ua_major`, `ua_minor`, `ua_patch`; enforce safe float64 integer representation.
Blank/unrecognized format/invalid version -> all three missing and metadata, no heuristic
version guessing. Valid parsed version can remain substantive even if a parsed OS/channel
token is unknown or conflicts with a structured source. Compare normalized OS/channel only
when parsable and source values are present; report conflicts as metadata. Keep the valid
structured value, never choose an authoritative source or fill missing structured values
from UA. No raw string or format-ID predictor is added. Version components are ordinal
representations with uncertain distance/lifecycle meaning and are account-constant in the
training data; this is a memorization risk to investigate, not proven leakage.

## E — Pre-imputation eligibility and processing status

Evaluate identity/duplicate policy first, then substantive source/parser states. A non-NaN
canonical vector is insufficient: unknown-only inputs can yield observed-looking counts
and flags. Imputers, metadata and fallback outputs cannot create eligibility.

| Available information, with valid first-occurrence identity | Eligible? | Acceptance criterion for Phase 2 |
|---|---|---|
| Any valid substantive structured number, including observed 0 | Yes | Retain the value; other damaged fields may recover |
| Recognized structured category other than connection unknown alone | Yes | Preserve source category without UA filling |
| Valid UTC timestamp or parsed valid version | Yes | Real source-derived information before fitted transforms |
| Genuine empty sensor `{}` | Yes | Source state VALID_EMPTY, not just a zero-count vector |
| Recognized sensor presence with invalid/missing nested statistics | Yes | Actual known key retained; count includes it; corrupt stats missing |
| At least one recognized valid permission token | Yes | Ignore malformed siblings explicitly; unknowns counted without schema growth |
| Unknown-only sensor/permission object/list, even with finite count/flags | No, if sole input | Same canonical-looking zeros/counts do not imply substantive recognized coverage |
| Only IDs, flags, issue metadata or connection unknown | No | Failed with empty score; never invent a risk value |
| All substantive values missing/invalid; fitted imputer could fill everything | No | Reject before preprocessing; no entirely-imputed inference |
| Missing/blank identity or later duplicate | No | Explicit failed terminal row under A2, irrespective of other values |
| Valid siblings plus partially malformed raw groups | Yes | Recover-first; do not reject every damaged record |

Zero numeric inputs and valid categories are accepted because their source states are
valid, not because zero-filled fallbacks are allowed. If information comes only from a
group being removed by an approved ablation, document the resulting eligibility/coverage
policy before that comparison; do not silently swap sampling strategy or inputs.

`clean`: eligible score with only valid normalization/expected missingness. `recovered`:
eligible genuine score after unexpected missing/malformed/unknown/conflicting source
handling. `failed`: unrecoverable record/identity or no substantive information, empty
score. Status reflects processing quality, not fraud. Unexpected extractor/model/schema
bugs and invalid model output remain fatal invariants, not fake record failures. Every
supplied damaged record has other usable groups, but 4,430 genuine finite scores remain
a later full-replay target, **not a result of this design**. Eligibility is not predictive
reliability; masked-input evaluation remains separately required.

## Provenance, preprocessing and remaining work

F00 keeps structured information; F01 keeps all 69 base slots. F02/F03/F04/F05 remove
sensor/timestamp/permission/UA-derived groups respectively, including any later approved
dependent indicators/interactions/transforms. Structured sensor consistency, structured
hour and structured OS/channel remain when a partially redundant raw group is ablated.
No baseline interactions or additional predictive indicators are introduced here.

F06 is **PROPOSED/CONDITIONAL, NOT AUTHORIZED**: remove noise_a, process_count,
storage_free_ratio and all three UA version slots (69-6=63 base slots). Retain sensor
consistency because the existing within-account association merits study, not because
importance is established. Separate approval/workload assessment precedes any execution.

Shared deterministic extraction remains the common train/serve boundary. Later fitted
preprocessing may differ by model while preserving the same source information: LR/MLP
compatible imputation/encoding/scaling; RF compatible missing handling/encoding without
unnecessary scaling; HGB preferably compatible native numeric missing handling. Exact
imputation, predictive missing indicators, encoders/scalers, estimator settings, ratios,
weight formulas and inner-validation configuration remain deferred to Phase 2 or before
their dependent Phase 3 experiments. All learned state fits training partitions only;
validation distribution stays original, all-missing columns keep stable schema, and
unknown handling never refits on held-out/stream data. No outer-validation early stopping
or hidden row-random inner validation is permitted.

Phase 2 acceptance must implement and test every state/edge case above, plus train/serve
feature parity, 69 ordered slots, dtype stability, order/dedup invariance, all-missing-fold
handling and explicit metadata exclusion. T03-T08/E12 are **NOT RUN** here. This contract
documents deterministic design; analytical parsers and design checks are not production
extractor verification. No predictive model, fitted preprocessing or stream is implemented
by this document.
