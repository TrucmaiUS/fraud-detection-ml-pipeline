"""Private multi-record exact LR evidence. One load; bounded batch selection; no fitting."""
import json
from pathlib import Path

import joblib
import numpy as np

from fraud_pipeline.artifacts import file_sha
from fraud_pipeline.extension_explain import explain
from fraud_pipeline.inference import positive_class_scores
from fraud_pipeline.release_artifacts import load_release
from fraud_pipeline.schema import canonical_frame, GROUPS
from fraud_pipeline.validation import read_csv, IdentityPolicy, process_record

TOLERANCE = 1e-12
MAX_SELECTED = 64
POLICY = ('Minimum, lower median and maximum genuine score in this input; ties use the '
          'lowest record index. Relative score positions, not fraud labels or thresholds.')


def selection(value):
    if value == 'representative':
        return None
    indices = []
    for part in value.split(','):
        ends = part.strip().split('-')
        if not 1 <= len(ends) <= 2 or not all(v.isdecimal() for v in ends):
            raise ValueError('Use representative, 1,5,10 or 1-8 (maximum 64 records).')
        first, last = int(ends[0]), int(ends[-1])
        if first < 1 or last < first or last-first >= MAX_SELECTED:
            raise ValueError('Record indices must be positive, ascending within ranges; maximum 64.')
        indices.extend(range(first, last+1))
        if len(set(indices)) > MAX_SELECTED:
            raise ValueError('Select at most 64 records.')
    return list(dict.fromkeys(indices))


def representatives(scored):
    ordered = sorted(scored, key=lambda item: (item[1], item[0]))
    if not ordered:
        raise ValueError('No eligible scored observations are available.')
    targets = [ordered[i][1] for i in (0, (len(ordered)-1)//2, len(ordered)-1)]
    return list(dict.fromkeys(min(i for i, score in ordered if score == target) for target in targets))


def document(loaded, outcome, expected_score=None):
    if not loaded.inference.eligible(outcome):
        return {'record_index': outcome.record_index, 'status': 'failed', 'risk_score': None,
                'reconstruction': None, 'issue_codes': list(outcome.issue_codes)}
    matrix = loaded.inference.preprocessor.transform(canonical_frame([outcome.features]))
    score = (float(positive_class_scores(loaded.inference.estimator, matrix)[0])
             if expected_score is None else float(expected_score))
    result = explain(loaded.inference, matrix)
    np.testing.assert_allclose(result['score'][0], score, rtol=TOLERANCE, atol=TOLERANCE)
    provenance = loaded.inference.preprocessor.manifest()['provenance']
    terms = [{'feature': name, 'kind': ('missing indicator' if name.startswith('missing__') else
              'categorical one-hot' if name.startswith('category__') else 'numeric transformed'),
              'source_group': GROUPS[entry['base_feature']], 'logit_contribution': float(value)}
             for name, value, entry in zip(result['names'], result['contributions'][0], provenance, strict=True)]
    groups = {name: float(value[0]) for name, value in result['groups'].items()}
    total = float(result['contributions'][0].sum())
    logit = float(result['logit'][0])
    np.testing.assert_allclose(sum(groups.values()), total, rtol=TOLERANCE, atol=TOLERANCE)
    np.testing.assert_allclose(result['intercept']+total, logit, rtol=TOLERANCE, atol=TOLERANCE)
    return {'record_index': outcome.record_index, 'status': outcome.quality, 'risk_score': score,
            'intercept': result['intercept'], 'logit': logit, 'groups': groups, 'contributions': terms,
            'reconstruction': {'verified': True, 'contribution_sum': total,
                'reconstructed_logit': result['intercept']+total, 'reconstructed_score': float(result['score'][0]),
                'score_absolute_error': abs(float(result['score'][0])-score), 'rtol': TOLERANCE, 'atol': TOLERANCE}}


def build(source, model_dir, requested='representative'):
    selected = selection(requested)
    source_sha = file_sha(source)
    loaded = load_release(model_dir)
    before = joblib.hash(loaded.inference)
    identity = IdentityPolicy()
    chosen, scored, batch = {}, [], []
    def flush():
        if batch:
            scores = loaded.predict_canonical(canonical_frame([o.features for o in batch]))
            scored.extend((o.record_index, float(s)) for o, s in zip(batch, scores, strict=True))
            batch.clear()
    for raw in read_csv(source):
        outcome = process_record(raw, identity)
        if selected is None:
            if loaded.inference.eligible(outcome):
                batch.append(outcome)
                if len(batch) == 128:
                    flush()
        elif outcome.record_index in selected:
            chosen[outcome.record_index] = document(loaded, outcome)
    if selected is None:
        flush()
        selected = representatives(scored)
        selected_scores = {i:score for i,score in scored if i in selected}
        # Only three outcomes are revisited; no second pass of model scoring over the stream.
        identity = IdentityPolicy()
        for raw in read_csv(source):
            outcome = process_record(raw, identity)
            if outcome.record_index in selected:
                chosen[outcome.record_index] = document(loaded, outcome, selected_scores[outcome.record_index])
    if set(selected) != set(chosen):
        raise ValueError('A selected record index is outside this input.')
    if joblib.hash(loaded.inference) != before:
        raise ValueError('Fitted model state changed during explanation.')
    if file_sha(source) != source_sha:
        raise ValueError('Input changed during explanation; discard this incomplete capture.')
    return {'format': 'fraud.presentation.explanations.v1', 'release_id': loaded.manifest['release_id'],
            'input_sha256': source_sha, 'selection': requested, 'selection_policy': POLICY if requested == 'representative' else
            'Caller-selected 1-based logical record indices, in requested order.',
            'scored_selection_support': len(scored) if requested == 'representative' else None,
            'model_loads': 1, 'fitted_state_unchanged': True,
            'meaning': 'Exact fitted-model attribution in logit space, not causal explanation.',
            'records': [chosen[i] for i in selected]}


def write(source, model_dir, output, requested):
    result = build(source, model_dir, requested)
    with Path(output).open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    return result
