"""Exactly the approved A15A tempered positive-account objective and diagnostics."""
from collections import Counter
import numpy as np
from experiments.metrics import recall_at_fpr_one_percent


def tempered_positive_weights(labels,accounts):
    labels,accounts=np.asarray(labels),np.asarray(accounts)
    if labels.ndim!=1 or accounts.shape!=labels.shape or set(labels.tolist())!={0,1}:
        raise ValueError('Aligned original training labels with both classes required')
    positive=labels==1;counts=Counter(accounts[positive].tolist())
    n_positive=int(positive.sum());n_accounts=len(counts)
    weights=np.ones(len(labels),dtype=float)
    weights[positive]=[.5+.5*n_positive/(n_accounts*counts[a]) for a in accounts[positive]]
    if not np.isfinite(weights).all() or (weights<=0).any():raise RuntimeError('Invalid training weights')
    if not np.isclose(weights[positive].sum(),n_positive,rtol=1e-13,atol=1e-13):raise RuntimeError('Positive objective mass changed')
    if weights[~positive].sum()!=int((~positive).sum()):raise RuntimeError('Negative objective mass changed')
    return weights


def fixed_threshold_diagnostics(labels,scores,mask,overall_diagnostic):
    """Use the ALL-validation threshold; never retune it for the subgroup."""
    labels,scores,mask=map(np.asarray,(labels,scores,mask))
    if labels.shape!=scores.shape or mask.shape!=labels.shape or mask.dtype!=np.dtype(bool):
        raise ValueError('Subgroup mask must preserve original row alignment')
    y=labels[mask];positive=int((y==1).sum());negative=int((y==0).sum())
    composition={'rows':len(y),'positive':positive,'negative':negative}
    if overall_diagnostic['status']!='REPORTED':
        return {**composition,'status':'NOT_REPORTED','reason':'Overall fold diagnostic lacks support'}
    threshold=overall_diagnostic['threshold']
    predicted=np.zeros(len(y),dtype=bool) if threshold=='+infinity' else scores[mask]>=threshold
    tp=int((predicted&(y==1)).sum());fp=int((predicted&(y==0)).sum())
    return {**composition,'status':'REPORTED','threshold_source':'overall_fold_diagnostic',
        'threshold':threshold,'true_positives':tp,'false_positives':fp,
        'recall':tp/positive if positive else None,'false_positive_rate':fp/negative if negative else None,
        'interpretation':'No subgroup retuning; subgroup FPR may exceed1% even when overall FPR<=1%; no deployment threshold'}
