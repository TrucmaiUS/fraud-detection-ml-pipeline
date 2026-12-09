"""Predeclared A14 account weighting and support-aware retrospective diagnostics."""
from collections import Counter
import numpy as np
from experiments.protocols import supported_metrics
from experiments.metrics import recall_at_fpr_one_percent


def account_weights(accounts,kind):
    accounts=np.asarray(accounts)
    if accounts.ndim!=1 or not len(accounts):raise ValueError('Nonempty original training account vector required')
    if kind=='none':return np.ones(len(accounts),dtype=float)
    if kind not in ('inverse_sqrt','inverse'):raise ValueError('Only two declared account weighting formulas are supported')
    counts=Counter(accounts.tolist());power=.5 if kind=='inverse_sqrt' else 1.
    unscaled=np.asarray([counts[a]**(-power) for a in accounts],dtype=float)
    return unscaled/unscaled.mean()


def distribution(values):
    values=np.asarray(values,dtype=float)
    if not len(values):return {'status':'NOT_REPORTED','count':0,'reason':'No supported accounts'}
    return {'status':'REPORTED','count':len(values),'mean':float(values.mean()),'median':float(np.median(values)),
        'q25':float(np.quantile(values,.25)),'q75':float(np.quantile(values,.75)),'min':float(values.min()),'max':float(values.max())}


def account_diagnostics(labels,scores,accounts):
    """Private rows may include IDs; caller publishes only the aggregate return."""
    labels,scores,accounts=map(np.asarray,(labels,scores,accounts))
    if not (labels.shape==scores.shape==accounts.shape):raise ValueError('Account diagnostic row alignment mismatch')
    global_low=recall_at_fpr_one_percent(labels,scores)
    threshold=global_low.get('threshold')
    decisions=None if global_low['status']!='REPORTED' else np.zeros(len(labels),dtype=bool) if threshold=='+infinity' else scores>=threshold
    rows=[]
    for account in sorted(set(accounts.tolist())):
        mask=accounts==account;y=labels[mask];s=scores[mask];positive=int(y.sum());negative=len(y)-positive
        metrics=supported_metrics(y,s)
        rows.append({'account_id':account,'rows':len(y),'positive':positive,'negative':negative,'prevalence':float(y.mean()),
            'metrics':metrics,'recall_at_global_fold_diagnostic_threshold':None if not positive or decisions is None else float(decisions[mask][y==1].mean())})
    mixed=[r for r in rows if r['metrics']['status']=='REPORTED']
    return {'accounts':len(rows),'positive_containing_accounts':sum(r['positive']>0 for r in rows),'mixed_class_accounts':len(mixed),
        'positive_only_accounts':sum(r['negative']==0 for r in rows),'negative_only_accounts':sum(r['positive']==0 for r in rows),
        'positive_support_distribution':distribution([r['positive'] for r in rows if r['positive']]),
        'negative_support_distribution':distribution([r['negative'] for r in rows]),
        'mixed_account_AP':distribution([r['metrics']['average_precision'] for r in mixed]),
        'mixed_account_ROC_AUC':distribution([r['metrics']['roc_auc'] for r in mixed]),
        'positive_account_recall_at_global_fold_diagnostic':distribution([r['recall_at_global_fold_diagnostic_threshold'] for r in rows if r['recall_at_global_fold_diagnostic_threshold'] is not None]),
        'low_fpr_account_support':sum(r['metrics']['recall_at_fpr_le_0.01']['status']=='REPORTED' for r in rows),
        'interpretation':'Equal-account descriptive distributions, sparse/conditional support; fold threshold label-aware diagnostic, not deployment threshold or independent test'},rows


def objective_mass(labels,accounts,weights,heavy):
    labels,accounts,weights=map(np.asarray,(labels,accounts,weights));positive=labels==1;dominant=np.isin(accounts,list(heavy))
    mass=Counter()
    for account,weight in zip(accounts,weights,strict=True):mass[account]+=float(weight)
    return {'rows':len(labels),'accounts':len(mass),'mean_weight':float(weights.mean()),'min_weight':float(weights.min()),'max_weight':float(weights.max()),
        'positive_weight_fraction':float(weights[positive].sum()/weights.sum()),
        'negative_weight_fraction':float(weights[~positive].sum()/weights.sum()),
        'dominant_six_total_weight_share':float(weights[dominant].sum()/weights.sum()),
        'dominant_six_positive_weight_share':float(weights[dominant&positive].sum()/weights[positive].sum()),
        'largest_account_weight_share':max(mass.values())/weights.sum(),
        'effective_weighted_sample_size':float(weights.sum()**2/(weights@weights))}
