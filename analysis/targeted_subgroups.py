"""Fixed outside-account corruption diagnostics from retained A14 predictions only."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np
from analysis.common import sha256,write_json
from experiments.protocols import paired_coverage,aggregates


def run(train,frozen_path,account_table,registry_path):
    private=registry_path.parent;snapshot=json.loads((private/'effective_config.json').read_text())
    assert sha256(train)==snapshot['source_sha256'] and sha256(frozen_path)==snapshot['frozen_sha256']
    with train.open(newline='') as h:source=list(csv.DictReader(h))
    frozen=json.loads(frozen_path.read_text())
    assert [[r['session_id'],r['account_id']] for r in source]==frozen['row_identity_private']
    with account_table.open(newline='') as h:accounts=list(csv.DictReader(h))
    accounts.sort(key=lambda r:int(r['positives']),reverse=True);heavy={r['account_id'] for r in accounts[:6]}
    labels=np.array([int(r['label']) for r in source]);groups=np.array([r['account_id'] for r in source])
    rows=[]
    for entry in json.loads(registry_path.read_text()):
        candidate,number=entry['candidate'],entry['fold'];directory=Path(entry['bundle']).parent
        fold=next(f for f in frozen['folds'] if f['fold']==number);idx=np.array(fold['validation'])
        with (directory/'heldout_predictions.csv').open(newline='') as h:prediction=list(csv.DictReader(h))
        assert [int(r['source_index_zero_based']) for r in prediction]==idx.tolist()
        original=np.array([float(r['positive_score']) for r in prediction]);dominant=np.isin(groups[idx],list(heavy))
        for scenario in ['blank_timestamp','truncated_sensor','invalid_handshake','invalid_retry']:
            data=np.load(directory/f'{scenario}.npz');np.testing.assert_array_equal(data['indices'],idx)
            for name,mask in [('all',np.ones(len(idx),dtype=bool)),('dominant_six',dominant),('outside_dominant_six',~dominant)]:
                comparison=paired_coverage(labels[idx][mask],original[mask],data['scores'][mask],data['eligible'][mask])
                y=labels[idx][mask];a=groups[idx][mask]
                rows.append({'candidate':candidate,'fold':number,'scenario':scenario,'group':name,'status':'PASS',
                    'composition':{'rows':len(y),'positive':int(y.sum()),'negative':int(len(y)-y.sum()),'accounts':len(set(a)),
                        'positive_containing_accounts':len(set(a[y==1]))},'metrics':comparison['corrupted'],'comparison':comparison})
    summary={}
    for candidate in sorted(set(r['candidate'] for r in rows)):
        summary[candidate]={}
        for scenario in ['blank_timestamp','truncated_sensor','invalid_handshake','invalid_retry']:
            summary[candidate][scenario]={group:aggregates([r for r in rows if (r['candidate'],r['scenario'],r['group'])==(candidate,scenario,group)]) for group in ['all','dominant_six','outside_dominant_six']}
    return {'status':'PASS','classifier_fits':0,'new_scoring_calls':0,'rows':rows,'summary':summary,
        'hypothesis':'Overall corruption ranking gains may not transfer consistently outside the fixed dominant-six group',
        'fixed_group_source_sha256':sha256(account_table),
        'scope':'Retained A14 held-out predictions only, fixed Phase1 label-aware retrospective groups; sparse support, not independent test or causal evidence'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['train','frozen','account-table','registry','report']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();result=run(a.train,a.frozen,a.account_table,a.registry);write_json(a.report,result)
    print('Retained-prediction corruption subgroup diagnostics PASS, rows',len(result['rows']),'zero fits/scoring calls')
