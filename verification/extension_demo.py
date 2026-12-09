"""Synthetic exact-logit explanation using the already verified release; no fitting."""
import argparse
import json
from pathlib import Path
import numpy as np
from fraud_pipeline.release_artifacts import load_release
from fraud_pipeline.extension_direct import DirectInference
from fraud_pipeline.extension_explain import explain
from fraud_pipeline.validation import process_record,RawRecord,IdentityPolicy
from verification.baseline_artifact import synthetic_cases


def run(model_dir,output=None):
    direct=DirectInference(load_release(model_dir));rows=[];identity=IdentityPolicy()
    for i,raw in enumerate(synthetic_cases()[:5],1):
        outcome=process_record(RawRecord(i,raw),identity);score=direct.score_outcome(outcome)
        result=explain(direct.inference,direct._last_validated[2])
        np.testing.assert_allclose(score,result['score'][0],rtol=1e-12,atol=1e-12)
        rows.append({'synthetic_case':i,'status':outcome.quality,'risk_score':score,
            'intercept':result['intercept'],'logit':float(result['logit'][0]),
            'group_logit_contributions':{k:float(v[0]) for k,v in result['groups'].items()},
            'largest_absolute_terms':sorted([{'name':n,'logit_contribution':float(v)}
                for n,v in zip(result['names'],result['contributions'][0],strict=True)],key=lambda x:-abs(x['logit_contribution']))[:6]})
    document={'source':'Five public synthetic sessions only; strict existing release, zero fits',
        'status':'PASS','meaning':'Exact fitted classifier attribution, not causality or novelty attribution','examples':rows}
    if output:Path(output).write_text(json.dumps(document,indent=2)+'\n')
    print(json.dumps(document,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-dir',required=True);p.add_argument('--output')
    args=p.parse_args();run(args.model_dir,args.output)
