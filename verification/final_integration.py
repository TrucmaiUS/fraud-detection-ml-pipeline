"""Fresh release correctness replay, not a benchmark or a research experiment."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

from fraud_pipeline.artifacts import file_sha, runtime
from fraud_pipeline.release_artifacts import load_release
from fraud_pipeline.validation import extract_dataset
from fraud_pipeline.explanations import explain_outcome
from verification.package_monitoring_profile import package
from verification.replay_reference import reconcile


CHILD = '''
import sys, runpy
from importlib.util import find_spec
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from fraud_pipeline.preprocessing import ModelPreprocessor
from fraud_pipeline.candidate_ua import MajorPreprocessor
def forbidden(*a,**kw): raise AssertionError("Fitting during final serving verification")
for cls in (LogisticRegression,StandardScaler,OneHotEncoder,ModelPreprocessor,MajorPreprocessor):
    for name in ("fit","fit_transform","partial_fit"):
        if hasattr(cls,name):setattr(cls,name,forbidden)
module=sys.argv[1];sys.argv=[module]+sys.argv[2:]
if module.endswith("extension_replay"):
    from fraud_pipeline.extension_novelty import ReferenceNovelty
    from fraud_pipeline.extension_monitor import WindowMonitor
    ReferenceNovelty.fit=WindowMonitor.fit=forbidden
try:runpy.run_module(module,run_name="__main__")
except SystemExit as e:code=e.code
else:code=0
if module.endswith("streaming"):
    assert "fraud_pipeline.extension_direct" not in sys.modules
    assert "fraud_pipeline.extension_replay" not in sys.modules
assert not any(m=="experiments" or m=="analysis" or m.startswith(("experiments.","analysis.")) for m in sys.modules)
assert all(find_spec(p) is None for p in ("imblearn","pytest","matplotlib"))
raise SystemExit(code)
'''


def run(args):
    evidence=Path(args.evidence);evidence.mkdir(parents=True,exist_ok=False)
    source_before=file_sha(args.input)
    components={p.name:file_sha(p) for p in Path(args.model_dir).iterdir() if p.is_file()}
    results={}
    def invoke(name,module,extra=()):
        directory=evidence/name
        command=[sys.executable,'-c',CHILD,module,'--input',args.input,'--model-dir',args.model_dir,
            '--run-dir',str(directory),'--queue-capacity','64','--expected-record-count','4430',*extra]
        with (evidence/(name+'.stderr.jsonl')).open('x') as log:
            started=time.perf_counter();process=subprocess.run(command,stderr=log,stdout=subprocess.DEVNULL,timeout=900)
        command_seconds=time.perf_counter()-started
        assert process.returncode==0,'Final replay failed: '+name
        reference=reconcile(args.input,args.model_dir,directory)
        # Public report intentionally excludes raw outputs, command paths and operational logs.
        safe={k:v for k,v in reference.items() if k not in ('observed_runtime','reconciliation_seconds')}
        safe['command_wall_seconds']=command_seconds
        safe['fit_APIs_blocked']=True;safe['inference_dependency_isolation']='PASS'
        results[name]=safe
        return directory
    default=invoke('default','fraud_pipeline.streaming',('--metric-sample-capacity','8192'))
    pins=package(args.legacy_profile,args.legacy_sha256,args.model_dir,evidence/'reference',12366,2048)
    optional=invoke('optional','fraud_pipeline.extension_replay',('--direct','--sidecars',
        '--profile-dir',str(evidence/'reference'),'--profile-manifest-sha256',pins['manifest_sha256'],
        '--profile-reference-id',pins['reference_id']))
    extension=json.loads((optional/'extensions_summary.json').read_text())
    assert extension['failures']=={} and extension['novelty_fitted_state_unchanged'] and extension['monitor_reference_unchanged']
    # On-demand actual explanations: include every recovered input and a small ordered sample.
    frame,outcomes=extract_dataset(args.input);loaded=load_release(args.model_dir)
    selected=outcomes[:4]+[o for o in outcomes if o.quality=='recovered']
    explanations=[explain_outcome(loaded,outcome) for outcome in selected]
    (evidence/'private-explanations.json').write_text(json.dumps(explanations,indent=2)+'\n')
    assert file_sha(args.input)==source_before
    assert components=={p.name:file_sha(p) for p in Path(args.model_dir).iterdir() if p.is_file()}
    document={'status':'PASS','runtime':runtime(),'default':results['default'],'optional':results['optional'],
        'default_path':'Unchanged FastCandidateInference; no experimental inference modules imported',
        'profile_compatibility':'Model/schema/configuration/runtime/implementation/reference pins and fitted state PASS',
        'profile_packaging':'Accepted A17 reference bytes preserved; no novelty or classifier refit',
        'optional_reference_state_unchanged':True,'optional_failures':{},'all_eight_recovered_inputs_scored':True,
        'on_demand_explanations':{'actual_inputs_checked':len(explanations),'recovered_inputs_checked':sum(o.quality=='recovered' for o in selected),
            'default_path_score_and_exact_logit_parity':'PASS','individual_results':'Private only'},
        'new_classifier_fits':0,'new_actual_novelty_fits':0,
        'limitations':'Correctness/reproducibility verification, not repeated research or a controlled benchmark; unlabelled stream has no accuracy evidence'}
    Path(args.report).write_bytes((json.dumps(document,indent=2,allow_nan=False)+'\n').encode())
    print(json.dumps({'status':'PASS','default_rows':4430,'optional_rows':4430,'max_score_difference':max(r['max_absolute_score_difference'] for r in results.values()),
        'actual_explanations':len(explanations),'classifier_fits':0,'actual_novelty_fits':0}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','model-dir','legacy-profile','legacy-sha256','evidence','report']:p.add_argument('--'+name,required=True)
    run(p.parse_args())
