"""A11: bounded latency, serialization and score parity using actual retained fold models."""
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from analysis.common import sha256, write_json
from experiments.continuation import Context
from experiments.diagnostics import arguments, continuation_results, bundle_for, serving_raw
from experiments.stage_a import require
from fraud_pipeline.features import extract_record
from fraud_pipeline.schema import canonical_frame
from verification.intermediate_serving import single_score, time_summary


def run(ctx):
    require(not (ctx.report/'serving.json').exists(),'Refusing to overwrite measured serving evidence')
    result,directory=continuation_results(ctx)
    selection=json.loads((ctx.report/'diagnostic_selection.json').read_text())
    require(selection['bc_results_sha256']==sha256(ctx.report/'bc_results.json'),'Diagnostic selection identity changed')
    configurations=[('M02','I00'),('M04','I00'),('M08','I00')]+[tuple(v) for v in selection['additional']]
    config=ctx.protocol['serving'];private=ctx.private/'serving';private.mkdir(exist_ok=True)
    write_json(ctx.report/'serving_effective_config.json',{'created_utc_before_benchmark':datetime.now(timezone.utc).isoformat(),
        'configurations':configurations,'settings':config,'experiment_binding':ctx.snapshot('E'),
        'timing_boundary':'Already parsed raw record; extraction, eligibility, typed canonical frame, fitted preprocessing, genuine classifier score. Excludes CSV parsing, dataset identity reservation, queue/sink/logging, model load and imports. Component timers within same call; no concurrent/nested execution.',
        'load_boundary':'joblib.load of compressed trusted intermediate bundle, repeated 3 times in warm OS cache; imports/startup excluded'})
    rows=[];workload=[];started=time.perf_counter()
    for model,strategy in configurations:
        for fold in [1,2,3]:
            print('Serving evaluation',model,strategy,'fold',fold,flush=True)
            idx=ctx.fold(fold)['validation'];positions=np.linspace(0,len(idx)-1,config['records_per_fold'],dtype=int)
            raw=[serving_raw(ctx.raw[idx[p]]) for p in positions]
            expected=ctx.scores[(model,strategy,fold)][positions]
            if strategy=='I00':path=ctx.stage_a/ctx.refs[(model,strategy,fold)]['experiment_id']/'fold_inference.joblib'
            else:path=directory/next(r['experiment_id'] for r in result['rows'] if r['stage']=='B' and (r['model_id'],r['strategy'],r['fold'])==(model,strategy,fold))/'fold_inference.joblib'
            load_times=[]
            for _ in range(config['load_repetitions']):
                clock=time.perf_counter_ns();loaded=joblib.load(path);load_times.append((time.perf_counter_ns()-clock)/1e6)
            bundle=bundle_for(ctx,result,directory,model,strategy,fold);state=joblib.hash(bundle)
            frame=canonical_frame([extract_record(r) for r in raw]);batch=bundle.predict_canonical(frame)
            np.testing.assert_allclose(batch,expected,rtol=config['parity_rtol'],atol=config['parity_atol'])
            for record in raw[:config['warmup_records']]:single_score(record,bundle)
            timings=defaultdict(list);differences=[]
            for _ in range(config['repetitions']):
                for record,score in zip(raw,expected,strict=True):
                    actual,measured=single_score(record,bundle)
                    np.testing.assert_allclose(actual,score,rtol=config['parity_rtol'],atol=config['parity_atol'])
                    differences.append(abs(actual-score))
                    for component,value in measured.items():timings[component].append(value)
            clock=time.perf_counter_ns();roundtrip=private/f'{model}-{strategy}-f{fold}-roundtrip.joblib'
            joblib.dump(bundle,roundtrip,compress=3);serialization_ms=(time.perf_counter_ns()-clock)/1e6
            restored=joblib.load(roundtrip);np.testing.assert_allclose(restored.predict_canonical(frame),batch,rtol=1e-12,atol=1e-12)
            require(joblib.hash(bundle)==state,'Serving calls mutated fitted state')
            rows.append({'model_id':model,'strategy':strategy,'fold':fold,'status':'PASS','representative_records':len(raw),
                'measured_calls':len(differences),'warmup_calls':config['warmup_records'],'timing_ms':{k:time_summary(v) for k,v in timings.items()},
                'artifact_bytes':path.stat().st_size,'load_ms':time_summary(load_times),'serialization_ms':serialization_ms,
                'roundtrip_bytes':roundtrip.stat().st_size,'serialization_roundtrip_parity':True,'fitted_state_unchanged':True,
                'batch_single_max_absolute_score_difference':max(differences),'expected_retained_scores_match':True})
            workload.append({'configuration':f'{model}-{strategy}','fold':fold,'bundle_path':str(path),
                'bundle_sha256':sha256(path),'raw':raw,'expected_scores':expected.tolist()})
    write_json(private/'isolated_workload.json',{'items':workload,'private':True})
    output={'rows':rows,'classifier_fits':0,'measured_calls':sum(r['measured_calls'] for r in rows),
        'distinct_fold_sample_records':sum(r['representative_records'] for r in rows),'wall_seconds':time.perf_counter()-started,
        'parity_rtol':1e-12,'parity_atol':1e-12,'limits':'Intermediate folds on finite selected held-out workload; warm-cache loads. No production SLA, throughput, final artifact or full final T08 claim.'}
    write_json(ctx.report/'serving.json',output);ctx.final_invariants()
    print('Serving evaluation complete:',len(rows),'bundles,',output['measured_calls'],'measured calls',flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):run(Context(arguments()))
