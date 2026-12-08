"""Actual intermediate fold-bundle inference in the isolated serving dependency image.

This is a bounded evaluation harness, not the streaming runtime or final artifact.
Only trusted private bundles with a verified retained checksum may be loaded.
"""
import argparse
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import platform
import sys
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from fraud_pipeline.features import extract_record
from fraud_pipeline.schema import canonical_frame
from fraud_pipeline.inference import positive_class_scores


def single_score(raw,bundle):
    start=time.perf_counter_ns()
    features=extract_record(raw);extracted=time.perf_counter_ns()
    if not features.substantive_sources:raise ValueError('No substantive source information')
    frame=canonical_frame([features]);framed=time.perf_counter_ns()
    matrix=bundle.preprocessor.transform(frame);transformed=time.perf_counter_ns()
    score=positive_class_scores(bundle.estimator,matrix)[0];scored=time.perf_counter_ns()
    return float(score),{'extraction_ms':(extracted-start)/1e6,'canonical_frame_ms':(framed-extracted)/1e6,
        'preprocessing_ms':(transformed-framed)/1e6,'classifier_score_ms':(scored-transformed)/1e6,
        'end_to_end_ms':(scored-start)/1e6}


def time_summary(values):
    values=np.asarray(values,dtype=float)
    return {'count':len(values),'mean':float(values.mean()),'median':float(np.median(values)),
        'p95':float(np.quantile(values,.95)),'min':float(values.min()),'max':float(values.max())}


def verify(workload_path,output_path):
    requirements=Path(__file__).resolve().parents[1]/'requirements/serving.txt'
    if requirements.read_bytes()!=Path('/tmp/requirements.txt').read_bytes():raise RuntimeError('Serving image was not built from current pinned requirements')
    for line in requirements.read_text().splitlines():
        if line and not line.startswith('#'):
            name,pin=line.split('==')
            if metadata.version(name)!=pin:raise RuntimeError('Serving dependency pin mismatch: '+name)
    for name in ['imblearn','pytest','matplotlib']:
        if util.find_spec(name) is not None:raise RuntimeError('Experiment/test dependency present in serving image: '+name)
    workload=json.loads(Path(workload_path).read_text());rows=[]
    for item in workload['items']:
        path=Path(item['bundle_path'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item['bundle_sha256']:raise RuntimeError('Trusted bundle checksum mismatch')
        bundle=joblib.load(path);state=joblib.hash(bundle)
        frame=canonical_frame([extract_record(raw) for raw in item['raw']])
        batch=bundle.predict_canonical(frame)
        single=np.array([single_score(raw,bundle)[0] for raw in item['raw']])
        np.testing.assert_allclose(batch,item['expected_scores'],rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(single,batch,rtol=1e-12,atol=1e-12)
        if state!=joblib.hash(bundle):raise RuntimeError('Serving inference mutated fitted state')
        rows.append({'configuration':item['configuration'],'fold':item['fold'],'records':len(batch),'status':'PASS',
            'maximum_absolute_batch_single_difference':float(np.max(np.abs(batch-single)))})
    if any(name=='experiments' or name.startswith('experiments.') for name in sys.modules):raise RuntimeError('Training orchestration imported in inference')
    result={'status':'PASS','rows':rows,'total_records':sum(r['records'] for r in rows),
        'runtime':{name:metadata.version(name) for name in ['pandas','numpy','scipy','scikit-learn','joblib','python-dateutil','tzdata','threadpoolctl','cloudpickle']},
        'python':platform.python_version(),'system':platform.system(),'machine':platform.machine(),
        'serving_requirements_sha256':hashlib.sha256(requirements.read_bytes()).hexdigest(),
        'experiment_test_plot_dependencies_absent':True,'training_orchestration_not_imported':True,
        'limits':'Intermediate fold bundles only; no final-artifact T08 or streaming/SLA claim'}
    Path(output_path).write_text(json.dumps(result,indent=2)+'\n')
    print('Isolated serving evaluation PASS:',len(rows),'bundles,',result['total_records'],'records')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workload',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args()
    with threadpool_limits(limits=1):verify(args.workload,args.output)
