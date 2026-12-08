"""Prepare a private bounded artifact-verification workload; never fit or select a model."""
import argparse
import json
from pathlib import Path
import numpy as np
from analysis.common import private_directory,write_json,sha256
from fraud_pipeline.schema import STREAM_COLUMNS
from fraud_pipeline.validation import read_csv


def run(args):
    private=private_directory(args.evidence_dir);scores=np.load(private/'training_scores.npy')
    config=json.loads((Path(__file__).resolve().parents[1]/'configs/baseline.a12.v1.json').read_text())
    if sha256(args.train)!=config['training_source_sha256'] or sha256(args.stream)!=config['verification_stream_source_sha256']:
        raise RuntimeError('Original verification source fingerprint differs')
    positions=set(np.linspace(0,len(scores)-1,64,dtype=int).tolist());items=[]
    for i,row in enumerate(read_csv(args.train,training=True)):
        if i in positions:items.append({'dataset':'training','source_index':i,'raw':{n:row.fields[n] for n in STREAM_COLUMNS},'pre_serialization_score':float(scores[i]),'expected_quality':'clean'})
    anomalies=json.loads((Path(args.frozen_private_dir)/'anomalies.json').read_text())['stream']
    indices={entry['record_index'] for entry in anomalies}
    for row in read_csv(args.stream):
        if row.record_index in indices:items.append({'dataset':'damaged_stream','source_index':row.record_index-1,'raw':row.fields,'pre_serialization_score':None,'expected_quality':'recovered'})
    if len(items)!=72 or len(indices)!=8:raise RuntimeError('Expected retained 64 training + eight confirmed damaged stream inputs')
    write_json(private/'artifact_workload.json',{'items':items,'training_source_sha256':sha256(args.train),'stream_source_sha256':sha256(args.stream),
        'scope':'Targeted artifact verification only; no classifier metrics, fitting, replay, output sink or hidden-stream performance'})
    print('Private artifact workload prepared:64 training/eight confirmed damaged stream inputs; zero fits')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['train','stream','frozen-private-dir','evidence-dir']:parser.add_argument('--'+name,required=True)
    run(parser.parse_args())
