"""Independent bounded streaming/lifecycle tests; no private inputs or classifier fit."""
import csv
from dataclasses import replace
import io
import json
from pathlib import Path
import threading
import time
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from fraud_pipeline.artifacts import ROOT,load_artifact
from fraud_pipeline.preprocessing import ModelPreprocessor
from fraud_pipeline.stream_metrics import Metrics,ObservedQueue,Envelope,Samples
from fraud_pipeline.stream_output import CsvSink,OUTPUT_COLUMNS
from fraud_pipeline.streaming import Config,run_pipeline,pace_until,Control,main
from fraud_pipeline.validation import RawRecord,read_csv
from fraud_pipeline.inference import ScoreInvariantError
from test_features import valid,blank


def write_csv(path,records,header=None):
    header=list(valid()) if header is None else header
    with path.open('w',newline='') as handle:
        writer=csv.writer(handle);writer.writerow(header)
        for record in records:writer.writerow([record[n] for n in header] if isinstance(record,dict) else record)


@pytest.fixture
def config(tmp_path):
    source=tmp_path/'input.csv';write_csv(source,[valid(session_id='synthetic-1'),valid(session_id='synthetic-2')])
    return Config(source,ROOT/'artifacts',tmp_path/'outputs',queue_capacity=1,expected_record_count=2)


class FakeArtifact:
    def __init__(self):self.calls=0;self.inference=np.array([.25]);self.manifest={'release_id':'synthetic','model':{},'components':{}}
    def score_outcome(self,outcome):
        assert outcome.eligible;self.calls+=1;return .375


def execute(config,**kwargs):return run_pipeline(config,stderr=io.StringIO(),**kwargs)


def csv_rows(result):
    with (result.run_dir/'scores.csv').open(newline='') as handle:return list(csv.DictReader(handle))


def assert_counts(summary):
    c=summary['counters'];assert c['scored']==c['clean']+c['recovered'];assert c['finalized']==c['scored']+c['failed']
    assert c['received_not_accepted']==c['received']-c['accepted'];assert c['unfinalized']==c['accepted']-c['finalized']
    assert all(summary['invariants'].values())


def test_t09_real_classifier_row_flushed_before_producer_eof(config):
    gate=threading.Event();written=threading.Event();producer_eof=threading.Event();calls=[];result=[]
    def source(path):
        rows=read_csv(path);yield next(rows)
        if not gate.wait(5):raise RuntimeError('Controlled test gate timed out')
        yield next(rows);producer_eof.set()
    class Sink(CsvSink):
        def emit(self,outcome,score):super().emit(outcome,score);written.set()
    def loader(path):calls.append(path);return load_artifact(path)
    def forbidden(*a,**kw):raise AssertionError('Fitting is forbidden')
    with patch.object(ModelPreprocessor,'fit',forbidden),patch.object(LogisticRegression,'fit',forbidden):
        runner=threading.Thread(target=lambda:result.append(execute(config,source_factory=source,sink_factory=Sink,loader=loader)))
        runner.start()
        try:
            assert written.wait(4),'No terminal score before the gated EOF'
            assert not producer_eof.is_set()
            path=next(config.output_root.glob('*/scores.csv'))
            with path.open(newline='') as handle:early=list(csv.DictReader(handle))
            assert len(early)==1 and early[0]['record_index']=='1' and 0<=float(early[0]['risk_score'])<=1
        finally:gate.set();runner.join(8)
        assert not runner.is_alive()
    final=result[0];assert final.exit_code==0 and len(calls)==1
    assert [r['session_id'] for r in csv_rows(final)]==['synthetic-1','synthetic-2']
    assert list(csv_rows(final)[0])==list(OUTPUT_COLUMNS)
    assert final.summary['completion']['eof'] and final.summary['latency']['inference']['count']==2
    assert_counts(final.summary)


def test_expected_missing_recovery_failures_identity_and_output(config):
    rows=[valid(session_id='a'),valid(session_id='b',event_ts=''),valid(session_id='c',sensor_payload='{"accel":'),
        valid(session_id='d',handshake_ms='N/A'),valid(session_id='e',retry_count='-'),blank(session_id='reserved'),
        valid(session_id='reserved'),valid(session_id=''),blank(session_id='unknown',sensor_payload='{"future":{}}',connection_type='unknown'),['wrong-width']]
    write_csv(config.input_path,rows);artifact=FakeArtifact()
    result=execute(replace(config,expected_record_count=10),loader=lambda _:artifact)
    assert result.exit_code==3 and artifact.calls==5
    output=csv_rows(result)
    assert [r['status'] for r in output]==['clean']+['recovered']*4+['failed']*5
    assert output[-1]['session_id']=='' and output[-1]['risk_score']==''
    assert 'duplicate_identity' in json.loads(output[6]['issue_codes'])
    assert output[5]['risk_score']=='' and output[6]['session_id']=='reserved'
    for row in output:assert isinstance(json.loads(row['issue_codes']),list)
    c=result.summary['counters'];assert (c['received'],c['accepted'],c['scores_computed'],c['scored'],c['failed'],c['finalized'])==(10,10,5,5,5,10)
    assert_counts(result.summary)


@pytest.mark.parametrize('field,value',[('queue_capacity',0),('queue_capacity',-1),('queue_capacity',True),('queue_capacity',1.5),
    ('replay_rate',0),('replay_rate',-1),('replay_rate',float('nan')),('replay_rate',float('inf')),('replay_rate',True),
    ('metric_sample_capacity',0),('expected_record_count',-1)])
def test_invalid_config_before_load_or_acceptance(config,field,value):
    with patch('fraud_pipeline.streaming.load_artifact',side_effect=AssertionError('Must not load')) as spy:
        result=execute(replace(config,**{field:value}))
        assert result.exit_code==2 and result.summary['counters']['accepted']==0;spy.assert_not_called()
    assert not config.output_root.exists()


def test_missing_input_and_invalid_cli_usage(config,capsys):
    assert execute(replace(config,input_path=config.input_path.parent/'missing.csv')).exit_code==2
    assert main(['--unrecognized'])==2
    assert json.loads(capsys.readouterr().err)['event']=='configuration_rejected'


def test_bad_header_and_artifact_reject_before_owned_output(config):
    write_csv(config.input_path,[],header=['bad'])
    result=execute(config,loader=lambda _:pytest.fail('Header must precede model load'))
    assert result.exit_code==1 and result.run_dir is None
    write_csv(config.input_path,[valid()]);result=execute(replace(config,model_dir=config.input_path.parent/'missing-model'))
    assert result.exit_code==1 and result.summary['counters']['received']==0 and result.run_dir is None


def test_collision_protected_paths_and_unique_restarts(config):
    first=execute(config,loader=lambda _:FakeArtifact());second=execute(config,loader=lambda _:FakeArtifact())
    assert first.run_dir!=second.run_dir
    original=(first.run_dir/'scores.csv').read_bytes()
    assert execute(replace(config,run_dir=first.run_dir),loader=lambda _:FakeArtifact()).exit_code==2
    assert (first.run_dir/'scores.csv').read_bytes()==original
    assert execute(replace(config,run_dir=config.model_dir/'new-output')).exit_code==2
    assert execute(replace(config,run_dir=config.input_path)).exit_code==2


def test_bounded_backpressure_and_fifo_without_loss(config):
    write_csv(config.input_path,[valid(session_id=f'synthetic-{i}') for i in range(6)])
    entered=threading.Event();release=threading.Event();result=[]
    class Slow(FakeArtifact):
        def score_outcome(self,outcome):
            if self.calls==0:
                entered.set();assert release.wait(4)
            return super().score_outcome(outcome)
    artifact=Slow();runner=threading.Thread(target=lambda:result.append(execute(replace(config,expected_record_count=6),loader=lambda _:artifact)))
    runner.start()
    try:
        assert entered.wait(2);time.sleep(.12)
    finally:release.set();runner.join(6)
    assert not runner.is_alive();value=result[0];assert value.exit_code==0
    assert [int(r['record_index']) for r in csv_rows(value)]==list(range(1,7))
    assert value.summary['queue']['peak']==1 and value.summary['queue']['producer_blocked_seconds']>.05
    assert value.summary['queue']['pending']==0;assert_counts(value.summary)


def test_fatal_model_and_sink_failure_keep_distinct_counters(config):
    class Broken(FakeArtifact):
        def score_outcome(self,outcome):raise ScoreInvariantError('Synthetic model root')
    failure=execute(config,loader=lambda _:Broken())
    assert failure.exit_code==1 and failure.summary['root_error']['phase']=='inference'
    assert failure.summary['counters']['failed']==0 and failure.summary['counters']['unfinalized']>0
    class BrokenSink(CsvSink):
        def emit(self,outcome,score):raise OSError('Synthetic sink root')
        def close(self):super().close();raise RuntimeError('Secondary cleanup failure')
    failure=execute(config,loader=lambda _:FakeArtifact(),sink_factory=BrokenSink)
    assert failure.exit_code==1 and failure.summary['root_error']=={'phase':'output','error_type':'OSError'}
    c=failure.summary['counters'];assert c['scores_computed']==1 and c['scored']==c['failed']==c['finalized']==0
    assert_counts(failure.summary)


def test_producer_error_before_eof_is_not_counter_equality_success(config):
    def broken(path):
        if False:yield
        raise OSError('Synthetic read failure')
    result=execute(config,source_factory=broken,loader=lambda _:FakeArtifact())
    assert result.exit_code==1 and not result.summary['completion']['eof']
    assert result.summary['counters']['accepted']==result.summary['counters']['finalized']==0


def test_graceful_stop_drains_and_accounts_read_but_not_accepted(config):
    stop=threading.Event();gate=threading.Event();entered=threading.Event();result=[]
    write_csv(config.input_path,[valid(session_id=f'synthetic-{i}') for i in range(12)])
    class Slow(FakeArtifact):
        def score_outcome(self,outcome):
            if self.calls==0:entered.set();assert gate.wait(5)
            return super().score_outcome(outcome)
    runner=threading.Thread(target=lambda:result.append(execute(replace(config,expected_record_count=12),loader=lambda _:Slow(),stop_requested=stop.is_set)))
    runner.start()
    try:
        assert entered.wait(2);time.sleep(.12);stop.set();time.sleep(.12)
    finally:gate.set();runner.join(8)
    assert not runner.is_alive();value=result[0]
    assert value.exit_code==130 and not value.summary['completion']['eof']
    c=value.summary['counters'];assert c['received_not_accepted']>=1 and c['accepted']==c['finalized'] and c['unfinalized']==0
    assert_counts(value.summary)


def test_stop_before_ingestion_and_expected_count_mismatch(config):
    value=execute(config,loader=lambda _:FakeArtifact(),stop_requested=lambda:True)
    assert value.exit_code==130 and value.summary['counters']['received']==0
    value=execute(replace(config,expected_record_count=3),loader=lambda _:FakeArtifact())
    assert value.exit_code==1 and value.summary['completion']['eof'] and not value.summary['completion']['expected_record_count_matches']


def test_pacing_no_catchup_after_slow_score_queue_block(config):
    received=[];write_csv(config.input_path,[valid(session_id=f'pacing-{i}') for i in range(5)])
    def source(path):
        for row in read_csv(path):received.append(time.perf_counter());yield row
    class Slow(FakeArtifact):
        def score_outcome(self,outcome):time.sleep(.08);return super().score_outcome(outcome)
    value=execute(replace(config,replay_rate=50,expected_record_count=5),loader=lambda _:Slow(),source_factory=source)
    assert value.exit_code==0
    assert all(b-a>=.016 for a,b in zip(received,received[1:]))
    assert value.summary['producer']['pacing_seconds']>=.06


def test_queue_transition_timestamps_and_metrics_reservoir():
    metrics=Metrics(4);pending=ObservedQueue(1,metrics);item=Envelope(RawRecord(1,None),time.perf_counter())
    pending.put(item);received=pending.get()
    assert received is item and item.received<=item.enqueued<=item.dequeued
    assert metrics.snapshot()['counters']['accepted']==1 and metrics.snapshot()['queue']['peak']==1
    samples=Samples(4)
    for x in [1.,2.,3.,4.]:samples.add(x)
    result=samples.summary();assert result['mean']==2.5 and result['p50']==2.5 and result['p95']==pytest.approx(3.85)
    samples.add(5);assert samples.summary()['sample_count']==4 and samples.summary()['percentiles']=='uniform_reservoir_approximation'
    assert samples.summary()['mean']==3 and samples.summary()['min']==1 and samples.summary()['max']==5


def test_summary_write_failure_is_fatal_without_masking_root(config):
    with patch('fraud_pipeline.streaming.write_summary',side_effect=OSError('Synthetic filesystem failure')):
        value=execute(config,loader=lambda _:FakeArtifact())
    assert value.exit_code==1 and value.summary['root_error']['phase']=='summary'
    assert not value.summary['completion']['complete']


def test_startup_sink_failure_has_owned_best_effort_summary(config):
    def broken(path):raise OSError('Synthetic header sink failure')
    value=execute(config,loader=lambda _:FakeArtifact(),sink_factory=broken)
    assert value.exit_code==1 and value.summary['counters']['accepted']==0
    stored=json.loads((value.run_dir/'summary.json').read_text())
    assert stored['summary_available'] and stored['root_error']['error_type']=='OSError'


@pytest.mark.parametrize('score',[float('nan'),float('inf'),-.1,1.01,1,True])
def test_invalid_score_is_fatal_not_a_failed_record(config,score):
    class Invalid(FakeArtifact):
        def score_outcome(self,outcome):return score
    value=execute(config,loader=lambda _:Invalid())
    assert value.exit_code==1 and value.summary['root_error']['error_type']=='ScoreInvariantError'
    assert value.summary['counters']['scores_computed']==value.summary['counters']['failed']==0


def test_learned_state_mutation_is_detected_without_model_specific_logic(config):
    class Mutating(FakeArtifact):
        def score_outcome(self,outcome):self.inference[0]+=1;return super().score_outcome(outcome)
    value=execute(config,loader=lambda _:Mutating())
    assert value.exit_code==1 and value.summary['root_error']['phase']=='fitted_state'
    assert not value.summary['artifact']['fitted_state_unchanged']


def test_structured_logs_and_header_only_eof(config):
    write_csv(config.input_path,[]);logs=io.StringIO()
    value=run_pipeline(replace(config,expected_record_count=0),loader=lambda _:FakeArtifact(),stderr=logs)
    assert value.exit_code==0 and value.summary['completion']['eof']
    events=[json.loads(line) for line in logs.getvalue().splitlines()]
    assert events[0]['event']=='startup' and events[-1]['event']=='completion'
    assert 'shutdown' in [e['event'] for e in events]
    assert all('timestamp_utc' in e for e in events)
    assert 'sensor_payload' not in logs.getvalue() and csv_rows(value)==[]
