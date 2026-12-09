"""A14 deterministic lifecycle regressions; no private data or classifier fitting."""
from dataclasses import replace
import json
import queue
import threading
from unittest.mock import patch

from fraud_pipeline import streaming
from fraud_pipeline.stream_metrics import ObservedQueue
from test_streaming import FakeArtifact, execute, write_csv, csv_rows, assert_counts
from test_features import valid
from fraud_pipeline.streaming import Config
from fraud_pipeline.artifacts import ROOT
import pytest


@pytest.mark.parametrize('ending',['eof','graceful','fatal'])
def test_last_enqueue_after_empty_before_done_is_drained(tmp_path,ending):
    """Force the exact Empty -> last put -> done -> consumer resumes interleaving."""
    source_path=tmp_path/'input.csv'
    write_csv(source_path,[valid(session_id='synthetic-final')])
    config=Config(source_path,ROOT/'artifacts',tmp_path/'outputs',queue_capacity=1,expected_record_count=1)
    empty_observed=threading.Event();controls=[];interleaving=[]
    original_control=streaming.Control

    class CapturedControl(original_control):
        def __init__(self,metrics):super().__init__(metrics);controls.append(self)

    class GatedQueue(ObservedQueue):
        def _put(self,item):
            super()._put(item)
            # Set stop/abort BEFORE the producer begins its next iteration.
            # Doing so after generator yield would require next(), reaching EOF.
            if ending=='graceful':controls[0].graceful.set()
            elif ending=='fatal':controls[0].fail('synthetic_root',RuntimeError('Synthetic producer abort'))

        def get(self,block=True,timeout=None):
            if not empty_observed.is_set():
                try:super().get(block=False)
                except queue.Empty:
                    interleaving.append('empty');empty_observed.set()
                    assert controls[0].producer_done.wait(4),'Producer did not finish the gated final put'
                    interleaving.append('done');raise
                raise AssertionError('Producer escaped synchronization gate')
            return super().get(block,timeout)

    def source(path):
        from fraud_pipeline.validation import read_csv
        assert empty_observed.wait(4),'Consumer did not reach Empty gate'
        try:yield next(read_csv(path))
        finally:interleaving.append('last_put')

    result=[]
    with patch.object(streaming,'Control',CapturedControl),patch.object(streaming,'ObservedQueue',GatedQueue):
        runner=threading.Thread(target=lambda:result.append(execute(config,source_factory=source,loader=lambda _:FakeArtifact())))
        runner.start();runner.join(8)
        assert not runner.is_alive(),'Replay threads failed to terminate'
    observed=result[0]
    print(json.dumps({'exit_code':observed.exit_code,'counters':observed.summary['counters'],
        'queue':observed.summary['queue'],'completion':observed.summary['completion'],
        'root_error':observed.summary['root_error']},sort_keys=True))
    assert interleaving==['empty','last_put','done']
    assert observed.exit_code=={'eof':0,'graceful':130,'fatal':1}[ending],observed.summary
    assert observed.summary['counters']['accepted']==1
    assert observed.summary['queue']['pending']==0
    if ending=='fatal':
        assert observed.summary['counters']['unfinalized']==1
        assert observed.summary['root_error']['phase']=='synthetic_root'
        assert csv_rows(observed)==[]
    else:
        assert observed.summary['counters']['finalized']==1 and observed.summary['counters']['unfinalized']==0
        assert [r['session_id'] for r in csv_rows(observed)]==['synthetic-final']
    assert observed.summary['completion']['eof']==(ending=='eof')
    assert not any(t.name in ('inference-worker','csv-producer') for t in threading.enumerate())
    assert_counts(observed.summary)


@pytest.mark.parametrize('field,value',[('record_index','2'),('session_id','fabricated'),('status','recovered'),
    ('issue_codes','["fabricated"]'),('risk_score','0.123432232')])
def test_independent_reference_rejects_corrupted_output(tmp_path,field,value):
    from verification.replay_reference import reconcile
    source=tmp_path/'input.csv';write_csv(source,[valid(session_id='synthetic-reference')])
    config=Config(source,ROOT/'artifacts',tmp_path/'outputs',expected_record_count=1)
    result=execute(config)
    assert result.exit_code==0
    assert reconcile(source,config.model_dir,result.run_dir)['status']=='PASS'
    path=result.run_dir/'scores.csv';rows=csv_rows(result);rows[0][field]=value
    import csv
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with pytest.raises(AssertionError):reconcile(source,config.model_dir,result.run_dir)
