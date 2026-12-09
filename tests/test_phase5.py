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


def test_last_enqueue_after_empty_before_done_is_drained(tmp_path):
    """Force the exact Empty -> last put -> done -> consumer resumes interleaving."""
    source_path=tmp_path/'input.csv'
    write_csv(source_path,[valid(session_id='synthetic-final')])
    config=Config(source_path,ROOT/'artifacts',tmp_path/'outputs',queue_capacity=1,expected_record_count=1)
    empty_observed=threading.Event();controls=[];interleaving=[]
    original_control=streaming.Control

    class CapturedControl(original_control):
        def __init__(self,metrics):super().__init__(metrics);controls.append(self)

    class GatedQueue(ObservedQueue):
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
        yield next(read_csv(path))
        interleaving.append('last_put')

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
    assert observed.exit_code==0,observed.summary
    assert observed.summary['counters']['accepted']==observed.summary['counters']['finalized']==1
    assert observed.summary['queue']['pending']==0 and observed.summary['counters']['unfinalized']==0
    assert observed.summary['completion']['eof']
    assert [r['session_id'] for r in csv_rows(observed)]==['synthetic-final']
    assert not any(t.name in ('inference-worker','csv-producer') for t in threading.enumerate())
    assert_counts(observed.summary)
