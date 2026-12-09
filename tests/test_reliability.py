"""Deterministic Phase 5 fault/drain tests; no private data or classifier fits."""
from dataclasses import replace
import io
import json
import threading
from unittest.mock import patch
import pytest
from fraud_pipeline import streaming
from fraud_pipeline.stream_output import CsvSink
from fraud_pipeline.stream_metrics import ObservedQueue
from fraud_pipeline.validation import read_csv
from test_streaming import FakeArtifact,execute,write_csv,assert_counts,config
from test_features import valid


@pytest.mark.parametrize('capacity',[1,2,64])
def test_saturation_drains_without_loss_or_thread_leak(config,capacity):
    entered=threading.Event();saturated=threading.Event();release=threading.Event();observed=[]
    n=capacity+5;write_csv(config.input_path,[valid(session_id=f'synthetic-{i}') for i in range(n)])
    class Queue(ObservedQueue):
        def put(self,item,block=True,timeout=None):
            if self.full():saturated.set()
            return super().put(item,block,timeout)
    class Slow(FakeArtifact):
        def score_outcome(self,o):
            if not self.calls:entered.set();assert release.wait(4)
            return super().score_outcome(o)
    with patch.object(streaming,'ObservedQueue',Queue):
        runner=threading.Thread(target=lambda:observed.append(execute(replace(config,queue_capacity=capacity,expected_record_count=n),loader=lambda _:Slow())))
        runner.start()
        try:assert entered.wait(3) and saturated.wait(3)
        finally:release.set();runner.join(6)
    assert not runner.is_alive();result=observed[0]
    assert result.exit_code==0 and result.summary['queue']['peak']==capacity and result.summary['queue']['pending']==0
    assert result.summary['counters']['scored']==n;assert_counts(result.summary)
    assert not any(t.name in ('csv-producer','inference-worker') for t in threading.enumerate())


@pytest.mark.parametrize('stage',['write','flush','close'])
def test_sink_fault_boundaries_have_explicit_accounting(config,stage):
    class Sink(CsvSink):
        def emit(self,o,score):
            if stage=='write':raise OSError('Synthetic write failure')
            if stage=='flush':
                self.writer.writerow([o.record_index,o.session_id,score,o.quality,'[]'])
                raise OSError('Synthetic flush failure')
            super().emit(o,score)
        def close(self):
            super().close()
            if stage=='close':raise OSError('Synthetic close failure')
    result=execute(config,loader=lambda _:FakeArtifact(),sink_factory=Sink)
    assert result.exit_code==1 and result.summary['root_error']['phase']==('output_close' if stage=='close' else 'output')
    assert not result.summary['completion']['complete'];assert_counts(result.summary)
    if stage!='close':assert result.summary['counters']['scores_computed']==1 and result.summary['counters']['finalized']==0


@pytest.mark.parametrize('first',['input','inference'])
def test_concurrent_failure_first_root_survives_close_and_summary(config,first):
    controls=[];original=streaming.Control;scoring=threading.Event();first_recorded=threading.Event();observed=[]
    class Control(original):
        def __init__(self,m):super().__init__(m);controls.append(self)
        def fail(self,phase,error):
            super().fail(phase,error)
            if phase==first:first_recorded.set()
    def source(path):
        yield next(read_csv(path));assert scoring.wait(3)
        if first!='input':assert first_recorded.wait(3)
        raise OSError('Synthetic input root')
    class Model(FakeArtifact):
        def score_outcome(self,o):
            scoring.set()
            if first!='inference':assert first_recorded.wait(3)
            raise RuntimeError('Synthetic inference root')
    class Sink(CsvSink):
        def close(self):super().close();raise OSError('Synthetic secondary close')
    with patch.object(streaming,'Control',Control),patch.object(streaming,'write_summary',side_effect=OSError('Synthetic secondary summary')):
        runner=threading.Thread(target=lambda:observed.append(execute(config,source_factory=source,loader=lambda _:Model(),sink_factory=Sink)))
        runner.start();runner.join(6)
    assert not runner.is_alive();result=observed[0]
    assert result.exit_code==1 and result.summary['root_error']['phase']==first
    assert not result.summary['summary_available'];assert_counts(result.summary)
    assert not any(t.name in ('csv-producer','inference-worker') for t in threading.enumerate())


def test_slow_producer_flushes_before_next_record_and_eof(config):
    written=threading.Event();observed=[]
    def source(path):
        iterator=iter(read_csv(path));yield next(iterator)
        assert written.wait(3)
        yield next(iterator)
    class Sink(CsvSink):
        def emit(self,o,score):super().emit(o,score);written.set()
    result=execute(config,source_factory=source,sink_factory=Sink,loader=lambda _:FakeArtifact())
    assert result.exit_code==0 and written.is_set();assert_counts(result.summary)


def test_input_close_and_logging_failures_are_fatal(config):
    class Source:
        def __iter__(self):return self
        def __next__(self):raise StopIteration
        def close(self):raise OSError('Synthetic input close')
    result=execute(replace(config,expected_record_count=0),source_factory=lambda _:Source(),loader=lambda _:FakeArtifact())
    assert result.exit_code==1 and result.summary['root_error']['phase']=='input_close'
    class Log(io.StringIO):
        def write(self,text):raise OSError('Synthetic stderr failure')
    result=streaming.run_pipeline(config,loader=lambda _:FakeArtifact(),stderr=Log())
    assert result.exit_code==1 and result.summary['root_error']['phase']=='logging'
