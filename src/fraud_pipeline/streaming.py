"""Incremental CSV replay with one producer, one inference worker and owned output."""
import argparse
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import queue
import signal
import sys
import threading
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from fraud_pipeline.artifacts import file_sha
from fraud_pipeline.release_artifacts import load_release,DEFAULT_MODEL_DIR
from fraud_pipeline.features import extract_record
from fraud_pipeline.inference import validate_scores
from fraud_pipeline.validation import IdentityPolicy,InputSystemError,process_record,read_csv,validate_header
from fraud_pipeline.stream_metrics import Envelope,Metrics,ObservedQueue
from fraud_pipeline.stream_output import ConfigError,CsvSink,JsonLogger,create_run,destination,utc_now,write_summary

POLL_SECONDS=.05


@dataclass(frozen=True)
class Config:
    input_path: Path=Path('data/stream_sessions.csv')
    model_dir: Path=Path(DEFAULT_MODEL_DIR)
    output_root: Path=Path('outputs')
    run_dir: Path | None=None
    queue_capacity: int=64
    replay_rate: float | None=None
    expected_record_count: int | None=None
    metric_sample_capacity: int=1024

    def validate(self):
        for name,value in [('queue_capacity',self.queue_capacity),('metric_sample_capacity',self.metric_sample_capacity)]:
            if type(value) is not int or value<=0:raise ConfigError(name,'Capacity must be a positive integer')
        if self.replay_rate is not None and (not isinstance(self.replay_rate,(int,float)) or isinstance(self.replay_rate,bool) or not math.isfinite(self.replay_rate) or self.replay_rate<=0):
            raise ConfigError('replay_rate','Replay rate must be positive and finite')
        if self.expected_record_count is not None and (type(self.expected_record_count) is not int or self.expected_record_count<0):
            raise ConfigError('expected_record_count','Expected count must be a nonnegative integer')
        if not Path(self.input_path).is_file():raise ConfigError('input_unavailable','Input CSV is not an available file')
        return destination(self.input_path,self.model_dir,self.output_root,self.run_dir)


@dataclass
class Result:
    exit_code: int
    run_dir: Path | None
    summary: dict


class Control:
    def __init__(self,metrics):
        self.producer_done=threading.Event();self.graceful=threading.Event();self.abort=threading.Event()
        self.lock=threading.Lock();self.root=None;self.root_exception=None;self.eof=False;self.metrics=metrics

    def fail(self,phase,error):
        with self.lock:
            if self.root is None:self.root={'phase':phase,'error_type':type(error).__name__};self.root_exception=error
            with self.metrics.lock:self.metrics.system_failures[phase]+=1
            self.abort.set()


class ExtractionTimer:
    """Observe the existing extractor in this worker thread without patching core code.

    The temporary Python profile callback records only extractor call/return.
    Its dispatch overhead is included in observed extraction time; this is
    instrumented runtime evidence, not an uninstrumented performance benchmark.
    """
    def __init__(self):self.start=None;self.seconds=0.
    def observe(self,frame,event,arg):
        if frame.f_code is extract_record.__code__:
            if event=='call':self.start=time.perf_counter()
            elif event=='return' and self.start is not None:self.seconds+=time.perf_counter()-self.start;self.start=None

    def process(self,processor,raw,identity):
        previous=sys.getprofile();sys.setprofile(self.observe)
        try:return processor(raw,identity)
        finally:sys.setprofile(previous)


def validate_input_header(path):
    with Path(path).open(encoding='utf-8',newline='') as handle:
        try:
            header=next(csv.reader(handle,strict=True),None)
            if header is None:raise InputSystemError('Empty input dataset')
            validate_header(header)
        except csv.Error as error:raise InputSystemError('Invalid CSV header boundary') from error


def pace_until(deadline,control):
    """Short cooperative waits; no debt/catch-up accumulated across queue blocking."""
    started=time.perf_counter()
    while not control.abort.is_set() and not control.graceful.is_set():
        remaining=deadline-time.perf_counter()
        if remaining<=0:break
        control.graceful.wait(min(POLL_SECONDS,remaining))
    return time.perf_counter()-started


def run_pipeline(config,*,loader=None,source_factory=None,sink_factory=None,processor=None,stderr=None,stop_requested=None):
    """Run a finite replay. Injectable I/O boundaries support independent tests only.

    Production CLI always uses the approved loader, read_csv, process_record and
    flushed CsvSink. There is no plugin registry or model-specific orchestration.
    """
    loader=load_release if loader is None else loader;source_factory=read_csv if source_factory is None else source_factory
    sink_factory=CsvSink if sink_factory is None else sink_factory;processor=process_record if processor is None else processor
    logger=JsonLogger(sys.stderr if stderr is None else stderr)
    metrics=Metrics(config.metric_sample_capacity if type(config.metric_sample_capacity) is int and config.metric_sample_capacity>0 else 1)
    control=Control(metrics);run_dir=None;sink=None;loaded=None;load_seconds=None;start_utc=utc_now();owned=False;load_calls=0

    def log(event,**values):
        try:logger.emit(event,**values)
        except BaseException as error:control.fail('logging',error)

    def request_stop():
        if not control.graceful.is_set():
            control.graceful.set();log('shutdown_requested',mode='graceful')

    try:
        run_dir=config.validate();validate_input_header(config.input_path)
        clock=time.perf_counter();load_calls+=1;loaded=loader(config.model_dir);load_seconds=time.perf_counter()-clock
        fitted_state=joblib.hash(loaded.inference)
        manifest_sha=file_sha(Path(config.model_dir)/'manifest.json')
        create_run(run_dir);owned=True;sink=sink_factory(run_dir/'scores.csv')
    except BaseException as error:
        phase='configuration' if isinstance(error,ConfigError) else 'startup'
        control.fail(phase,error);log('startup_rejected',category=phase,error_type=type(error).__name__,
            code=error.code if isinstance(error,ConfigError) else None,accepted=0)
        code=2 if isinstance(error,ConfigError) and not metrics.system_failures.get('logging') else 1
        summary={'version':'1.0.0','start_utc':start_utc,'end_utc':utc_now(),'exit_code':code,'completion':{'complete':False,'eof':False},
            'root_error':control.root,**metrics.snapshot(),'summary_available':False}
        # Only an exclusively created run may receive diagnostics. A collision
        # never gives this invocation ownership of an existing directory.
        if owned:
            try:summary['summary_available']=True;write_summary(run_dir,summary)
            except BaseException as secondary:
                summary['summary_available']=False;control.fail('summary',secondary);log('summary_write_failed',exit_code=code,root_error=control.root)
        return Result(code,run_dir if owned else None,summary)

    pending=ObservedQueue(config.queue_capacity,metrics)
    log('startup',run_id=run_dir.name,output_path=str(run_dir),artifact_release=loaded.manifest['release_id'],
        queue_capacity=config.queue_capacity,replay_rate=config.replay_rate)
    processing_start=time.perf_counter()

    def produce():
        iterator=None;phase='input';next_deadline=processing_start
        try:
            iterator=iter(source_factory(config.input_path))
            while not control.abort.is_set() and not control.graceful.is_set():
                if config.replay_rate is not None:
                    elapsed=pace_until(next_deadline,control)
                    with metrics.lock:metrics.pacing_seconds+=elapsed
                if control.abort.is_set() or control.graceful.is_set():break
                phase='input';clock=time.perf_counter()
                try:raw=next(iterator)
                except StopIteration:
                    control.eof=True;break
                finally:
                    with metrics.lock:metrics.input_io_seconds+=time.perf_counter()-clock
                received=time.perf_counter();metrics.count('received');item=Envelope(raw,received)
                phase='enqueue'
                while not control.abort.is_set() and not control.graceful.is_set():
                    # With one producer, a non-full snapshot cannot become full
                    # before this put. A full snapshot may become free: the
                    # resulting small lock/call overhead is an upper-bound error.
                    observed_full=pending.full();clock=time.perf_counter()
                    try:pending.put(item,timeout=POLL_SECONDS);accepted=True
                    except queue.Full:accepted=False;observed_full=True
                    finally:
                        if observed_full:
                            with metrics.lock:
                                metrics.producer_blocked_seconds+=time.perf_counter()-clock;metrics.producer_full_observations+=1
                    if accepted:break
                if item.enqueued is not None and config.replay_rate is not None:
                    next_deadline=time.perf_counter()+1/config.replay_rate
        except BaseException as error:control.fail(phase,error);log('fatal',**control.root)
        finally:
            if iterator is not None and hasattr(iterator,'close'):
                try:iterator.close()
                except BaseException as error:control.fail('input_close',error)
            control.producer_done.set()
            log('producer_finished',eof=control.eof,received=metrics.snapshot()['counters']['received'])

    def consume():
        identity=IdentityPolicy();last_progress=time.perf_counter();phase='dequeue'
        try:
            while not control.abort.is_set():
                phase='dequeue'
                try:item=pending.get(timeout=POLL_SECONDS)
                except queue.Empty:
                    if not control.producer_done.is_set():continue
                    # Empty predates the completion observation: the producer
                    # may have put its last item between them. Completion means
                    # no future puts, so only a NEW empty observation is final.
                    try:item=pending.get_nowait()
                    except queue.Empty:break
                if control.abort.is_set():break
                phase='validation';timer=ExtractionTimer();outcome=timer.process(processor,item.raw,identity)
                with metrics.lock:metrics.issues.update(outcome.issue_codes)
                score=None
                if outcome.eligible:
                    if outcome.quality not in ('clean','recovered'):raise RuntimeError('Eligible outcome has invalid terminal status')
                    phase='inference';clock=time.perf_counter();score=loaded.score_outcome(outcome)
                    validate_scores(np.asarray([score]),1)
                    elapsed=time.perf_counter()-clock+timer.seconds
                    with metrics.lock:metrics.counts['scores_computed']+=1;metrics.samples['inference'].add(elapsed)
                elif outcome.quality!='failed':raise RuntimeError('Ineligible outcome must be an explicit failed record')
                if control.abort.is_set():break
                phase='output';sink.emit(outcome,score);flushed=time.perf_counter()
                phase='accounting'
                with metrics.lock:
                    metrics.counts['finalized']+=1;metrics.counts[outcome.quality]+=1
                    if score is not None:metrics.counts['scored']+=1
                    kind='scored' if score is not None else 'failed'
                    metrics.samples['worker_'+kind].add(flushed-item.dequeued)
                    metrics.samples['end_to_end_'+kind].add(flushed-item.received)
                    finalized=metrics.counts['finalized']
                if outcome.issue_codes:log('record_recovered' if score is not None else 'record_failed',record_index=outcome.record_index,issue_codes=list(outcome.issue_codes))
                if finalized%100==0 or flushed-last_progress>=5:
                    log('progress',**metrics.snapshot()['counters']);last_progress=flushed
        except BaseException as error:control.fail(phase,error);log('fatal',**control.root)

    threads=[threading.Thread(target=consume,name='inference-worker'),threading.Thread(target=produce,name='csv-producer')]
    started=[]
    try:
        if stop_requested is not None and stop_requested():request_stop()
        for thread in threads:thread.start();started.append(thread)
    except BaseException as error:control.fail('thread_start',error)
    while any(thread.is_alive() for thread in started):
        try:
            if stop_requested is not None and stop_requested():request_stop()
            for thread in started:thread.join(timeout=POLL_SECONDS)
        except KeyboardInterrupt:request_stop()
        except BaseException as error:control.fail('coordinator',error)
    try:sink.close()
    except BaseException as error:control.fail('output_close',error)
    processing_seconds=time.perf_counter()-processing_start
    log('shutdown',mode='fatal' if control.abort.is_set() else 'graceful' if control.graceful.is_set() else 'normal',eof=control.eof)
    try:
        fitted_state_unchanged=joblib.hash(loaded.inference)==fitted_state
        if not fitted_state_unchanged:control.fail('fitted_state',RuntimeError('Serving mutated fitted state'))
    except BaseException as error:
        fitted_state_unchanged=False;control.fail('fitted_state',error)
    snapshot=metrics.snapshot();c=snapshot['counters']
    invariants={'scored_equals_clean_plus_recovered':c['scored']==c['clean']+c['recovered'],
        'finalized_equals_scored_plus_failed':c['finalized']==c['scored']+c['failed'],
        'received_not_accepted':c['received_not_accepted']==c['received']-c['accepted'],
        'unfinalized':c['unfinalized']==c['accepted']-c['finalized'],
        'monotone_accounting':0<=c['finalized']<=c['accepted']<=c['received'] and c['scored']<=c['scores_computed']<=c['accepted']}
    if not all(invariants.values()):control.fail('accounting',RuntimeError('Terminal accounting invariant failed'))
    expected_matches=None if config.expected_record_count is None else c['received']==config.expected_record_count
    if control.eof and expected_matches is False:control.fail('reconciliation',RuntimeError('Expected input count mismatch'))

    def classification():
        complete=control.eof and not control.abort.is_set() and c['received_not_accepted']==0 and c['unfinalized']==0 and expected_matches is not False
        if control.abort.is_set():return 1,False,'fatal'
        if not complete and control.graceful.is_set():return 130,False,'interrupted'
        if not complete:
            control.fail('completion',RuntimeError('EOF/terminal completion not established'));return 1,False,'fatal'
        return (3,True,'complete_with_failed_records') if c['failed'] else (0,True,'complete_all_scored')

    code,complete,status=classification()
    log('completion',exit_code=code,complete=complete,eof=control.eof,summary_write_pending=True,**c)
    code,complete,status=classification()
    summary={'version':'1.0.0','run_id':run_dir.name,'output_path':str(run_dir),'start_utc':start_utc,'end_utc':utc_now(),
        'configuration':{'input_path':str(config.input_path),'model_dir':str(config.model_dir),'queue_capacity':config.queue_capacity,
            'replay_rate':config.replay_rate,'expected_record_count':config.expected_record_count,'metric_sample_capacity':config.metric_sample_capacity},
        'artifact':{'release_id':loaded.manifest['release_id'],'load_calls':load_calls,'model':loaded.manifest['model'],
            'components':loaded.manifest['components'],'manifest_sha256':manifest_sha,'fitted_state_unchanged':fitted_state_unchanged},
        'exit_code':code,'status':status,'completion':{'complete':complete,'eof':control.eof,'producer_completed':control.producer_done.is_set(),
            'graceful_stop_requested':control.graceful.is_set(),'expected_record_count_matches':expected_matches},
        **metrics.snapshot(),'invariants':invariants,'root_error':control.root,
        'timing':{'model_startup_seconds':load_seconds,'total_processing_seconds':processing_seconds,
            'throughput_scored_per_second':c['scored']/processing_seconds if processing_seconds>0 else 0.,
            'inference_boundary':'Observed production extractor duration plus fitted score_outcome duration; validation/identity/sink excluded',
            'processing_boundary':'Immediately before replay/thread start through drain and output close; excludes model/startup and summary',
            'worker_boundary':'Queue dequeue through successful row flush, split scored/failed',
            'end_to_end_boundary':'Logical row parsed/received through successful flush; includes enqueue blocking; excludes pacing before read',
            'queue_boundary':'Successful insertion through dequeue, timestamps recorded under Queue mutex',
            'instrumentation':'Temporary worker-local Python extractor profiler adds dispatch overhead; blocked time includes small put/mutex overhead when a full snapshot becomes free'},
        'limits':['Cooperative cancellation cannot force-stop blocked native calls or external I/O',
            'Flush is not fsync, durability or exactly-once delivery; fatal output tail may be partial/uncertain',
            'Identity memory O(unique session IDs); queue memory depends on capacity and record sizes; quantile reservoirs are bounded',
            'Restart replays from beginning into a new directory; no checkpoint/resume or cross-run deduplication']}
    try:write_summary(run_dir,summary)
    except BaseException as error:
        control.fail('summary',error);summary.update(exit_code=1,status='fatal',root_error=control.root,summary_available=False)
        summary['completion']['complete']=False
        log('summary_write_failed',exit_code=1,root_error=control.root,summary_available=False)
        code=1
    return Result(code,run_dir,summary)


class Parser(argparse.ArgumentParser):
    def error(self,message):raise ConfigError('cli_usage','Invalid CLI usage; see --help')


def main(argv=None):
    parser=Parser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path('data/stream_sessions.csv'))
    parser.add_argument('--model-dir',type=Path,default=Path(DEFAULT_MODEL_DIR));parser.add_argument('--output-root',type=Path,default=Path('outputs'))
    parser.add_argument('--run-dir',type=Path);parser.add_argument('--queue-capacity',type=int,default=64)
    parser.add_argument('--replay-rate',type=float);parser.add_argument('--expected-record-count',type=int)
    parser.add_argument('--metric-sample-capacity',type=int,default=1024)
    try:args=parser.parse_args(argv)
    except ConfigError as error:JsonLogger(sys.stderr).emit('configuration_rejected',code=error.code);return 2
    observed_signal=None
    def interrupted(signum,frame):
        nonlocal observed_signal
        observed_signal=signum  # Handler performs no logging, locks or I/O.
    previous={sig:signal.signal(sig,interrupted) for sig in (signal.SIGINT,signal.SIGTERM)}
    try:
        with threadpool_limits(limits=1):
            return run_pipeline(Config(args.input,args.model_dir,args.output_root,args.run_dir,args.queue_capacity,
                args.replay_rate,args.expected_record_count,args.metric_sample_capacity),stop_requested=lambda:observed_signal is not None).exit_code
    finally:
        for sig,handler in previous.items():signal.signal(sig,handler)


if __name__=='__main__':raise SystemExit(main())
