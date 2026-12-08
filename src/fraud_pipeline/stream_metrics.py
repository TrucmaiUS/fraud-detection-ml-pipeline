"""Monotonic streaming observations; queue transitions share the Queue mutex."""
from collections import Counter
from dataclasses import dataclass
import math
import queue
import random
import threading
import time


class Samples:
    """Exact totals/extrema, bounded uniform reservoir for percentile observations."""
    def __init__(self,capacity):
        self.capacity=capacity;self.count=0;self.total=0.;self.minimum=None;self.maximum=None
        self.values=[];self.random=random.Random(42)

    def add(self,value):
        if not math.isfinite(value) or value<0:raise RuntimeError('Invalid monotonic timing observation')
        self.count+=1;self.total+=value
        self.minimum=value if self.minimum is None else min(value,self.minimum)
        self.maximum=value if self.maximum is None else max(value,self.maximum)
        if len(self.values)<self.capacity:self.values.append(value)
        else:
            index=self.random.randrange(self.count)
            if index<self.capacity:self.values[index]=value

    def summary(self):
        values=sorted(self.values)
        def percentile(q):
            if not values:return None
            position=(len(values)-1)*q;lower=math.floor(position);upper=math.ceil(position)
            return values[lower]+(values[upper]-values[lower])*(position-lower)
        return {'count':self.count,'mean':self.total/self.count if self.count else None,'min':self.minimum,'max':self.maximum,
            'p50':percentile(.5),'p95':percentile(.95),'sample_count':len(values),
            'percentiles':'exact' if self.count<=self.capacity else 'uniform_reservoir_approximation','units':'seconds'}


class Metrics:
    def __init__(self,sample_capacity=1024):
        self.lock=threading.RLock()
        self.counts=Counter({k:0 for k in ['received','accepted','scores_computed','scored','clean','recovered','failed','finalized']})
        self.issues=Counter();self.system_failures=Counter();self.pending=0;self.peak=0
        self.producer_blocked_seconds=0.;self.producer_full_observations=0;self.input_io_seconds=0.;self.pacing_seconds=0.
        self.samples={k:Samples(sample_capacity) for k in ['inference','worker_scored','worker_failed','queue_wait','end_to_end_scored','end_to_end_failed']}
        self.sample_capacity=sample_capacity

    def count(self,name):
        with self.lock:self.counts[name]+=1

    def snapshot(self):
        with self.lock:
            counters=dict(self.counts)
            counters.update(received_not_accepted=counters['received']-counters['accepted'],unfinalized=counters['accepted']-counters['finalized'])
            return {'counters':counters,'issue_counts':dict(sorted(self.issues.items())),'system_failure_counts':dict(self.system_failures),
                'latency':{k:v.summary() for k,v in self.samples.items()},
                'queue':{'pending':self.pending,'peak':self.peak,'producer_full_observations':self.producer_full_observations,
                    'producer_blocked_seconds':self.producer_blocked_seconds},
                'producer':{'input_io_seconds':self.input_io_seconds,'pacing_seconds':self.pacing_seconds},
                'metrics_storage':{'reservoir_capacity_per_series':self.sample_capacity,'series':len(self.samples),
                    'retained_samples':sum(len(s.values) for s in self.samples.values()),'sampling_seed':42,
                    'memory':'O(series * reservoir capacity); identity tracking is separately O(unique session IDs)',
                    'percentile_limit':'Linear sample quantiles; approximate beyond reservoir capacity, no fixed rank-error bound'}}


@dataclass
class Envelope:
    raw: object
    received: float
    enqueued: float | None=None
    dequeued: float | None=None


class ObservedQueue(queue.Queue):
    """Queue's own hooks run under its mutex, before consumers/producers can race.

    Queue control/waiting remain the standard implementation. Hooks update only
    timestamps/accounting. No correctness decision uses qsize()/full() snapshots.
    """
    def __init__(self,capacity,metrics):super().__init__(maxsize=capacity);self.metrics=metrics

    def _put(self,item):
        super()._put(item);item.enqueued=time.perf_counter()
        with self.metrics.lock:
            self.metrics.counts['accepted']+=1;self.metrics.pending+=1
            self.metrics.peak=max(self.metrics.peak,self.metrics.pending)

    def _get(self):
        item=super()._get();item.dequeued=time.perf_counter()
        with self.metrics.lock:
            self.metrics.pending-=1;self.metrics.samples['queue_wait'].add(item.dequeued-item.enqueued)
        return item
