"""Presentation-only risk bands and bounded observation of the original CSV ledger.

No inference imports or writes to primary outputs. Bands are illustrative display
ranges, not validated decision thresholds or calibrated fraud probabilities.
"""
from collections import Counter, deque
import csv
import errno
from dataclasses import dataclass
import io
import math
import time

BANDS = ('LOW', 'MEDIUM', 'ELEVATED', 'HIGH')
ROLES = dict(zip(BANDS, ('good', 'warn', 'orange', 'bad')))
RANGES = dict(zip(BANDS, ('[0,20)', '[20,50)', '[50,80]', '(80,100]')))
FIELDS = ('record_index', 'session_id', 'risk_score', 'status', 'issue_codes')
CHUNK = 65536


def raw_score(value):
    if value is None or value == '':
        return None
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError('Presentation requires a finite genuine score in [0,1].')
    return number


def level(value):
    value = raw_score(value)
    if value is None:
        return 'N/A'
    return 'LOW' if value < .2 else 'MEDIUM' if value < .5 else 'ELEVATED' if value <= .8 else 'HIGH'


def role(value):
    return ROLES.get(level(value), 'muted')


def score(value, digits=2):
    """Scale only for display. Preserve positive/sub-100 endpoints when rounded."""
    value = raw_score(value)
    if value is None:
        return 'N/A'
    scaled = value * 100
    unit = 10 ** -digits
    if 0 < scaled < unit:
        return '<' + f'{unit:.{digits}f}'
    rendered = f'{scaled:.{digits}f}'
    if value < 1 and rendered == f'{100:.{digits}f}':
        return '>' + f'{100-unit:.{digits}f}'
    return rendered


def decimal(value, digits=12):
    """Fixed notation for diagnostic deltas; never conceal tiny positive errors."""
    if 0 < abs(value) < 10 ** -digits:
        return ('-' if value < 0 else '') + '<' + f'{10**-digits:.{digits}f}'
    return f'{value:.{digits}f}'


@dataclass(frozen=True)
class RiskRecord:
    index: int
    session_id: str
    score: float
    status: str


class RiskSummary:
    """Four counters, running max, five top and three recent high-risk rows."""
    def __init__(self):
        self.counts = Counter(dict.fromkeys(BANDS, 0))
        self.scored = self.rows = 0
        self.maximum = None
        self.top = []
        self.recent = deque(maxlen=3)

    @property
    def high(self):
        return self.counts['HIGH']

    @property
    def high_rate(self):
        return self.high/self.scored if self.scored else None

    def add(self, value, index, session_id='', status='clean'):
        if index != self.rows+1:
            raise ValueError('Risk ledger order or coverage mismatch.')
        value = raw_score(value)
        if status not in ('clean', 'recovered', 'failed') or (value is not None) != (status != 'failed'):
            raise ValueError('Risk ledger score and processing status disagree.')
        self.rows += 1
        if value is None:
            return
        self.scored += 1
        band = level(value)
        self.counts[band] += 1
        self.maximum = value if self.maximum is None else max(value, self.maximum)
        if band == 'HIGH':
            # IDs are display-only, bounded, sanitized and never account identities.
            identity = ''.join(c if c.isprintable() and c != '\x1b' else '?' for c in session_id)
            if len(identity) > 128:
                identity = identity[:125]+'...'
            item = RiskRecord(index, identity, value, status)
            self.recent.append(item)
            self.top = sorted([*self.top, item], key=lambda r: (-r.score, r.index))[:5]

    def reconcile(self, counters):
        if (self.scored != counters['scored'] or self.rows != counters['finalized']
                or sum(self.counts.values()) != self.scored
                or self.scored != counters['clean']+counters['recovered']):
            raise ValueError('Risk counts do not reconcile with the primary summary.')


class ScoreTail:
    """Single forward pass, bounded chunks/records; handles quoted multiline IDs.

    A complete CSV physical-line sequence has even quote parity (escaped quotes
    occur in pairs). Only complete records are decoded and passed to csv.reader.
    No incomplete record contributes a score. A partial tail is retried next poll.
    """
    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.partial = b''
        self.record = b''
        self.header = False
        self.bytes_read = 0

    def read(self, summary):
        deadline = time.monotonic()+1
        while True:
            try:
                with self.path.open('rb') as handle:
                    handle.seek(self.offset)
                    chunk = handle.read(CHUNK)
                break
            except FileNotFoundError:
                return False
            except OSError as failure:
                if failure.errno not in (errno.EAGAIN,errno.ENODATA) or time.monotonic()>=deadline:
                    raise
                time.sleep(.02)  # observer only; offsets advance after a successful read
        self.offset += len(chunk)
        self.bytes_read += len(chunk)
        pieces = (self.partial+chunk).split(b'\n')
        self.partial = pieces.pop()
        for line in pieces:
            self.record += line+b'\n'
            if len(self.record) > CHUNK:
                raise ValueError('Risk ledger record exceeds the presentation read limit.')
            if self.record.count(b'"') % 2:
                continue
            parsed = list(csv.reader(io.StringIO(self.record.decode('utf-8'), newline=''), strict=True))
            self.record = b''
            if len(parsed) != 1:
                raise ValueError('Risk ledger has an invalid record.')
            fields = parsed[0]
            if not self.header:
                if tuple(fields) != FIELDS:
                    raise ValueError('Risk ledger header differs from the original contract.')
                self.header = True
            else:
                if len(fields) != len(FIELDS):
                    raise ValueError('Risk ledger has an invalid field count.')
                summary.add(fields[2], int(fields[0]), fields[1], fields[3])
        if len(self.partial)+len(self.record) > CHUNK:
            raise ValueError('Risk ledger record exceeds the presentation read limit.')
        return bool(chunk)

    def drain(self, summary, final=False):
        for _ in range(256):
            if not self.read(summary):
                break
        else:
            raise ValueError('Risk ledger exceeds bounded catch-up capacity.')
        if final and (self.partial or self.record):
            raise ValueError('Risk ledger ends in a partial record.')
