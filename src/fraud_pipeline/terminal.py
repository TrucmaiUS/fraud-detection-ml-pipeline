"""Opt-in terminal observer for the unchanged CLI and verification entrypoints.

Only the standard library is imported here. Children write directly to files,
never to an observer-owned pipe. CSV rows and persisted summary remain primary.
"""
import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import json
import math
import ntpath
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys
import time
import uuid

from fraud_pipeline import terminal_view as view
from fraud_pipeline.terminal_risk import RiskSummary, ScoreTail, score as risk_score, level as risk_level, decimal

COUNTERS = ('received', 'accepted', 'scored', 'finalized', 'clean', 'recovered', 'failed', 'unfinalized')
MAX_READ = 65536
RECENT = 5


def safe(value, limit=140):
    """Keep data and filenames from becoming terminal control sequences."""
    return ''.join(c if c.isprintable() and c != '\x1b' else '?' for c in str(value))[:limit]


def explanation(code):
    if code == 'missing_identity':
        return 'Session ID is missing; no substitute ID is invented.'
    if code == 'duplicate_identity':
        return 'Later occurrence of an already reserved session ID.'
    if code == 'no_substantive_information':
        return 'No usable predictive information before imputation.'
    if code == 'record_width':
        return 'CSV record has the wrong number of fields.'
    if 'timestamp' in code or 'event_ts' in code:
        return 'Timestamp unavailable; derived time features use fitted missing handling.'
    if 'sensor_payload' in code:
        return 'Sensor payload cannot be used; missing values follow the fitted policy.'
    if 'handshake_ms' in code or 'retry_count' in code:
        return 'Invalid numeric input becomes missing under the fitted policy.'
    return 'Input issue reported by the authoritative validator.'


class Events:
    """Bounded incremental JSONL reader; raw bytes are always retained separately."""
    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.partial = b''

    def read(self):
        with self.path.open('rb') as handle:
            handle.seek(self.offset)
            chunk = handle.read(MAX_READ)
        self.offset += len(chunk)
        parts = (self.partial + chunk).split(b'\n')
        self.partial = parts.pop()
        if len(self.partial) > MAX_READ:
            raise ValueError('Diagnostic line exceeds observer limit; raw bytes retained')
        result = []
        for line in parts:
            try:
                value = json.loads(line)
            except (ValueError, UnicodeError):
                continue  # Tracebacks/non-JSON diagnostics remain in the raw file.
            if isinstance(value, dict) and isinstance(value.get('event'), str):
                result.append(value)
        return result, bool(chunk)


class State:
    def __init__(self, source, expected):
        self.source = source
        self.expected = expected
        self.release = 'pending artifact validation'
        self.stage = 'Starting original CLI / validating input and artifact'
        self.counters = None
        self.recent = deque(maxlen=RECENT)
        self.output = None
        self.last_snapshot = None
        self.error = None
        self.delivery = 'summary pending; finalized = written + flushed rows'
        self.host_output = None
        self.output_label = 'OUTPUT'
        self.summary_available = False
        self.persisted = False
        self.final_code = None
        self.observer_code = None
        self.presentation_error = None
        self.risk = RiskSummary()
        self.risk_error = None

    def consume(self, event):
        name = event['event']
        if name == 'startup':
            self.release = event['artifact_release']
            self.output = event['output_path']
            self.stage = 'Streaming inference'
        elif name == 'producer_finished':
            self.stage = 'Draining accepted records' if event['eof'] else 'Input stopped / draining'
        elif name in ('record_recovered', 'record_failed'):
            label = 'RECOVERED' if name == 'record_recovered' else 'REJECTED (failed)'
            codes = event['issue_codes']
            self.recent.append(f"row {event['record_index']} {label}: " + ', '.join(codes))
        elif name == 'shutdown_requested':
            self.stage = 'Interruption requested / draining accepted work'
        elif name == 'shutdown':
            self.stage = 'Closing output / verifying fitted state'
        elif name == 'completion':
            self.stage = 'Verifying persisted summary / child exit'
        elif name in ('fatal', 'startup_rejected', 'configuration_rejected', 'summary_write_failed'):
            self.error = name
            self.stage = 'Failure reported / awaiting child cleanup'
            self.recent.append(name + ': ' + safe(event.get('phase', event.get('category', ''))) + ' ' + safe(event.get('error_type', event.get('code', ''))))
        if all(k in event for k in COUNTERS):
            values = {k: event[k] for k in COUNTERS}
            if any(type(v) is not int or v < 0 for v in values.values()):
                raise ValueError('Invalid authoritative counters')
            self.counters = values
            self.last_snapshot = time.monotonic()


class Display:
    """Colored panels at <=4Hz; non-TTY output gets at most one update/5s."""
    def __init__(self, stream, mode='auto'):
        self.stream = stream
        size = shutil.get_terminal_size((80, 24))
        capable = (stream.isatty() and os.environ.get('TERM', '') not in ('', 'dumb')
                   and size.columns >= 80 and size.lines >= 22 and not os.environ.get('NO_COLOR'))
        self.live = capable and mode != 'plain'
        self.width = min(size.columns - 1, 110)
        self.height = size.lines
        self.theme = view.Theme(self.width, self.live)
        self.lines = 0
        self.last = -math.inf
        self.interval = .25 if self.live else 5.

    def write(self, value):
        # In the Linux serving container, a stalled terminal/redirected reader
        # must not strand the observer or defer signal forwarding indefinitely.
        try:
            descriptor = self.stream.fileno()
        except (AttributeError, OSError):
            self.stream.write(value)
            self.stream.flush()
            return
        previous = os.get_blocking(descriptor)
        deadline = time.monotonic() + 1
        pending = memoryview(value.encode(getattr(self.stream, 'encoding', None) or 'utf-8', errors='replace'))
        try:
            os.set_blocking(descriptor, False)
            while pending:
                remaining = deadline-time.monotonic()
                if remaining <= 0 or not select.select([], [descriptor], [], max(0, remaining))[1]:
                    raise TimeoutError('Terminal output stalled for 1s; diagnostics retained')
                try:
                    count = os.write(descriptor, pending)
                except BlockingIOError:
                    continue
                if count <= 0:
                    raise BrokenPipeError('Terminal disconnected')
                pending = pending[count:]
        finally:
            os.set_blocking(descriptor, previous)

    def update(self, state, elapsed, force=False):
        now = time.monotonic()
        if not force and now - self.last < self.interval:
            return
        self.last = now
        if self.live:
            lines = view.dashboard(state, elapsed, now, self.width, self.height)
            if len(lines) >= self.height:
                # Full final summaries use normal scrollback on short terminals.
                self.live = False
                self.theme.color = self.theme.unicode = False
                lines = view.dashboard(state, elapsed, now, self.width, self.height, color=False)
                self.write('\n'.join(lines)+'\n')
            else:
                self.paint(lines)
        else:
            c = state.counters
            progress, detail = view.progress(state, 40)
            progress = progress.replace('█', '#').replace('░', '-')
            self.write(f"[{view.duration(elapsed)}] {safe(state.stage)} | {progress} | {detail}\n")
            if c is not None:
                rate = c['finalized']/elapsed if elapsed > 0 else 0
                self.write(f"  Clean {c['clean']:,} | Recovered {c['recovered']:,} | Rejected {c['failed']:,} | Unfinished {c['unfinalized']:,} | Observed {rate:.2f}/s\n")
                self.write(f"  Risk /100 | Scored {state.risk.scored:,} | HIGH RISK {state.risk.high:,} | Max {risk_score(state.risk.maximum,4)}\n")

    def paint(self, lines):
        prefix = f'\x1b[{self.lines}F' if self.lines else ''
        height = max(self.lines, len(lines))
        padded = lines + ['']*(height-len(lines))
        self.write(prefix+'\n'.join('\x1b[2K'+line for line in padded)+'\n')
        self.lines = height


def output_location(path, args):
    """Launchers supply the actual bind-mount host root; never guess a host path."""
    host = os.environ.get('TERMINAL_HOST_OUTPUT_ROOT')
    if host:
        try:
            relative = Path(path).resolve().relative_to(args.output_root.resolve())
        except ValueError:
            pass
        else:
            join = ntpath.join if ntpath.splitdrive(host)[0] else os.path.join
            return join(host, *relative.parts), True
    return str(path), False


def read_object(path):
    if path.stat().st_size > 2_000_000:
        raise ValueError('Result exceeds observer limit; raw result retained')
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError('Expected structured result object')
    return value


def check_report(result):
    required = {'status', 'runtime', 'release_id', 'component_sha256', 'canonical_dimension',
                'transformed_dimension', 'predictive_slots', 'max_batch_single_difference',
                'canonical_values_and_dtypes', 'authoritative_fast_transform_parity',
                'fitted_state_unchanged', 'all_fit_apis_blocked', 'inference_dependency_isolation'}
    if not required <= result.keys() or result['status'] != 'PASS':
        raise ValueError('Artifact verification did not return its complete PASS contract')
    if (result['fitted_state_unchanged'] is not True or result['all_fit_apis_blocked'] is not True
            or result['inference_dependency_isolation'] != 'PASS'
            or result['canonical_values_and_dtypes'] != 'EXACT'
            or result['authoritative_fast_transform_parity'] != 'EXACT'
            or not math.isfinite(result['max_batch_single_difference'])
            or result['max_batch_single_difference'] > 2e-12
            or set(result['component_sha256']) != {'model.joblib', 'manifest.json', 'feature_schema.json'}):
        raise ValueError('Artifact verification evidence is inconsistent')
    runtime = result['runtime']
    return [f"Artifact verification: PASS | Release {safe(result['release_id'])}",
            f"  PASS Runtime compatibility: Python {safe(runtime['python'])}, {safe(runtime['system'])} {safe(runtime['machine'])}; {len(runtime['dependencies'])} pinned dependencies matched",
            '  PASS Model integrity: component sizes/checksums and implementation/schema bindings',
            f"  PASS Feature dimensions: canonical {result['canonical_dimension']}, predictive {result['predictive_slots']}, transformed {result['transformed_dimension']}",
            f"  PASS Inference parity: canonical values/dtypes and transforms exact; max batch/single delta {decimal(result['max_batch_single_difference'])}",
            '  PASS Fitted-state preservation: unchanged; fitting APIs blocked',
            '  PASS Dependency isolation: experiment/analysis imports and extra dependencies absent',
            'Scope: synthetic verification workload; no full replay or hidden-label accuracy check.']


def demo_report(result):
    rows = result.get('scores', [])
    if (result.get('demo') != 'PASS' or result.get('exit_code') != 3 or len(rows) != 9
            or Counter(r['status'] for r in rows) != {'clean': 1, 'recovered': 4, 'failed': 4}
            or [int(r['record_index']) for r in rows] != list(range(1, 10))):
        raise ValueError('Synthetic demo verification did not pass its expected outcome contract')
    lines = []
    for row in rows:
        rejected = row['status'] == 'failed'
        score = row['risk_score']
        if rejected and score != '':
            raise ValueError('Rejected demo record unexpectedly contains a score')
        if not rejected and not (math.isfinite(float(score)) and 0 <= float(score) <= 1):
            raise ValueError('Invalid genuine demo score')
        label = 'EXPECTED REJECTION (failed)' if rejected else row['status'].upper()
        lines.append(f"{row['record_index']}. {safe(row['session_id'] or '(missing ID)')} | {label} | risk /100: {risk_score(score)} | {risk_level(score)}")
        codes = json.loads(row['issue_codes'])
        # Explain the actual rejection reason once; complete technical issues
        # remain untouched in the original verifier JSON beside this capture.
        primary = [code for code in codes if code in ('missing_identity', 'duplicate_identity', 'no_substantive_information')]
        shown = primary or codes[:2]
        for code in shown:
            lines.append('   ' + safe(code) + ': ' + explanation(code))
        if len(codes) > len(shown):
            lines.append(f'   {len(codes)-len(shown)} additional issue codes retained in original stdout.log JSON.')
    lines += ['Demonstration: PASS (unchanged demo validator passed).',
              '1 clean + 4 recovered genuine scores; 4 intentionally invalid records rejected.',
              'Technical statuses: clean / recovered / failed. Inner pipeline exit: 3 (expected).',
              'Demo verifier exit: 0. Display bands are illustrative; no validated decision threshold.',
              'Demo temporary score files are removed by the original verifier; its JSON is retained here.']
    return lines


def summary_report(summary, child_code, state):
    if summary.get('exit_code') != child_code:
        raise ValueError('Child exit and persisted summary disagree')
    c = summary['counters']
    state.consume({'event': 'final_summary', **c})
    complete = summary['completion']['complete']
    if child_code in (0, 3):
        if (not complete or not summary['completion']['eof'] or summary.get('root_error')
                or not all(summary['invariants'].values()) or c['unfinalized'] != 0
                or c['received_not_accepted'] != 0 or not summary['artifact']['fitted_state_unchanged']
                or summary['completion'].get('expected_record_count_matches') is False):
            raise ValueError('Full completion was not established by persisted summary')
        if (child_code == 0 and c['failed'] != 0) or (child_code == 3 and c['failed'] == 0):
            raise ValueError('Exit code does not match record rejection accounting')
    title = {0: 'COMPLETED: all records scored', 3: 'COMPLETED WITH REJECTED RECORDS (failed)',
             130: 'INTERRUPTED: partial replay; accepted work drained where possible'}.get(child_code, 'FAILED: pipeline/configuration error')
    lines = [title + f' | original CLI exit {child_code}',
             'Input: ' + safe(state.source) + ' | Release: ' + safe(summary.get('artifact', {}).get('release_id', 'not loaded')),
             f"Finalized {c['finalized']:,} | Scored {c['scored']:,} | Clean {c['clean']:,} | Recovered {c['recovered']:,} | Rejected (failed) {c['failed']:,}",
             f"Received {c['received']:,} | Accepted {c['accepted']:,} | Accepted but unfinished {c['unfinalized']:,} | Received not accepted {c['received_not_accepted']:,}",
             f"EOF {summary['completion']['eof']} | Complete {complete}"]
    if summary.get('root_error'):
        lines.append('Root error: ' + safe(summary['root_error']))
    if state.recent:
        lines.append('Recent events (last five):')
        lines.extend('  ' + safe(e) for e in state.recent)
    if summary.get('output_path'):
        lines += ['Output: ' + safe(summary['output_path']),
                  'Delivery: summary.json persisted; scores.csv contains finalized rows. Flush is not fsync/durability.']
    else:
        lines.append('Delivery: no scoring output established.')
    return lines


def session_directory(args):
    root = args.output_root.resolve()
    model = args.model_dir.resolve()
    source = args.input.resolve() if args.action == 'run' else None
    session = (args.session_dir or root / ('terminal-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8])).resolve()
    if session == model or model in session.parents or session in model.parents:
        raise ValueError('Session directory overlaps protected model path')
    if source is not None and (session == source or session in source.parents):
        raise ValueError('Session directory overlaps input path')
    # Detect existing bind-mount/symlink aliases as well as lexical overlap.
    if model.exists() and any(p.exists() and p.samefile(model) for p in session.parents):
        raise ValueError('Session directory aliases protected model path')
    session.mkdir(parents=True, exist_ok=False)
    return session


def child_command(args, session):
    command = [sys.executable, '-m']
    if args.action == 'check':
        return command + ['verification.release_artifact', '--model-dir', str(args.model_dir), '--synthetic-only']
    if args.action == 'demo':
        return command + ['verification.synthetic_demo', '--model-dir', str(args.model_dir)]
    command += ['fraud_pipeline.streaming', '--input', str(args.input), '--model-dir', str(args.model_dir),
                '--run-dir', str(session / 'run'), '--queue-capacity', str(args.queue_capacity),
                '--metric-sample-capacity', str(args.metric_sample_capacity)]
    if args.expected_record_count is not None:
        command += ['--expected-record-count', str(args.expected_record_count)]
    if args.replay_rate is not None:
        command += ['--replay-rate', str(args.replay_rate)]
    return command


def forward(child, number):
    if child.poll() is None:
        try:
            os.killpg(child.pid, number)
        except ProcessLookupError:
            pass


def execute(args, stream=None):
    stream = sys.stdout if stream is None else stream
    session = session_directory(args)
    display = Display(stream, args.display)
    state = State(args.input.name, args.expected_record_count)
    state.host_output, mapped = output_location(session / 'run', args)
    state.output_label = 'Host' if mapped else 'Container'
    host_session, _ = output_location(session, args)
    host_scores, _ = output_location(session / 'run/scores.csv', args)
    host_summary, _ = output_location(session / 'run/summary.json', args)
    child = None
    observed_signal = None
    forwarded = False
    deadline = None
    error = None
    previous = {}
    started = time.monotonic()
    child_code = None
    result_code = 1
    lines = []
    verified_result = None
    risk_tail = ScoreTail(session/'run/scores.csv')

    def observe_risk(final=False):
        if state.risk_error is None and args.action == 'run':
            try:
                risk_tail.drain(state.risk, final=final)
            except Exception as failure:
                # A new presentation diagnostic must never interrupt inference.
                state.risk_error = safe(failure)

    def interrupted(number, frame):
        nonlocal observed_signal
        observed_signal = number  # no logging or locks in signal handler

    try:
        for number in (signal.SIGINT, signal.SIGTERM):
            previous[number] = signal.signal(number, interrupted)
        if args.action != 'run':
            intro = view.introduction(args.action, display.theme)
            if args.action == 'check' and display.live:
                display.paint(intro)
            else:
                display.write('\n'.join(intro)+'\n')
        with (session / 'stdout.log').open('xb') as stdout, (session / 'stderr.jsonl').open('xb') as stderr:
            child = subprocess.Popen(child_command(args, session), stdout=stdout, stderr=stderr,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
            (session / 'child.json').write_text(json.dumps({'pid': child.pid}), encoding='utf-8')
            events = Events(session / 'stderr.jsonl')
            while child.poll() is None:
                if observed_signal is not None and not forwarded:
                    forward(child, observed_signal)
                    forwarded = True
                    deadline = time.monotonic() + 30
                if deadline is not None and time.monotonic() >= deadline:
                    forward(child, signal.SIGKILL)
                    error = 'Child exceeded 30s cooperative cleanup grace; forced termination, output may be partial'
                if error is None:
                    try:
                        batch, _ = events.read()
                        for event in batch:
                            state.consume(event)
                            if event['event'] == 'startup' and not display.live and args.action == 'run':
                                display.write('Input: ' + safe(state.source) + ' | Release: ' + safe(state.release) + '\n')
                        if args.action == 'run':
                            observe_risk()
                            display.update(state, time.monotonic()-started)
                    except Exception as failure:
                        error = f'{type(failure).__name__}: {failure}'
                        forward(child, signal.SIGTERM)
                        deadline = time.monotonic() + 30
                time.sleep(.05)  # observer polling only; never delay child inference
            child_code = child.wait()
            if error is None:
                # Finite final catch-up; a giant diagnostic stream fails explicitly.
                for _ in range(256):
                    batch, more = events.read()
                    for event in batch:
                        state.consume(event)
                    if not more:
                        break
                else:
                    raise ValueError('Final diagnostics exceed bounded observer catch-up')
        result_code = child_code if child_code >= 0 else 128-child_code
        if error is None:
            if args.action == 'run':
                observe_risk(final=True)
                path = session / 'run/summary.json'
                if path.exists():
                    summary = read_object(path)
                    lines = summary_report(summary, child_code, state)
                    state.summary_available = True
                    if state.risk_error:
                        raise ValueError('Risk capture incomplete: '+state.risk_error)
                    state.risk.reconcile(summary['counters'])
                elif child_code in (0, 3, 130):
                    raise ValueError('Child exited without required persisted summary; completion unverified')
                else:
                    lines = [f'FAILED before verified output delivery | original CLI exit {result_code}',
                             'No persisted summary. Inspect raw diagnostics for startup/fatal cause.']
                    lines.extend(safe(e) for e in state.recent)
            elif child_code == 0:
                result = read_object(session / 'stdout.log')
                lines = check_report(result) if args.action == 'check' else demo_report(result)
                verified_result = result
            else:
                lines = [f'{args.action.upper()}: FAILED or interrupted | verifier exit {result_code}',
                         'No verification PASS claimed. Inspect retained raw stdout/stderr.']
    except Exception as failure:
        error = f'{type(failure).__name__}: {failure}'
    finally:
        if child is not None and child.poll() is None:
            forward(child, signal.SIGTERM)
            try:
                child_code = child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                forward(child, signal.SIGKILL)
                child_code = child.wait(timeout=5)
        for number, handler in previous.items():
            signal.signal(number, handler)
        if error is not None:
            result_code = child_code if child_code is not None and child_code > 0 else 1
            try:
                Display(sys.stderr, 'plain').write('PRESENTATION FAILED: ' + safe(error) + '; original child exit ' + str(child_code) + '\n')
            except Exception:
                pass
        report = {'action': args.action, 'child_exit_code': child_code, 'exit_code': result_code,
                  'presentation_error': error, 'elapsed_observer_seconds': time.monotonic()-started,
                  'child_reaped': child is None or child.poll() is not None,
                  'signal_forwarded': forwarded, 'display': 'live' if display.live else 'plain'}
        try:
            (session / 'presentation.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
            state.persisted = True
        except OSError as failure:
            result_code = result_code or 1
            error = 'Could not write presentation.json: ' + safe(failure)
            try:
                Display(sys.stderr, 'plain').write(
                    'PRESENTATION FAILED: could not write presentation.json at ' + safe(session)
                    + ': ' + safe(failure) + '; original child exit ' + str(child_code)
                    + '; observer exit ' + str(result_code) + '\n')
            except Exception:
                pass
    # Final PASS/completion is deliberately rendered after diagnostic persistence.
    # The original result and nonzero error semantics remain separate.
    state.final_code = child_code
    state.observer_code = result_code
    state.presentation_error = error
    if not state.summary_available:
        state.host_output = host_session  # Existing diagnostics directory, even if scoring never started.
    try:
        if args.action == 'run' and display.live:
            display.update(state, time.monotonic()-started, force=True)
        else:
            final = view.report(args.action, verified_result, lines, display.theme, child_code,
                                result_code, error, host_session, host_scores, host_summary,
                                location_label=state.output_label, risk_summary=state.risk if args.action=='run' else None)
            if args.action == 'check' and display.live:
                display.paint(final)
            else:
                display.write('\n'.join(final)+'\n')
    except Exception as failure:
        result_code = result_code or 1
        report.update(exit_code=result_code, presentation_error=type(failure).__name__+': '+safe(failure))
        try:
            (session / 'presentation.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        except OSError:
            pass
        try:
            Display(sys.stderr, 'plain').write('PRESENTATION FAILED: '+safe(failure)
                + '; original child exit '+str(child_code)+'; observer exit '+str(result_code)+'\n')
        except Exception:
            pass
    return result_code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'demo', 'run'))
    parser.add_argument('--model-dir', type=Path, default=Path('artifacts/releases/ua-major-i00-v1'))
    parser.add_argument('--input', type=Path, default=Path('data/stream_sessions.csv'))
    parser.add_argument('--output-root', type=Path, default=Path('outputs'))
    parser.add_argument('--session-dir', type=Path, help='New, exclusively owned observer directory')
    parser.add_argument('--expected-record-count', type=int)
    parser.add_argument('--queue-capacity', type=int, default=64)
    parser.add_argument('--metric-sample-capacity', type=int, default=1024)
    parser.add_argument('--replay-rate', type=float)
    parser.add_argument('--display', choices=('auto', 'plain'), default='auto')
    args = parser.parse_args(argv)
    if args.expected_record_count is not None and args.expected_record_count < 0:
        parser.error('--expected-record-count must be nonnegative')
    try:
        return execute(args)
    except (OSError, ValueError) as failure:
        print('Presentation configuration rejected: ' + safe(failure), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
