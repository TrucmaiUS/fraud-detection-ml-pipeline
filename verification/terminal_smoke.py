"""Synthetic-only real-process observer acceptance; no private inputs or fitting."""
import argparse
from contextlib import redirect_stderr
import errno
import fcntl
import io
import json
import os
from pathlib import Path
import pty
import select
import signal
import struct
import subprocess
import sys
import time
import termios
from unittest.mock import patch

from fraud_pipeline.terminal import execute
from verification.baseline_artifact import synthetic_cases
from verification.streaming_smoke import write_csv


def run(command, **kwargs):
    return subprocess.run([sys.executable, '-m', *command], capture_output=True, text=True, timeout=40, **kwargs)


def wait_for(path, process, timeout=15):
    deadline = time.monotonic()+timeout
    while not path.exists():
        if process.poll() is not None or time.monotonic() >= deadline:
            raise AssertionError('Process ended or timed out before acceptance checkpoint')
        time.sleep(.02)


def verify_tty(prefix, evidence, interrupt):
    """A real Linux controlling terminal, including a real Ctrl+C byte."""
    session = evidence / ('tty-interrupt' if interrupt else 'tty-complete')
    pid, master = pty.fork()
    if pid == 0:
        os.environ['TERM'] = 'xterm'
        command = [sys.executable, '-m', *prefix]
        # Prefix has --display plain; override with the final argument.
        command += ['--session-dir', str(session), '--display', 'auto', '--replay-rate', '4', '--expected-record-count', '9']
        os.execv(sys.executable, command)
    fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack('HHHH', 30, 110, 0, 0))
    capture = bytearray()
    sent = False
    status = None
    deadline = time.monotonic()+35
    try:
        while status is None:
            if time.monotonic() > deadline:
                raise AssertionError('TTY acceptance timed out')
            if select.select([master], [], [], .05)[0]:
                try:
                    chunk = os.read(master, 65536)
                except OSError as error:
                    if error.errno != errno.EIO:
                        raise
                    chunk = b''
                capture.extend(chunk)
                assert len(capture) < 500000
            path = session/'run/scores.csv'
            if interrupt and not sent and path.exists() and len(path.read_text().splitlines()) >= 2:
                os.write(master, b'\x03')
                sent = True
            finished, observed_status = os.waitpid(pid, os.WNOHANG)
            status = observed_status if finished else None
        code = os.waitstatus_to_exitcode(status)
        assert code == (130 if interrupt else 3)
        text = capture.decode('utf-8', errors='replace')
        assert '\x1b[' in text and 'PROGRESS' in text and ('INTERRUPTED' if interrupt else 'COMPLETED WITH REJECTED') in text
        (evidence/('tty-interrupt.capture' if interrupt else 'tty-complete.capture')).write_bytes(capture)
        report = json.loads((session/'presentation.json').read_text())
        assert report['display'] == 'live' and report['child_reaped']
        return {'exit': code, 'actual_ansi_redraw': True, 'ctrl_c_byte_sent': sent, 'child_reaped': True}
    finally:
        os.close(master)
        if status is None:
            os.kill(pid, signal.SIGTERM)
            os.waitpid(pid, 0)


def verify(model_dir, evidence):
    evidence.mkdir(parents=True, exist_ok=False)
    source = evidence / 'fictional.csv'
    write_csv(source, synthetic_cases())
    prefix = ['fraud_pipeline.terminal', 'run', '--input', str(source), '--model-dir', model_dir, '--display', 'plain']
    original = run(['fraud_pipeline.streaming', '--input', str(source), '--model-dir', model_dir,
                    '--run-dir', str(evidence/'original'), '--expected-record-count', '9'])
    observed = run(prefix + ['--session-dir', str(evidence/'observed'), '--expected-record-count', '9'])
    assert original.returncode == observed.returncode == 3
    assert (evidence/'original/scores.csv').read_bytes() == (evidence/'observed/run/scores.csv').read_bytes()
    assert original.stdout.encode() == (evidence/'observed/stdout.log').read_bytes()
    original_events = [json.loads(line) for line in original.stderr.splitlines()]
    observed_events = [json.loads(line) for line in (evidence/'observed/stderr.jsonl').read_text().splitlines()]
    record_events = lambda events: [{k: v for k, v in event.items() if k != 'timestamp_utc'}
                                  for event in events if event['event'] in ('record_recovered', 'record_failed')]
    assert record_events(original_events) == record_events(observed_events)
    assert {e['event']: set(e) for e in original_events} == {e['event']: set(e) for e in observed_events}
    (evidence/'original-stderr.jsonl').write_text(original.stderr)
    assert '\x1b' not in observed.stdout and 'COMPLETED WITH EXPECTED REJECTIONS' in observed.stdout
    assert (evidence/'observed/stderr.jsonl').stat().st_size > 0
    (evidence/'observed.txt').write_text(observed.stdout)
    fatal = run(prefix + ['--model-dir', str(evidence/'missing-model'), '--session-dir', str(evidence/'fatal')])
    assert fatal.returncode == 1 and 'FAIL  /  EXECUTION' in fatal.stdout and 'COMPLETED' not in fatal.stdout
    config = run(prefix + ['--queue-capacity', '0', '--session-dir', str(evidence/'config')])
    assert config.returncode == 2 and 'FAIL  /  EXECUTION' in config.stdout
    mismatch = run(prefix + ['--expected-record-count', '10', '--session-dir', str(evidence/'mismatch')])
    assert mismatch.returncode == 1 and 'FAIL  /  EXECUTION' in mismatch.stdout
    for name, result in [('fatal', fatal), ('config', config), ('mismatch', mismatch)]:
        (evidence/(name+'.txt')).write_text(result.stdout+result.stderr)
    # Actual original demo assertions and genuine scores, with the visual table
    # emitted only after persistence. Machine-readable output stays exact.
    original_demo = run(['verification.synthetic_demo', '--model-dir', model_dir])
    visual_demo = run(['fraud_pipeline.terminal', 'demo', '--model-dir', model_dir,
                       '--session-dir', str(evidence/'demo'), '--display', 'plain'])
    assert original_demo.returncode == visual_demo.returncode == 0
    original_demo_result = json.loads(original_demo.stdout)
    assert original_demo_result == json.loads((evidence/'demo/stdout.log').read_text())
    first_score = f"{float(original_demo_result['scores'][0]['risk_score']):.3e}"
    assert 'Normal session' in visual_demo.stdout and first_score in visual_demo.stdout
    assert visual_demo.stdout.index('Repeated session ID') < visual_demo.stdout.index('PASS  /  DEMONSTRATION VERIFIED')
    (evidence/'demo.txt').write_text(visual_demo.stdout)
    artifact = run(['fraud_pipeline.terminal', 'check', '--model-dir', model_dir,
                    '--session-dir', str(evidence/'artifact'), '--display', 'plain'])
    assert artifact.returncode == 0 and 'PASS  /  ARTIFACT VERIFIED' in artifact.stdout
    (evidence/'artifact.txt').write_text(artifact.stdout)
    original_write = Path.write_text
    def fail_report(path, *args, **kwargs):
        if path.name == 'presentation.json':
            raise OSError('Synthetic observer persistence failure')
        return original_write(path, *args, **kwargs)
    args = argparse.Namespace(action='demo', input=source, model_dir=Path(model_dir), output_root=evidence,
                              session_dir=evidence/'demo-persistence-failure', display='plain', expected_record_count=None)
    output, errors = io.StringIO(), io.StringIO()
    with patch.object(Path, 'write_text', fail_report), redirect_stderr(errors):
        failure_code = execute(args, output)
    assert failure_code == 1 and 'PASS  /  DEMONSTRATION VERIFIED' not in output.getvalue()
    assert 'FAIL  /  PRESENTATION' in output.getvalue() and 'original child exit 0' in errors.getvalue()
    assert json.loads((args.session_dir/'stdout.log').read_text())['demo'] == 'PASS'
    (evidence/'demo-persistence-failure.txt').write_text(output.getvalue()+errors.getvalue())
    interrupted = {}
    for number in (signal.SIGINT, signal.SIGTERM):
        session = evidence / ('signal-'+str(number))
        with (evidence/('signal-'+str(number)+'.txt')).open('w') as capture:
            child = subprocess.Popen([sys.executable, '-m', *prefix, '--replay-rate', '2', '--session-dir', str(session)],
                                     stdout=capture, stderr=subprocess.STDOUT)
            try:
                wait_for(session/'run/scores.csv', child)
                # Wait for actual first delivery, not a guessed startup duration.
                deadline = time.monotonic()+10
                while len((session/'run/scores.csv').read_text().splitlines()) < 2:
                    if child.poll() is not None or time.monotonic()>deadline:
                        raise AssertionError('No first score before interruption')
                    time.sleep(.02)
                child.send_signal(number)
                assert child.wait(timeout=15) == 130
            finally:
                if child.poll() is None:
                    child.kill(); child.wait(timeout=5)
        summary = json.loads((session/'run/summary.json').read_text())
        presentation = json.loads((session/'presentation.json').read_text())
        assert not summary['completion']['eof'] and not summary['completion']['complete']
        assert summary['counters']['unfinalized'] == 0
        assert presentation['child_reaped'] and presentation['signal_forwarded']
        pid = json.loads((session/'child.json').read_text())['pid']
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            pass
        else:
            raise AssertionError('Original CLI child survived observer cleanup')
        interrupted[str(number)] = {'exit': 130, 'finalized': summary['counters']['finalized'], 'child_reaped': True}
    # Fail the display after the child starts. It must be stopped/reaped and the
    # wrapper must never return zero even if the child races to a normal exit.
    class BrokenDisplay(io.StringIO):
        def write(self, value):
            if value.startswith('[00:'):
                raise OSError('Synthetic terminal disconnection')
            return super().write(value)
    args = argparse.Namespace(action='run', input=source, model_dir=Path(model_dir), output_root=evidence,
                              session_dir=evidence/'broken-display', display='plain', expected_record_count=9,
                              replay_rate=2., queue_capacity=2, metric_sample_capacity=1024)
    code = execute(args, BrokenDisplay())
    report = json.loads((args.session_dir/'presentation.json').read_text())
    assert code != 0 and report['presentation_error'] and report['child_reaped']
    result = {'status': 'PASS', 'scope': 'Synthetic-only real original CLI and observer',
              'original_observer_ledger_bytes_exact': True, 'record_rejection_exit': 3,
              'original_stdout_exact_and_json_event_schemas_unchanged': True,
              'original_demo_json_and_full_precision_scores_exact': True,
              'final_demo_pass_after_persistence': True,
              'genuine_demo_persistence_failure_child_pass_observer_fail': True,
              'fatal_exit': 1, 'configuration_exit': 2, 'count_mismatch_exit': 1,
              'plain_fallback': True, 'signals': interrupted, 'broken_display_nonzero_and_reaped': True,
              'tty_complete': verify_tty(prefix, evidence, False),
              'tty_ctrl_c': verify_tty(prefix, evidence, True)}
    (evidence/'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    args = parser.parse_args()
    verify(args.model_dir, args.evidence)
