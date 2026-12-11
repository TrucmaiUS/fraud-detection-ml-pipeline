"""Observer contracts: primary outputs, bounded state and honest final reporting."""
import argparse
import copy
import io
import json
import os
from pathlib import Path
import sys
import time

import pytest

from fraud_pipeline.terminal import (COUNTERS, Display, Events, State, check_report,
                                     demo_report, execute, output_location, safe, session_directory, summary_report)
from fraud_pipeline import terminal_view as view


def test_stalled_output_is_bounded_and_restores_descriptor():
    read_fd, write_fd = os.pipe()
    class Pipe:
        encoding = 'utf-8'
        def fileno(self):
            return write_fd
        def isatty(self):
            return False
    try:
        os.set_blocking(write_fd, False)
        try:
            while True:
                os.write(write_fd, b'x'*4096)
        except BlockingIOError:
            pass
        os.set_blocking(write_fd, True)
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            Display(Pipe()).write('terminal output')
        assert time.monotonic()-started < 2
        assert os.get_blocking(write_fd)
    finally:
        os.close(read_fd)
        os.close(write_fd)


def completed(code=0):
    failed = int(code == 3)
    return {'exit_code': code, 'counters': {'received': 9, 'accepted': 9, 'scored': 9-failed,
            'finalized': 9, 'clean': 9-failed, 'recovered': 0, 'failed': failed,
            'unfinalized': 0, 'received_not_accepted': 0},
            'completion': {'complete': True, 'eof': True, 'expected_record_count_matches': True},
            'artifact': {'fitted_state_unchanged': True, 'release_id': 'fictional'},
            'invariants': {'accounting': True}, 'root_error': None, 'output_path': '/outputs/run'}


@pytest.mark.parametrize('child_code', [0, 3])
def test_diagnostic_persistence_failure_explains_child_and_observer_results(
        tmp_path, monkeypatch, capsys, child_code):
    session = tmp_path / 'session'
    summary = completed(child_code)
    summary['output_path'] = str(session / 'run')
    summary_path = session / 'run/summary.json'
    # A real child writes a fictional successful result. Only the observer's
    # final diagnostic write fails; the primary summary must remain untouched.
    child_script = (
        'from pathlib import Path; '
        f'path = Path({str(summary_path)!r}); '
        'path.parent.mkdir(); '
        f'path.write_text({json.dumps(summary)!r}); '
        f'raise SystemExit({child_code})'
    )
    monkeypatch.setattr('fraud_pipeline.terminal.child_command',
                        lambda args, directory: [sys.executable, '-c', child_script])
    original_write = Path.write_text

    def fail_observer_report(path, *args, **kwargs):
        if path == session / 'presentation.json':
            raise OSError('Synthetic diagnostic storage failure')
        return original_write(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'write_text', fail_observer_report)
    args = argparse.Namespace(action='run', input=tmp_path / 'fictional.csv',
                              model_dir=tmp_path / 'model', output_root=tmp_path,
                              session_dir=session, display='plain', expected_record_count=9)
    output = io.StringIO()
    observer_code = execute(args, output)
    assert observer_code == (1 if child_code == 0 else child_code)
    assert json.loads(summary_path.read_text()) == summary
    assert 'FAIL  /  PRESENTATION' in output.getvalue()
    assert 'COMPLETED' not in output.getvalue()
    assert not (session / 'presentation.json').exists()
    error = capsys.readouterr().err
    assert 'PRESENTATION FAILED' in error
    assert 'could not write' in error and 'presentation.json' in error
    assert 'Synthetic diagnostic storage failure' in error
    assert f'original child exit {child_code}' in error
    assert f'observer exit {observer_code}' in error


@pytest.mark.parametrize('mutate', [
    lambda s: s.update(exit_code=1),
    lambda s: s['completion'].update(complete=False),
    lambda s: s['completion'].update(eof=False),
    lambda s: s['completion'].update(expected_record_count_matches=False),
    lambda s: s.update(root_error={'phase': 'summary'}),
    lambda s: s['counters'].update(unfinalized=1),
    lambda s: s['counters'].update(received_not_accepted=1),
    lambda s: s['counters'].update(failed=1),
    lambda s: s['invariants'].update(accounting=False),
    lambda s: s['artifact'].update(fitted_state_unchanged=False),
])
def test_no_success_from_incomplete_or_conflicting_evidence(mutate):
    summary = completed()
    mutate(summary)
    with pytest.raises(ValueError):
        summary_report(summary, 0, State('fictional.csv', 9))


def test_expected_rejections_and_interruption_are_distinct():
    state = State('fictional.csv', 9)
    assert 'COMPLETED WITH REJECTED' in summary_report(completed(3), 3, state)[0]
    interrupted = completed(130)
    interrupted['completion'].update(complete=False, eof=False)
    assert 'INTERRUPTED' in summary_report(interrupted, 130, state)[0]


def test_pre_summary_completion_is_not_success():
    state = State('fictional.csv', 9)
    state.consume({'event': 'completion', 'exit_code': 0, 'complete': True,
                   'summary_write_pending': True, **completed()['counters']})
    assert 'Verifying persisted summary' in state.stage


def test_events_are_incremental_and_bounded(tmp_path):
    path = tmp_path / 'events'
    path.write_bytes(b'{"event":"startup"')
    reader = Events(path)
    assert reader.read()[0] == []
    with path.open('ab') as handle:
        handle.write(b'}\nTraceback retained in raw file\n')
    assert reader.read()[0] == [{'event': 'startup'}]
    assert reader.read() == ([], False)
    path.write_bytes(b'x' * 140000)
    reader = Events(path)
    reader.read()
    with pytest.raises(ValueError):
        reader.read()


def test_recent_events_do_not_change_authoritative_counters():
    state = State('fictional.csv', None)
    state.consume({'event': 'progress', **completed()['counters']})
    counters = copy.copy(state.counters)
    for row in range(1000):
        state.consume({'event': 'record_recovered', 'record_index': row, 'issue_codes': ['fixture']})
    assert len(state.recent) == 5
    assert state.counters == counters
    assert all('fixture' in event for event in state.recent)


def test_plain_fallback_unknown_total_and_rate(monkeypatch):
    monkeypatch.setenv('TERM', 'dumb')
    stream = io.StringIO()
    display = Display(stream)
    state = State('fictional.csv', None)
    state.consume({'event': 'progress', **completed()['counters']})
    display.update(state, 3)
    first = stream.getvalue()
    display.update(state, 3.01)
    assert stream.getvalue() == first
    assert 'indeterminate' in first and '%' not in first and '\x1b' not in first
    assert 'Observed 3.00/s' in first and 'Unfinished 0' in first


def test_terminal_capability_and_refresh_bounds(monkeypatch):
    class Tty(io.StringIO):
        def isatty(self):
            return True
    monkeypatch.setenv('TERM', 'xterm')
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setattr('shutil.get_terminal_size', lambda _: type('Size', (), {'columns': 100, 'lines': 30})())
    stream = Tty()
    display = Display(stream)
    state = State('fictional.csv', 9)
    state.consume({'event': 'progress', **completed()['counters']})
    display.update(state, 3)
    first = stream.getvalue()
    display.update(state, 3.01)
    assert display.live and stream.getvalue() == first
    assert 'PIPELINE ACTIVITY' in first and 'UNFINISHED' in first and 'queue occupancy' not in first
    display.update(state, 4, force=True)
    assert f'\x1b[{display.lines}F' in stream.getvalue()
    assert '100.0%' in first


@pytest.mark.parametrize('width,height', [(79,24), (109,30), (79,22)])
def test_dashboard_fits_and_groups_real_snapshot(width, height):
    state = State('fictional.csv', 9)
    state.host_output = r'D:\review output\terminal-session\run'
    state.output_label = 'Host'
    state.consume({'event': 'progress', **completed()['counters']})
    state.consume({'event': 'record_recovered', 'record_index': 2, 'issue_codes': ['unexpected_missing:event_ts']})
    lines = view.dashboard(state, 3, time.monotonic(), width, height)
    assert len(lines) <= height-1
    assert all(view.columns(line) <= width for line in lines)
    text = '\n'.join(lines)
    for label in ('PROGRESS','CLEAN','RECOVERED','REJECTED','PERFORMANCE','PIPELINE ACTIVITY','RECENT EVENTS','OUTPUT DELIVERY'):
        assert label in text
    assert '0 remaining' in text and '100.0%' in text and 'Timestamp missing' in text
    assert '\x1b[1;32m' in text and '\x1b[1;33m' in text
    assert '\x1b[31m' not in text and '\x1b[1;31m' not in text


def test_expected_rejection_color_is_distinct_from_fatal_failure():
    state = State('fictional.csv', 9)
    state.consume({'event': 'progress', **completed(3)['counters']})
    state.final_code = 3
    state.observer_code = 3
    text = '\n'.join(view.dashboard(state, 3, time.monotonic(), 100, 30))
    assert 'COMPLETE / REJECTIONS' in text and '\x1b[1;31m' not in text
    state.final_code = 1
    text = '\n'.join(view.dashboard(state, 3, time.monotonic(), 100, 30))
    assert '\x1b[1;31m' in text and 'FAILED' in text


def test_no_empty_five_row_event_reservation():
    state = State('fictional.csv', None)
    lines = view.dashboard(state, 0, time.monotonic(), 100, 30)
    index = next(i for i,line in enumerate(lines) if 'RECENT EVENTS' in line)
    assert 'No recovery' in lines[index+1] and 'OUTPUT DELIVERY' in lines[index+2]


def test_host_path_uses_explicit_launcher_mapping(tmp_path, monkeypatch):
    args = argparse.Namespace(output_root=tmp_path)
    monkeypatch.setenv('TERMINAL_HOST_OUTPUT_ROOT', r'D:\review output')
    assert output_location(tmp_path/'session/run', args) == (r'D:\review output\session\run', True)
    monkeypatch.delenv('TERMINAL_HOST_OUTPUT_ROOT')
    assert output_location(tmp_path/'session/run', args) == (str(tmp_path/'session/run'), False)


def test_narrow_and_redirected_reports_keep_rows_without_color():
    theme = view.Theme(59, False)
    statuses = ['clean'] + ['recovered']*4 + ['failed']*4
    result = {'scores': [{'status': status, 'risk_score': '' if status=='failed' else '1e-6'}
                         for status in statuses]}  # Fictional layout fixture, not a model execution.
    text = '\n'.join(view.report('demo', result, [], theme, 0, 0, None, 'outputs/session'))
    assert '\x1b' not in text and 'Missing timestamp' in text and 'REJECTED*' in text
    assert all(view.columns(line) <= 59 for line in text.splitlines())
    intro = '\n'.join(view.introduction('demo', theme))
    visible = lambda value: ' '.join(' '.join(line.strip('| ').split()) for line in value.splitlines())
    assert '4 rejected' in visible(intro) and 'no score.' in visible(text)


def test_control_character_sanitization():
    assert '\x1b' not in safe('\x1b[31mfile\nname')


def test_model_overlap_and_collision_rejected(tmp_path):
    model = tmp_path / 'models'
    model.mkdir()
    args = argparse.Namespace(output_root=tmp_path, session_dir=model / 'child',
                              model_dir=model, input=tmp_path / 'input.csv', action='run')
    with pytest.raises(ValueError):
        session_directory(args)
    args.session_dir = tmp_path / 'fresh'
    session_directory(args)
    with pytest.raises(FileExistsError):
        session_directory(args)


def test_reports_require_actual_evidence():
    with pytest.raises(ValueError):
        check_report({'status': 'PASS'})
    with pytest.raises(ValueError):
        demo_report({'demo': 'PASS', 'exit_code': 3})


@pytest.mark.parametrize('total,n,expected', [(0, 0, 'awaiting EOF'), (1, 2, 'COUNT MISMATCH')])
def test_progress_does_not_invent_percentage(total, n, expected):
    state = State('fictional.csv', total)
    c = {key: 0 for key in COUNTERS}
    c['finalized'] = n
    state.consume({'event': 'progress', **c})
    stream = io.StringIO()
    Display(stream).update(state, 1)
    assert expected in stream.getvalue()
