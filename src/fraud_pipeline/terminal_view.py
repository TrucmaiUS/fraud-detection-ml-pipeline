"""Pure standard-library visual layout for the opt-in observer; no inference imports."""
import re
import textwrap
import unicodedata
from fraud_pipeline import terminal_risk as risk

ANSI = re.compile(r'\x1b\[[0-9;]*m')
PALETTE = {'accent': '36', 'muted': '90', 'normal': '37', 'good': '32', 'warn': '33', 'orange': '38;5;208', 'bad': '31'}
DIGITS = {
    '0': ('█▀█', '█ █', '█▄█'), '1': (' ▀█', '  █', '  █'),
    '2': ('▀▀█', '█▀▀', '█▄▄'), '3': ('▀▀█', ' ▀█', '▄▄█'),
    '4': ('█ █', '▀▀█', '  █'), '5': ('█▀▀', '▀▀█', '▄▄█'),
    '6': ('█▀▀', '█▀█', '█▄█'), '7': ('▀▀█', '  █', '  █'),
    '8': ('█▀█', '█▀█', '█▄█'), '9': ('█▀█', '▀▀█', '▄▄█'),
    '-': ('   ', '───', '   '),
}
CASE_NAMES = ('Normal session', 'Missing timestamp', 'Truncated sensor JSON', 'Invalid handshake value',
              'Invalid retry count', 'Empty predictive data', 'Missing session ID',
              'Unknown sources only', 'Repeated session ID')


def clean(value):
    return ''.join(c if c.isprintable() and c != '\x1b' else '?' for c in str(value))


def ascii_art(value):
    """Translate terminal artwork; never turn already-rendered bars into question marks."""
    replacements = dict.fromkeys('╭╮╰╯├┤┬┴┼┌┐└┘', '+')
    replacements.update({'│':'|', '─':'-', '━':'=', '█':'#', '░':'.',
                         '▀':'#', '▄':'#', '●':'*', '…':'~'})
    return value.translate(str.maketrans(replacements)).encode('ascii','replace').decode('ascii')


def columns(value):
    return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in 'WF' else 1
               for c in ANSI.sub('', value))


def fit(value, width):
    """Clip trusted styled text by terminal cells, preserving color reset."""
    if columns(value) <= width:
        return value + ' ' * (width-columns(value))
    plain = ANSI.sub('', value)
    result = ''
    for char in plain:
        if columns(result+char) > max(0, width-1):
            break
        result += char
    return result + '…' + ' ' * max(0, width-columns(result)-1)


class Theme:
    def __init__(self, width=100, color=False):
        self.width = max(40, min(width, 120))
        self.color = color
        self.unicode = color

    def ink(self, text, role='normal', bold=False):
        text = clean(text)
        return f'\x1b[{"1;" if bold else ""}{PALETTE[role]}m{text}\x1b[0m' if self.color else text

    def rule(self, title='', first=False, last=False):
        left, right, dash = ('╭' if first else '╰' if last else '├',
                             '╮' if first else '╯' if last else '┤', '─') if self.unicode else ('+', '+', '-')
        label = ' ' + clean(title) + ' ' if title else ''
        label = fit(label, min(columns(label), self.width-4))
        return self.ink(left+dash, 'muted') + self.ink(label, 'accent', True) + self.ink(dash*(self.width-columns(label)-3)+right, 'muted')

    def row(self, left='', right=''):
        edge = self.ink('│' if self.unicode else '|', 'muted')
        room = self.width-4
        if right:
            left = fit(left, max(0, room-columns(right)-2)) + '  ' + right
        return edge+' '+fit(left, room)+' '+edge

    def wrapped(self, text, role='normal'):
        return [self.row(self.ink(line, role)) for line in textwrap.wrap(clean(text), self.width-4,
                break_long_words=True, break_on_hyphens=False) or ['']]

    def table(self, headings, rows, widths):
        def line(values):
            return self.row('  '.join(fit(value, size) for value, size in zip(values, widths)))
        output = [line([self.ink(v, 'muted', True) for v in headings])]
        output += [line(row) for row in rows]
        return output


def duration(seconds):
    seconds = int(max(0, seconds))
    return f'{seconds//3600:02}:{seconds//60%60:02}:{seconds%60:02}'


def risk_panel(summary, theme, final=False, top=False, large=False):
    """Shared display for genuine primary scores; processing status stays separate."""
    lines = [theme.rule('FINAL RISK SUMMARY' if final else 'RISK MONITORING  /  SCORES OUT OF 100')]
    high_rate = f'{summary.high_rate:.2%}' if summary.high_rate is not None else 'N/A'
    high_role = 'bad' if summary.high else 'muted'
    if large and theme.unicode and theme.width >= 96:
        size = (theme.width-6)//2
        lines += theme.table(['TOTAL SCORED', 'HIGH-RISK SESSIONS'], [], [size, size])
        for row in range(3):
            cells = [theme.ink(fit(' '.join(DIGITS[c][row] for c in str(value)), size), role, True)
                     for value, role in [(summary.scored, 'accent'), (summary.high, high_role)]]
            lines += [theme.row('  '.join(cells))]
        lines += [theme.row(theme.ink('High-risk rate  '+high_rate, high_role, True),
                            theme.ink('Max risk  '+risk.score(summary.maximum, 4)+'/100', risk.role(summary.maximum), True))]
    else:
        lines += [theme.row(theme.ink(f'Total scored {summary.scored:,}', 'accent', True),
                            theme.ink(f'HIGH RISK {summary.high:,}', high_role, True))]
        if theme.width >= 52:
            lines += [theme.row(theme.ink('High-risk rate '+high_rate, high_role),
                                theme.ink('Max '+risk.score(summary.maximum, 4)+'/100', risk.role(summary.maximum), True))]
        else:
            lines += theme.wrapped('High-risk rate '+high_rate, high_role)
            lines += theme.wrapped('Max risk '+risk.score(summary.maximum, 4)+'/100', risk.role(summary.maximum))
    span = max(3, theme.width-46)
    block = '█' if theme.unicode else '#'
    for band in risk.BANDS:
        count = summary.counts[band]
        percent = f'{count/summary.scored:.2%}' if summary.scored else 'N/A'
        filled = max(1, round(span*count/summary.scored)) if count else 0
        chart = block*filled+' '*(span-filled)
        text = (fit(band, 8)+' '+fit(risk.RANGES[band], 8)+' '+chart+
                f' {count:>6,} {percent:>7}')
        if theme.width < 54:
            text = fit(band, 8)+' '+chart+f' {count:>6,} {percent:>7}'
        lines += [theme.row(theme.ink(text, risk.ROLES[band] if count else 'muted', band=='HIGH' and count>0))]
    if top:
        lines += [theme.rule('TOP 5 HIGH-RISK SESSIONS  /  RAW SCORE ORDER')]
        if not summary.top:
            lines += theme.wrapped('No HIGH RISK sessions among genuine scores.', 'muted')
        elif theme.width >= 56 and all(columns(r.session_id)<=theme.width-49 for r in summary.top):
            widths = [theme.width-49, 7, 8, 9, 9]
            lines += theme.table(['SESSION ID' if widths[0]>=10 else 'SESSION', 'RECORD', 'RISK/100', 'LEVEL', 'STATUS'],
                [[r.session_id, str(r.index), risk.score(r.score), theme.ink('HIGH RISK','bad',True), r.status.upper()]
                 for r in summary.top], widths)
        else:
            for r in summary.top:
                lines += theme.wrapped('Session '+r.session_id)
                lines += theme.wrapped(f'Row {r.index} | {risk.score(r.score)}/100 | HIGH RISK | {r.status.upper()}', 'bad')
    return lines


def status(state):
    if state.final_code is not None:
        return {0: ('COMPLETE', 'good'), 3: ('COMPLETE / REJECTIONS', 'warn'),
                130: ('INTERRUPTED', 'warn')}.get(state.final_code, ('FAILED', 'bad'))
    if state.error:
        return 'ERROR / STOPPING', 'bad'
    if 'Interruption' in state.stage or 'Input stopped' in state.stage:
        return 'STOPPING', 'warn'
    if 'Starting' in state.stage:
        return 'STARTING', 'accent'
    if 'Draining' in state.stage:
        return 'DRAINING', 'accent'
    if 'Verifying' in state.stage or 'Closing' in state.stage:
        return 'FINALIZING', 'accent'
    return 'RUNNING', 'accent'


def progress(state, width):
    c, total = state.counters, state.expected
    if c is None:
        return 'Awaiting first counter snapshot', 'Finalized --   Remaining --'
    n = c['finalized']
    if total is None:
        return '[ total unknown / indeterminate ]', f'{n:,} finalized   Remaining unknown'
    if total == 0:
        return '[ awaiting EOF reconciliation ]', f'{n:,} finalized / expected 0'
    if n > total:
        return '[ COUNT MISMATCH ]', f'{n:,} finalized exceeds expected {total:,}'
    bar_width = max(12, width-14)
    done = int(bar_width*n/total)
    return '█'*done + '░'*(bar_width-done) + f'  {100*n/total:5.1f}%', f'{n:,} / {total:,} finalized   {total-n:,} remaining'


def event_text(value):
    value = clean(value)
    substitutions = {'unexpected_missing:event_ts': 'Timestamp missing',
                     'malformed:sensor_payload': 'Sensor JSON unreadable',
                     'malformed:handshake_ms': 'Handshake value invalid',
                     'malformed:retry_count': 'Retry count invalid',
                     'missing_identity': 'Session ID missing',
                     'duplicate_identity': 'Repeated session ID',
                     'no_substantive_information': 'No usable predictive data'}
    for code, label in substitutions.items():
        value = value.replace(code, label)
    return value


def cards(theme, counts, large):
    widths = [(theme.width-3)//3]*3
    widths[-1] += theme.width-3-sum(widths)
    roles = ['good', 'warn', 'warn' if counts and counts['failed'] else 'muted']
    keys = ['clean', 'recovered', 'failed']
    values = [str(counts[k]) if counts else '-' for k in keys]
    edge = lambda value: theme.ink(value, 'muted')
    result = [edge('├─') + edge('┬').join(theme.ink(name, role, True)+edge('─'*(size-1-columns(name)))
              for name, size, role in zip((' CLEAN', ' RECOVERED', ' REJECTED'), widths, roles)) + edge('─┤')]
    big = large and all(len(value)*4-1 <= size-2 for value, size in zip(values, widths))
    for row in range(3 if big else 1):
        cells = []
        for value, size, role in zip(values, widths, roles):
            digits = ' '.join(DIGITS[char][row] for char in value) if big else f'{int(value):,}' if value != '-' else '--'
            left = max(1, (size-1-columns(digits))//2)
            cells.append(fit(' '*left+theme.ink(digits, role, True), size-1))
        result.append(edge('│ ') + edge('│').join(cells) + edge(' │'))
    return result


def dashboard(state, elapsed, now, width, height, color=True):
    theme = Theme(width, color)
    label, role = status(state)
    if state.presentation_error:
        label, role = 'PRESENTATION FAILED', 'bad'
    header = [theme.rule('FRAUD PIPELINE  /  LIVE REPLAY', first=True),
              theme.row(theme.ink(state.release, 'normal', True), theme.ink('● '+label, role, True)),
              theme.row(theme.ink('INPUT  ', 'muted')+theme.ink(state.source)),
              theme.rule('PROGRESS')]
    bar, detail = progress(state, theme.width-4)
    header += [theme.row(theme.ink(bar, role, True)), theme.row(theme.ink(detail, 'muted'))]
    c = state.counters
    rate = '--' if c is None or elapsed <= 0 else f"{c['finalized']/elapsed:.1f}"
    age = '--' if state.last_snapshot is None else f'{max(0,now-state.last_snapshot):.1f}s'
    activity_width = (theme.width-12)//5
    activity = [theme.rule('PERFORMANCE'),
                theme.row(f'Elapsed {duration(elapsed)}   Observed {rate} finalized/s   Snapshot {age}'),
                theme.rule('PIPELINE ACTIVITY'),
                *theme.table(['RECEIVED', 'ACCEPTED', 'SCORED', 'FINALIZED', 'UNFINISHED'],
                    [[theme.ink(f'{c[k]:,}' if c else '--', 'normal', True) for k in ('received','accepted','scored','finalized','unfinalized')]],
                    [activity_width]*5)]
    if state.summary_available:
        delivery = f"scores.csv CLOSED | summary.json SAVED | diagnostics {'FAILED' if state.presentation_error else 'SAVED' if state.persisted else 'PENDING'}"
    else:
        delivery = 'scores.csv '+('WRITING' if c and c['finalized'] else 'OPEN' if state.output else 'PENDING')+'  |  summary.json PENDING'
    tail = [theme.rule('OUTPUT DELIVERY'), theme.row(theme.ink(delivery, 'bad' if state.presentation_error else 'muted'))]
    tail += theme.wrapped(state.output_label+': '+state.host_output, 'normal') if state.host_output else [theme.row('Output location pending')]
    tail += [theme.rule(last=True)]
    if state.observer_code is not None:
        final_label = 'FAIL / PRESENTATION' if state.presentation_error else {0: 'COMPLETED / ALL SCORED', 3: 'COMPLETED WITH REJECTED RECORDS', 130: 'INTERRUPTED'}.get(state.final_code, 'FAILED')
        tail += [theme.ink(f'  {final_label} | Child {state.final_code} | Observer {state.observer_code}', role, True)]
    else:
        tail += [theme.ink('  Ctrl+C  Stop input and drain accepted work', 'muted')]
    # Prefer prominent three-line digits. Spend spare rows on actual events only.
    for large in (True, False):
        middle = cards(theme, c, large)
        fixed = len(header)+len(middle)+len(activity)+len(tail)+1
        capacity = min(len(state.recent), 5, max(1, height-1-fixed))
        events = list(state.recent)[-capacity:]
        events = [theme.row(theme.ink(event_text(e), 'bad' if 'fatal' in e or 'rejected' in e.lower() and 'startup' in e else 'warn')) for e in events]
        if not events:
            events = [theme.row(theme.ink('No recovery or rejection events reported.', 'muted'))]
        risk_lines = risk_panel(state.risk, theme, state.final_code in (0,3), top=state.final_code is not None)
        if height < 28 and state.final_code is None:
            counts='/'.join(str(state.risk.counts[band]) for band in risk.BANDS)
            rate=f'{state.risk.high_rate:.2%}' if state.risk.high_rate is not None else 'N/A'
            risk_lines=[theme.row(f'Risk /100 L/M/E/H {counts} | High rate {rate} | Max {risk.score(state.risk.maximum,4)}')]
        result = header+middle+activity+risk_lines+[theme.rule('RECENT EVENTS')]+events+tail
        if len(result) <= height-1 or not large:
            return result


def introduction(action, theme):
    modes = {'check': 'ARTIFACT VERIFICATION', 'demo': 'SYNTHETIC DEMONSTRATION', 'run': 'LIVE REPLAY'}
    lines = [theme.rule('FRAUD PIPELINE  /  '+modes[action], first=True)]
    if action == 'demo':
        lines += [theme.row(theme.ink('01  WHAT TO EXPECT', 'accent', True)),
                  *theme.wrapped('9 fictional cases | 1 clean | 4 recovered | 4 rejected'),
                  *theme.wrapped('Invalid records are intentional. Rejection is an expected record outcome, not a system crash.', 'warn'),
                  *theme.wrapped('Original pipeline exit 3 is expected; the demo verifier must pass.', 'muted')]
    else:
        lines += [theme.row(theme.ink('STARTING', 'accent', True)), theme.row('Loading the pretrained release and running original checks...')]
    return lines+[theme.rule(last=True)]


def verdict(theme, title, role, details):
    lines = [theme.rule('FINAL RESULT'), theme.row(theme.ink(title, role, True))]
    for detail in details:
        lines += theme.wrapped(detail, 'muted')
    return lines+[theme.rule(last=True)]


def report(action, result, lines, theme, child_code, observer_code, error, host_session, host_scores=None, host_summary=None, location_label='Host', risk_summary=None):
    """Render already-validated results after the diagnostic persistence attempt."""
    output = []
    if result is not None and action == 'check':
        runtime = result['runtime']
        rows = [('Runtime compatibility', f"Python {runtime['python']} / {runtime['system']} {runtime['machine']}"),
                ('Artifact integrity', 'Model, schema and implementation bindings matched'),
                ('Feature dimensions', f"{result['canonical_dimension']} canonical / {result['predictive_slots']} predictive / {result['transformed_dimension']} transformed"),
                ('Inference parity', f"Exact transforms; batch/single delta {risk.decimal(result['max_batch_single_difference'])}"),
                ('Fitted state', 'Unchanged; fitting APIs blocked'),
                ('Dependency isolation', f"{len(runtime['dependencies'])} pinned dependencies; training imports absent")]
        output += [theme.rule('FRAUD PIPELINE  /  ARTIFACT VERIFICATION', first=True),
                   theme.row('Release  '+result['release_id']), theme.rule('VERIFIED CHECKS')]
        for label, value in rows:
            if theme.width >= 90:
                output.append(theme.row(theme.ink('PASS', 'good', True)+'  '+fit(label, 24)+' '+value))
            else:
                output += [theme.row(theme.ink('PASS  '+label, 'good', True)), *theme.wrapped('      '+value, 'muted')]
    elif result is not None and action == 'demo':
        output += [theme.rule('02  CASE OUTCOMES', first=True)]
        rows = []
        for i, row in enumerate(result['scores']):
            rejected = row['status']=='failed'
            label = 'REJECTED*' if rejected else row['status'].upper()
            role = 'warn' if rejected or row['status']=='recovered' else 'good'
            score = risk.score(None if rejected else row['risk_score'])
            rows.append([theme.ink(f'{i+1:02} '+CASE_NAMES[i]), theme.ink(label, role, True),
                         theme.ink(score+' '+risk.level(None if rejected else row['risk_score']), risk.role(None if rejected else row['risk_score']))])
        if theme.width >= 72:
            output += theme.table(['CASE', 'OUTCOME', 'RISK /100'], rows, [theme.width-36, 12, 16])
        else:
            for row in rows:
                output += [theme.row(row[0]), theme.row('  '+row[1]+'  |  score '+row[2])]
        output += theme.wrapped('* Intentional rejection (technical status: failed); no score.', 'muted')
    elif action == 'run':
        output += [theme.rule('REPLAY SUMMARY', first=True)]
        for line in lines:
            if line.startswith(('COMPLETED', 'INTERRUPTED', 'FAILED', 'Output:', 'Delivery:', 'Recent events')) or line.startswith('  '):
                continue
            output += theme.wrapped(line)
        if host_scores:
            output += theme.wrapped('Scores: '+host_scores)
        if host_summary:
            output += theme.wrapped('Summary: '+host_summary)
        if risk_summary is not None:
            output += risk_panel(risk_summary, theme, final=child_code in (0,3) and not error, top=True)
            output += theme.wrapped('Illustrative risk bands; no calibrated probability or confirmed fraud count. Risk level is separate from input quality.', 'muted')
    else:
        output += [theme.rule('EXECUTION RESULT', first=True)]
        for line in lines:
            output += theme.wrapped(line)
    if error:
        title, role = 'FAIL  /  PRESENTATION', 'bad'
        details = [error, f'Original child exit {child_code}; observer exit {observer_code}.']
    elif child_code == 130:
        title, role = 'INTERRUPTED', 'warn'
        details = [f'Original child exit 130; observer exit {observer_code}. Accepted work drained where possible.']
    elif observer_code not in (0, 3):
        title, role = 'FAIL  /  EXECUTION', 'bad'
        details = [f'Original child exit {child_code}; observer exit {observer_code}. Inspect original diagnostics.']
    else:
        title, role = ('PASS  /  DEMONSTRATION VERIFIED', 'good') if action=='demo' else ('PASS  /  ARTIFACT VERIFIED', 'good') if action=='check' else ('COMPLETED WITH EXPECTED REJECTIONS', 'warn') if child_code==3 else ('COMPLETED  /  ALL RECORDS SCORED', 'good')
        details = [f'Original child exit {child_code}; observer exit {observer_code}. Diagnostics saved.']
        if action == 'demo':
            details = ['5 genuine scores; 4 intentional rejections. Original assertions passed.',
                       'Inner pipeline exit 3 (expected); verifier exit 0; observer exit 0. Diagnostics saved.']
    details += [location_label+' diagnostics: '+host_session]
    return output+verdict(theme, title, role, details)
