"""Unified opt-in interview demonstration. No ML imports in the renderer process."""
import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import csv
import errno
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
import uuid

from fraud_pipeline import presentation_view as view
from fraud_pipeline.terminal import Display, Events, State, forward, safe, summary_report
from fraud_pipeline.terminal_risk import ScoreTail


class EvidenceEvents(Events):
    """Retry transient bind-mount reads for at most 1s, without advancing offsets.

    Docker Desktop can return ENODATA while a Windows-hosted file grows. A persistent
    read fault still fails presentation; it never produces a successful empty capture.
    """
    def __init__(self, path):
        super().__init__(path)
        self.retries=0

    def read(self):
        deadline=time.monotonic()+1
        while True:
            try: return super().read()
            except OSError as failure:
                if failure.errno not in (errno.EAGAIN,errno.ENODATA) or time.monotonic()>=deadline: raise
                self.retries+=1; time.sleep(.02)


class MonitoringState:
    """Fixed-size presentation state; disk evidence remains independently inspectable."""
    def __init__(self, synthetic=False, expected=None):
        self.mode = 'SYNTHETIC DEMO' if synthetic else 'ACTUAL STREAM'
        self.reference_kind = 'synthetic_demo' if synthetic else 'private_training_reference'
        self.core = State(self.mode, expected)
        self.high = self.recurring = self.evaluated = self.rows = self.checks = self.warning_checks = self.candidates = 0
        self.drivers = Counter({name:0 for name in view.GROUPS})
        self.recurring_drivers = Counter({name:0 for name in view.GROUPS})
        self.recurring_recent = deque(maxlen=3)
        self.recent = deque(maxlen=5); self.warned = deque(maxlen=4)
        self.status = 'PREPARING'; self.role = 'accent'; self.error = None
        self.complete = False
        self.elapsed = 0.

    def observe(self, row):
        if row.get('event') != 'presentation_observation': return
        if row['record_index'] != self.rows+1:
            raise ValueError('Presentation observation order or coverage mismatch.')
        self.rows += 1
        novelty = row.get('novelty')
        if novelty:
            self.evaluated += 1
            if novelty['high']:
                self.high += 1; self.drivers[novelty['driver']] += 1
                self.recurring += bool(row.get('pattern', {}).get('recurring'))
                if row.get('pattern', {}).get('recurring'):
                    self.recurring_drivers[novelty['driver']] += 1
                    self.recurring_recent.append({k:v for k,v in row.items() if k!='monitor'})
                # Avoid retaining full population metric reports in individual history.
                self.recent.append({k:v for k,v in row.items() if k!='monitor'})
        if row.get('monitor'):
            self.checks += 1
            self.candidates = len(view.candidate_metrics(row['monitor']))
            if row['monitor']['alerts']:
                self.warning_checks += 1; self.warned.append(row)


def read_json(path, limit=8_000_000):
    if path.stat().st_size > limit: raise ValueError('Presentation evidence exceeds read limit.')
    return json.loads(path.read_text(encoding='utf-8'))


def evidence_rows(session):
    with (session/'observations.jsonl').open(encoding='utf-8') as handle:
        for line in handle:
            if len(line) > 65536: raise ValueError('Presentation evidence line exceeds read limit.')
            yield json.loads(line)


def observation(session, index):
    for row in evidence_rows(session):
        if row['record_index'] == index: return row
    raise ValueError('That record was not captured in this run.')


def high_neighbor(session, current, direction=1):
    first = last = previous = following = None
    for row in evidence_rows(session):
        if not row.get('novelty', {}).get('high'): continue
        index = row['record_index']
        first = first if first is not None else index; last = index
        if index < current: previous = index
        if index > current and following is None: following = index
    return (following if following is not None else first) if direction>0 else (previous if previous is not None else last)


def support_rows(session):
    """First three occurrences per fixed source signature, not identities or clusters."""
    counts = Counter()
    for row in evidence_rows(session):
        p = row.get('pattern')
        if p and counts[p['signature']] < 3:
            counts[p['signature']] += 1
            yield row


def finalized_row(session, row):
    # Join the advisory to the actual primary ledger by logical record index.
    # This is deliberate even after an interrupted/failing run.
    path = session/'run/scores.csv'
    if not path.exists(): return False
    with path.open(encoding='utf-8', newline='') as handle:
        for item in csv.DictReader(handle):
            if int(item['record_index']) == row['record_index']:
                expected = row['risk_score']
                actual = float(item['risk_score']) if item['risk_score'] else None
                return item['status'] == row['quality'] and actual == expected
    return False


class Screen:
    def __init__(self, plain=False, ascii=False):
        self.interactive = sys.stdin.isatty() and sys.stdout.isatty()
        self.display = Display(sys.stdout, 'plain' if plain else 'auto')
        self.plain = plain; self.ascii = ascii
        self.needs_clear = True
        self.refresh()

    def refresh(self):
        size = shutil.get_terminal_size((100, 36))
        if self.interactive:
            try:
                current = os.get_terminal_size(sys.stdout.fileno())
                if current.columns > 0 and current.lines > 0: size = current
            except (AttributeError, OSError, ValueError):
                pass
        self.height = size.lines
        width = max(40, min(110, size.columns-1))
        self.live = self.interactive and not self.plain and not os.environ.get('NO_COLOR') and os.environ.get('TERM','dumb') != 'dumb' and width>=76 and size.lines>=28
        self.theme = view.Theme(width, self.live)
        try: '╭━█'.encode(sys.stdout.encoding or 'utf-8'); unicode = not self.ascii
        except UnicodeError: unicode = False
        self.theme.unicode = unicode and self.live

    def show(self, lines):
        if self.live and len(lines)>self.height-2:
            # An over-height frame must use scrollback, never cursor-rewind past
            # the visible terminal. Color/Unicode capabilities do not disappear
            # when cursor-rewind becomes unsafe. The frame is already rendered.
            self.live=False
            if self.needs_clear or self.display.lines:
                self.display.write('\x1b[2J\x1b[H')
                self.display.lines=0; self.needs_clear=False
        if not self.theme.unicode:
            lines=[view.ascii_art(line) for line in lines]
        if self.live:
            # Stay on the normal screen: the completed dashboard survives exit.
            if self.needs_clear:
                self.display.write('\x1b[2J\x1b[H')
                self.display.lines=0; self.needs_clear=False
            self.display.paint(lines)
        else: self.display.write('\n'.join(lines)+'\n')

    def prompt(self, label='demo> '):
        try: value = input(label).strip().lower()
        except (EOFError, KeyboardInterrupt): return 'q'
        self.display.lines = 0  # input may have scrolled; never move into earlier output.
        self.needs_clear = True
        self.refresh()
        return value


def validate_runtime(model_dir):
    manifest = read_json(model_dir/'manifest.json')
    if manifest.get('release_id') != 'ua-major-i00-v1':
        raise ValueError('Interview dashboards require ua-major-i00-v1. Use original commands for other artifacts.')
    expected = manifest['runtime']
    actual = {'python':platform.python_version(), 'system':platform.system(), 'machine':platform.machine(),
              'dependencies':{name:version(name) for name in expected['dependencies']}}
    if actual != expected:
        raise ValueError('Image runtime differs from the pinned model. Build the serving target; see docs/demo.md.')


def fresh_session(args, action, synthetic):
    root = args.output_root.resolve(); model = args.model_dir.resolve(); source = args.input.resolve()
    if root == model or model in root.parents or root in model.parents or root == source or root in source.parents:
        raise ValueError('Output directory overlaps a protected model or input path.')
    root.mkdir(parents=True, exist_ok=True)
    session = root/('demo-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8])
    session.mkdir()
    return session


def child_command(args, action, session, synthetic):
    command = [sys.executable, '-m', 'fraud_pipeline.presentation_worker', action,
               '--session',str(session),'--model-dir',str(args.model_dir),'--input',str(args.input)]
    if synthetic: command += ['--synthetic']
    if action=='explain': command += ['--records',args.records]
    if not synthetic and action=='monitoring':
        command += ['--profile-dir',str(args.profile_dir),'--profile-manifest-sha256',args.profile_manifest_sha256,'--reference-id',args.reference_id]
    if args.replay_rate is not None: command += ['--replay-rate',str(args.replay_rate)]
    return command


def load_monitoring(session, meta):
    state = MonitoringState(meta['synthetic'], meta.get('expected'))
    if (session/'observations.jsonl').exists():
        for row in evidence_rows(session): state.observe(row)
    summary_path = session/'run/summary.json'
    if summary_path.exists():
        summary = read_json(summary_path)
        summary_report(summary, meta['child_exit'], state.core)
        state.core.release = summary['artifact']['release_id']
        if meta['complete'] and state.rows != summary['counters']['finalized']:
            raise ValueError('Saved presentation coverage differs from the finalized ledger.')
        ScoreTail(session/'run/scores.csv').drain(state.core.risk, final=True)
        state.core.risk.reconcile(summary['counters'])
    state.complete = meta['complete']; state.error = meta.get('error')
    state.status = 'COMPLETE / SAVED' if state.complete else 'INTERRUPTED / PARTIAL' if meta['child_exit']==130 else 'FAILED / INCOMPLETE'
    state.role = 'good' if state.complete else 'warn' if meta['child_exit']==130 else 'bad'
    state.elapsed = meta.get('elapsed_observer_seconds', 0.)
    return state


def execute(args, action, screen, synthetic=False):
    if action=='monitoring' and not synthetic and not all((args.profile_dir,args.profile_manifest_sha256,args.reference_id)):
        raise ValueError('Private reference is not configured. Set profile_dir, profile_manifest_sha256 and reference_id in .demo.local.json (Windows) or .demo.local.env (WSL).')
    if not synthetic and not args.input.is_file():
        raise ValueError('Input is missing. Place the supplied stream_sessions.csv in data/ or configure input_file.')
    session = fresh_session(args, action, synthetic)
    expected = 265 if synthetic else None
    if action=='monitoring' and not synthetic:
        with args.input.open(encoding='utf-8',newline='') as handle:
            rows = csv.reader(handle, strict=True); next(rows); expected = sum(1 for _ in rows)
    state = MonitoringState(synthetic, expected)
    meta = {'format':'fraud.presentation.session.v1','action':action,'synthetic':synthetic,'expected':expected,
            'complete':False,'child_exit':None,'error':None,'child_reaped':False,'signal_forwarded':False}
    child = None; seen_signal = [None]; previous = {}; readers = {}; started = time.monotonic(); last = -10; error = None
    risk_tail = ScoreTail(session/'run/scores.csv')
    def drain():
        for filename, consume in [('stderr.jsonl',state.core.consume),('observations.jsonl',state.observe)]:
            if (session/filename).exists():
                reader = readers.setdefault(filename, EvidenceEvents(session/filename))
                for _ in range(256):
                    batch, more = reader.read()
                    for event in batch: consume(event)
                    if not more: break
                else: raise ValueError('Presentation diagnostics exceed bounded catch-up.')
        if action=='monitoring' and state.core.risk_error is None:
            try: risk_tail.drain(state.core.risk)
            except Exception as failure:
                # Capture failure is reported after the worker finishes. Do not
                # stop, pause or change the inference worker for this new view.
                state.core.risk_error = safe(failure)
    try:
        for number in (signal.SIGINT,signal.SIGTERM):
            previous[number] = signal.signal(number, lambda number,_: seen_signal.__setitem__(0,number))
        with (session/'stdout.log').open('xb') as stdout, (session/'stderr.jsonl').open('xb') as stderr:
            child = subprocess.Popen(child_command(args,action,session,synthetic),stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,start_new_session=True)
            (session/'child.json').write_text(json.dumps({'pid':child.pid}),encoding='utf-8')
            deadline = None
            while child.poll() is None:
                if seen_signal[0] is not None and not meta['signal_forwarded']:
                    forward(child, seen_signal[0]); meta['signal_forwarded']=True; deadline=time.monotonic()+30
                if deadline and time.monotonic()>=deadline:
                    forward(child,signal.SIGKILL); raise TimeoutError('Worker exceeded 30s cooperative cleanup grace.')
                drain()
                now = time.monotonic()
                state.elapsed = now-started
                if now-last >= (.25 if screen.live else 5):
                    last=now
                    if action=='monitoring' and screen.live:
                        state.status='REPLAYING' if state.rows else 'PREPARING / VALIDATING'
                        screen.show(view.monitoring_dashboard(state,screen.theme,screen.height))
                    elif action=='monitoring':
                        c=state.core.counters
                        from fraud_pipeline.terminal_risk import score
                        rate=f'{state.core.risk.high_rate:.2%}' if state.core.risk.high_rate is not None else 'N/A'
                        screen.display.write(f"Monitoring | {state.rows:,} advisory observations | genuine scores {c['scored'] if c else '--'} | high novelty {state.high:,} | recurring {state.recurring:,} | warning checks {state.warning_checks}\n"
                            f"Risk /100 | scored {state.core.risk.scored:,} | HIGH RISK {state.core.risk.high:,} ({rate}) | Max {score(state.core.risk.maximum,4)}\n")
                    elif last-started<1:
                        screen.show([screen.theme.rule('PREPARING MULTI-SESSION EXPLANATIONS',first=True),
                            *screen.theme.wrapped('Loading one model; selecting genuine scored observations. Full precision evidence stays private.'),screen.theme.rule(last=True)])
                time.sleep(.05)  # parent polling only; never pace the worker
            raw_code=child.wait(); code=raw_code if raw_code>=0 else 128-raw_code
            drain(); meta['child_exit']=code
        if action=='monitoring' and (session/'run/summary.json').exists():
            summary=read_json(session/'run/summary.json'); summary_report(summary,code,state.core)
            extension=read_json(session/'run/extensions_summary.json')
            if extension['failures'] or extension['disabled']:
                raise ValueError('Optional diagnostics incomplete; primary result retained. Inspect extensions_summary.json locally.')
            if not extension['novelty_fitted_state_unchanged'] or not extension['monitor_reference_unchanged']:
                raise ValueError('Reference-state verification failed.')
            if state.rows != extension['rows'] or state.rows != summary['counters']['finalized']:
                raise ValueError('Advisory/primary coverage mismatch; terminal delivery is not established.')
            if state.core.risk_error:
                raise ValueError('Risk capture incomplete: '+state.core.risk_error)
            risk_tail.drain(state.core.risk, final=True)
            state.core.risk.reconcile(summary['counters'])
            meta['complete']=code in (0,3)
        elif action=='explain' and code==0:
            evidence=read_json(session/'explanations.json')
            if not evidence['fitted_state_unchanged'] or not evidence['records']:
                raise ValueError('Explanation evidence is incomplete.')
            meta['complete']=True
        if not meta['complete'] and code!=130:
            raise ValueError('Worker failed before complete verified evidence. See private stderr.jsonl; no synthetic fallback was used.')
    except Exception as failure:
        error=safe(failure,500)
        import traceback
        (session/'observer-error.log').write_text(traceback.format_exc(),encoding='utf-8')
    finally:
        if child is not None and child.poll() is None:
            forward(child,signal.SIGTERM)
            try: child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                forward(child,signal.SIGKILL); child.wait(timeout=5)
        for number,handler in previous.items(): signal.signal(number,handler)
        meta['child_reaped']=child is None or child.poll() is not None
        if child is not None:
            meta['child_exit']=child.returncode if child.returncode>=0 else 128-child.returncode
        meta['error']=error; meta['complete']=meta['complete'] and error is None
        meta['elapsed_observer_seconds']=time.monotonic()-started
        meta['transient_read_retries']=sum(reader.retries for reader in readers.values())
        meta['exit_code']=1 if error else 0 if meta['complete'] else 130
        # Completion is displayed only after this write succeeds.
        (session/'presentation.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    if error:
        screen.show([screen.theme.rule('PRESENTATION INCOMPLETE',first=True),*screen.theme.wrapped(error,'bad'),
                     *screen.theme.wrapped(f"Primary child exit {meta['child_exit']}; presentation exit 1; diagnostics {session}",'muted'),screen.theme.rule(last=True)])
    elif action=='explain' and not meta['complete']:
        screen.show([screen.theme.rule('EXPLANATION INTERRUPTED',first=True),screen.theme.row('Partial diagnostics saved. No reconstruction verified.'),screen.theme.rule(last=True)])
    else: browse(session,meta,screen,args.no_interact or meta['exit_code']==130)
    return meta['exit_code']


def browse(session,meta,screen,no_interact=False):
    screen.refresh()  # A window may have resized while the worker was preparing evidence.
    mode=meta['action']; selected=0; index=0; check=0
    if mode=='explain':
        data=read_json(session/'explanations.json'); data['synthetic']=meta['synthetic']
    else: state=load_monitoring(session,meta)
    current='risk' if mode=='monitoring' else 'overview'
    while True:
        if mode=='explain': lines=view.explain_dashboard(data,selected,screen.theme,screen.height)
        elif current=='risk': lines=view.risk_dashboard(state,screen.theme,screen.height)
        elif current=='row':
            row=observation(session,index)
            lines=view.observation_detail(row,screen.theme,finalized_row(session,row))
        elif current=='warning':
            row=next((row for row in evidence_rows(session) if row.get('monitor',{}).get('check')==check),None)
            lines=view.monitoring_event(row,screen.theme) if row else view.monitoring_dashboard(state,screen.theme,screen.height)
        elif current=='support':
            lines=view.support_dashboard(list(support_rows(session)),state.drivers,state.recurring_drivers,screen.theme)
        else: lines=view.monitoring_dashboard(state,screen.theme,screen.height)
        screen.show(lines)
        if no_interact or not screen.interactive: return
        command=screen.prompt()
        if command in ('b','q'): return
        try:
            if mode=='explain':
                if command in ('n','p'): selected=(selected+(1 if command=='n' else -1))%len(data['records'])
                elif command.startswith('row '): selected=next(i for i,r in enumerate(data['records']) if r['record_index']==int(command[4:]))
            elif command in ('n','p'):
                found=high_neighbor(session,index,1 if command=='n' else -1)
                if found is not None: index=found; current='row'
            elif command.startswith('row '): index=int(command[4:]); observation(session,index); current='row'
            elif command=='o': current='overview'
            elif command=='v': current='risk'
            elif command=='r': current='support'
            elif command=='w':
                check=check%state.checks+1 if state.checks else 0; current='warning'
                # Prioritize emitted warnings, then allow inspecting every check with check N.
                for row in evidence_rows(session):
                    if row.get('monitor',{}).get('check',0)>=check and row.get('monitor',{}).get('alerts'):
                        check=row['monitor']['check']; break
            elif command.startswith('check '): check=int(command[6:]); current='warning'
        except (ValueError,StopIteration):
            screen.show(screen.theme.wrapped('Selection unavailable. Use n/p, row INDEX, check NUMBER or o.','warn'))


def inspect(args,screen):
    sessions=[]
    for path in sorted(args.output_root.glob('demo-*/presentation.json'),reverse=True):
        try:
            meta=read_json(path)
            if (meta.get('format')=='fraud.presentation.session.v1' and meta['child_reaped'] and not meta.get('error')
                    and (meta['action']=='monitoring' or meta['complete'])):
                sessions.append((path.parent,meta))
        except (OSError,ValueError,KeyError): continue
    if not sessions: raise ValueError('No completed or partial A24 results found. Run monitoring, synthetic or explain first.')
    # Completed results come first; retain access to older runs after many demos.
    # Only one page is rendered, independently of the bounded live replay state.
    sessions.sort(key=lambda item:not item[1]['complete'])
    chosen=0
    if screen.interactive and not args.no_interact:
        page=0; page_size=12; pages=(len(sessions)+page_size-1)//page_size
        while True:
            t=screen.theme
            lines=[t.rule(f'INSPECT PREVIOUS RESULTS  /  {page+1} OF {pages}',first=True)]
            start=page*page_size
            for i,(path,meta) in enumerate(sessions[start:start+page_size],start+1):
                lines += t.wrapped(f"{i:>2}  {'SYNTHETIC' if meta['synthetic'] else 'PRIVATE'} {meta['action']}  |  {'complete' if meta['complete'] else 'partial'}  |  {path.name}")
            lines += [t.rule(last=True)]+view.controls(t,'n/p Page | result NUMBER | b Back')
            screen.show(lines); value=screen.prompt(f'Result [{start+1}] / n/p / b> ')
            if value in ('b','q'): return 0
            if value in ('n','p'):
                page=(page+(1 if value=='n' else -1))%pages; continue
            try: chosen=int(value or str(start+1))-1
            except ValueError: raise ValueError('Choose a displayed result number.')
            if not 0<=chosen<len(sessions): raise ValueError('Choose a displayed result number.')
            break
    session,meta=sessions[chosen]
    if meta.get('error'): raise ValueError('That presentation is incomplete: '+meta['error'])
    browse(session,meta,screen,args.no_interact)
    return 0


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',default='menu',choices=('menu','monitoring','synthetic','explain','inspect'))
    p.add_argument('records',nargs='?',default='representative')
    p.add_argument('--input',type=Path,default=Path('/input/stream.csv'))
    p.add_argument('--model-dir',type=Path,default=Path('/models'))
    p.add_argument('--output-root',type=Path,default=Path('/outputs'))
    p.add_argument('--profile-dir',type=Path); p.add_argument('--profile-manifest-sha256'); p.add_argument('--reference-id')
    p.add_argument('--synthetic',action='store_true');p.add_argument('--plain',action='store_true');p.add_argument('--ascii',action='store_true')
    p.add_argument('--no-interact',action='store_true');p.add_argument('--replay-rate',type=float)
    args=p.parse_args(argv); screen=Screen(args.plain,args.ascii)
    try:
        validate_runtime(args.model_dir)
        if args.action!='menu':
            return inspect(args,screen) if args.action=='inspect' else execute(args,'monitoring' if args.action=='synthetic' else args.action,screen,args.action=='synthetic' or args.synthetic)
        if not screen.interactive: raise ValueError('Interactive menu requires a terminal. Use demo synthetic, monitoring, explain or inspect for redirected output.')
        while True:
            screen.show(view.menu(screen.theme)); choice=screen.prompt('Choose 1-5> ')
            if choice in ('5','q','b'): return 0
            try:
                if choice=='4': inspect(args,screen)
                elif choice in ('1','2','3'): execute(args,'explain' if choice=='2' else 'monitoring',screen,choice=='3')
            except (ValueError,OSError) as failure:
                screen.show(screen.theme.wrapped(safe(failure,500),'bad'))
                screen.prompt('Enter to return to menu> ')
    except (ValueError,OSError,KeyError) as failure:
        print('Demo: '+safe(failure,500),file=sys.stderr); return 2
    except KeyboardInterrupt: return 130
    finally:
        if screen.theme.color:
            try: screen.display.write('\x1b[0m\x1b[?25h')
            except OSError: pass


if __name__=='__main__': raise SystemExit(main())
