"""Compact, pure standard-library panels. All values arrive from captured evidence."""
import math
import textwrap
from fraud_pipeline.terminal_view import Theme, columns, fit, DIGITS, risk_panel, duration, ascii_art
from fraud_pipeline import terminal_risk as risk_display

GROUPS = ('structured_numeric', 'sensor', 'timestamp', 'permissions', 'structured_categorical', 'ua_version')
LABELS = dict(zip(GROUPS, ('Numeric', 'Sensor', 'Timestamp', 'Permissions', 'Categories', 'UA version')))


def controls(theme, text):
    return [theme.ink(line, 'muted') for line in textwrap.wrap(text, theme.width-2)]


def bar(value, maximum, width, unicode=True):
    n = round(width*value/maximum) if maximum else 0
    if value>0: n=max(1,n)
    return ('█' if unicode else '#')*n + ' '*(width-n)


def risk(value):
    return risk_display.score(value)


def signed(theme, name, value, maximum, span):
    n = min(span, max(1, round(span*abs(value)/maximum))) if value else 0
    block = '━' if theme.unicode else '='
    left = ' '*(span-n)+block*n if value < 0 else ' '*span
    right = block*n+' '*(span-n) if value > 0 else ' '*span
    return fit(name, 13)+' '+theme.ink(left, 'accent')+theme.ink('│' if theme.unicode else '|', 'muted')+theme.ink(right, 'warn')+f' {value:+.6f}'


def feature_label(name):
    for prefix, tag in (('value__', 'V:'), ('missing__', 'M:'), ('category__', 'C:')):
        if name.startswith(prefix): return tag+name[len(prefix):].replace('__', '=')
    return name


def explain_dashboard(data, selected, theme, height=40):
    records = data['records']; record = records[selected]
    compact = theme.width < 80 or height < 34
    dense = height < 36 and theme.width >= 100
    lines = [theme.rule('MULTI-SESSION EXPLAINABILITY', first=True),
             theme.row(theme.ink(data['release_id']+'  /  Logistic Regression', bold=True),
                       theme.ink('SYNTHETIC' if data.get('synthetic') else 'PRIVATE', 'muted'))]
    comparison = 'COMPARE  /  MINIMUM - LOWER MEDIAN - MAXIMUM' if dense and data['selection']=='representative' else 'COMPARE PREDICTIONS  /  '+data['selection'].upper()
    lines += [theme.rule(comparison)]
    size = 3 if compact else 5
    start = max(0, min(selected-size//2, len(records)-size))
    widths = [7, 10, 9, 10, max(10, (theme.width-61)//2), max(10, (theme.width-61)//2), 5]
    if theme.width < 80:
        widths = [6, 9, 8, 10, 5] if theme.width>=60 else [6, 8, 10, 5]
        headings = ['ROW', 'QUALITY', 'RISK/100', 'LEVEL', 'EXACT'] if theme.width>=60 else ['ROW', 'RISK/100', 'LEVEL', 'EXACT']
    else: headings = ['ROW', 'QUALITY', 'RISK/100', 'LEVEL', 'STRONGEST +', 'STRONGEST -', 'EXACT']
    rows = []
    for item in records[start:start+size]:
        groups = item.get('groups', {})
        positive = max(((g,v) for g,v in groups.items() if v>0), key=lambda x:x[1], default=None)
        negative = min(((g,v) for g,v in groups.items() if v<0), key=lambda x:x[1], default=None)
        short = dict(zip(GROUPS, ('Numeric','Sensor','Time','Perms','Category','UA')))
        direction = lambda pair: '--' if pair is None else (LABELS if theme.width>=100 else short)[pair[0]]+f' {pair[1]:+.3f}'
        exact = 'OK' if (item.get('reconstruction') or {}).get('verified') else 'N/A'
        band = risk_display.level(item['risk_score'])
        band = 'HIGH RISK' if band=='HIGH' else band
        row = [('>' if item is record else ' ')+str(item['record_index']), item['status'],
               theme.ink(risk(item['risk_score']), risk_display.role(item['risk_score']), band=='HIGH RISK'),
               theme.ink(band, risk_display.role(item['risk_score']), True),
               direction(positive), direction(negative), theme.ink(exact, 'good' if exact=='OK' else 'muted')]
        rows.append(row if theme.width >= 80 else row[:4]+row[-1:] if theme.width>=60 else [row[0],row[2],row[3],row[-1]])
    lines += theme.table(headings, rows, widths)
    if theme.width < 80:
        for item in records[start:start+size]:
            groups = item.get('groups', {})
            pos=max(((g,v) for g,v in groups.items() if v>0),key=lambda x:x[1],default=None)
            neg=min(((g,v) for g,v in groups.items() if v<0),key=lambda x:x[1],default=None)
            lines += theme.wrapped(f"row {item['record_index']} {item['status']}: strongest + {direction(pos)} | - {direction(neg)}",'muted')
    if data['selection'] == 'representative' and not dense:
        lines += theme.wrapped('Selection: minimum, lower median, maximum genuine score; separate from illustrative risk bands.', 'muted')
    lines += [theme.rule('ROW '+str(record['record_index'])+'  /  SELECTED DETAIL')]
    if record['risk_score'] is None:
        lines += theme.wrapped('FAILED input quality: no genuine score or fitted-model reconstruction.', 'warn')
        lines += theme.wrapped(', '.join(record.get('issue_codes', [])), 'muted')
    else:
        if theme.width >= 100:
            lines += [theme.row(theme.ink('RISK  '+risk(record['risk_score'])+'/100  '+('HIGH RISK' if risk_display.level(record['risk_score'])=='HIGH' else risk_display.level(record['risk_score'])), risk_display.role(record['risk_score']), True),
                                f"Logit {record['logit']:+.6f}  |  Intercept {record['intercept']:+.6f}")]
        else:
            lines += theme.wrapped('RISK '+risk(record['risk_score'])+'/100 | '+('HIGH RISK' if risk_display.level(record['risk_score'])=='HIGH' else risk_display.level(record['risk_score'])), risk_display.role(record['risk_score']))
            lines += theme.wrapped(f"Logit {record['logit']:+.6f} | Intercept {record['intercept']:+.6f}")
        groups = record['groups']; maximum = max(map(abs, groups.values())) or 1
        span = max(4, min(25, (theme.width-33)//2))
        lines += [theme.row(signed(theme, LABELS[g], groups[g], maximum, span)) for g in GROUPS]
        positive = sorted((t for t in record['contributions'] if t['logit_contribution']>0), key=lambda t:-t['logit_contribution'])[:3]
        negative = sorted((t for t in record['contributions'] if t['logit_contribution']<0), key=lambda t:t['logit_contribution'])[:3]
        lines += [theme.rule('TOP TERMS  /  + increases (left), - decreases (right)  /  V numeric M missing C one-hot' if dense else 'TOP TERMS  /  V numeric   M missing indicator   C one-hot')]
        def term(items, i, width):
            if i >= len(items): return fit('--', width)
            t = items[i]
            return fit(feature_label(t['feature']), max(4,width-11))+f" {t['logit_contribution']:+.5f}"
        half = (theme.width-8)//2
        if theme.width >= 76:
            if not dense:
                lines += [theme.row(theme.ink(fit('POSITIVE / increases logit', half), 'warn')+'  '+theme.ink('NEGATIVE / decreases logit', 'accent'))]
            lines += [theme.row(theme.ink(term(positive,i,half), 'warn')+'  '+theme.ink(term(negative,i,half), 'accent')) for i in range(3)]
        else:
            lines += [theme.row(theme.ink('+ '+term(positive,i,theme.width-8), 'warn')) for i in range(3)]
            lines += [theme.row(theme.ink('- '+term(negative,i,theme.width-8), 'accent')) for i in range(3)]
        r = record['reconstruction']
        lines += [theme.rule('RECONSTRUCTION  /  '+('VERIFIED' if r['verified'] else 'UNVERIFIED'))]
        lines += theme.wrapped(f"Intercept {record['intercept']:+.9f} + sum {r['contribution_sum']:+.9f} = logit {record['logit']:+.9f}")
        if dense:
            lines += theme.wrapped(f"100 x sigmoid(logit) = {risk(r['reconstructed_score'])} points | raw rtol=atol=0.000000000001", 'good')
        else:
            lines += theme.wrapped(f"100 x sigmoid(logit) = {risk(r['reconstructed_score'])} risk points (rounded display)", 'good')
            lines += theme.wrapped('Full-precision raw reconstruction verified | rtol=atol=0.000000000001', 'good')
    lines += theme.wrapped('Exact fitted-model attribution in logit space, not causal explanation.', 'muted')
    lines += theme.wrapped('Clean indicates input quality, not legitimacy. Groups use SUM; all 141 terms are saved in JSON.', 'muted')
    lines += theme.wrapped('Risk bands are illustrative, not validated decision thresholds or calibrated probabilities.', 'muted')
    lines += [theme.rule(last=True)] + controls(theme, 'n/p Next/previous | row INDEX | b Back | q Exit')
    return lines


def driver_rows(state, theme):
    pairs = [(g, state.drivers[g]) for g in GROUPS]
    maximum = max(state.drivers.values(), default=0)
    half = (theme.width-8)//2
    def cell(pair):
        g, count = pair
        return fit(LABELS[g], 12)+' '+theme.ink(bar(count, maximum, max(3,half-20), theme.unicode), 'warn')+f' {count:>3}'
    if theme.width < 76:
        return [theme.row(fit(LABELS[g],12)+' '+theme.ink(bar(count,maximum,max(3,theme.width-25),theme.unicode),'warn')+f' {count:>3}') for g,count in pairs]
    return [theme.row(cell(pairs[i])+'  '+cell(pairs[i+3])) for i in range(3)]


def operational_header(state, theme):
    c = state.core.counters
    get = lambda key: f'{c[key]:,}' if c else '--'
    finalized = c['finalized'] if c else 0
    total = state.core.expected
    progress = f'{finalized:,} / {total:,}' if total is not None else f'{finalized:,} / unknown'
    fraction = min(1,finalized/total) if total else 0
    lines = [theme.rule('INTELLIGENT MONITORING  /  '+state.mode, first=True),
             theme.row(theme.ink(state.core.release, bold=True), theme.ink(state.status,state.role,True))]
    lines += theme.wrapped('Reference '+state.reference_kind, 'muted')
    lines += [theme.row(theme.ink(bar(fraction,1,max(4,theme.width-35),theme.unicode),'accent')+'  '+progress+' finalized')]
    prefix='' if state.complete else 'Pipeline snapshot | '
    lines += theme.wrapped(prefix+f"Received {get('received')} | Finalized {get('finalized')} | Scored {get('scored')}")
    lines += theme.wrapped(f"Clean {get('clean')} | Recovered {get('recovered')} | Failed {get('failed')}")
    elapsed=state.elapsed
    rate=f'{finalized/elapsed:.2f}' if elapsed>0 else '--'
    lines += theme.wrapped(f"Elapsed {duration(elapsed)} | Observed {rate}/s | Ledger "+('CLOSED | Summary SAVED' if state.complete else 'LIVE | Summary pending'),'muted')
    return lines


def risk_dashboard(state, theme, height=40):
    compact=height<28
    if compact:
        c=state.core.counters
        finalized=c['finalized'] if c else 0
        total=f'{state.core.expected:,}' if state.core.expected is not None else '?'
        rate=f'{finalized/state.elapsed:.2f}' if state.elapsed>0 else '--'
        lines=[theme.rule('FRAUD RISK  /  '+state.mode,first=True),
               theme.row(theme.ink(state.core.release,bold=True),theme.ink(state.status,state.role,True))]
        lines += theme.wrapped(f"{finalized:,}/{total} done | Clean{c['clean'] if c else 0:,} Rec{c['recovered'] if c else 0:,} Failed{c['failed'] if c else 0:,}")
        lines += theme.wrapped(duration(state.elapsed)+f' | {rate}/s | '+('CSV CLOSED | Summary SAVED' if state.complete else 'CSV LIVE | Summary pending'),'muted')
    else: lines=operational_header(state,theme)
    lines += risk_panel(state.core.risk,theme,final=state.complete,top=True,large=height>=36)
    lines += theme.wrapped('Illustrative bands; uncalibrated scores. HIGH RISK can be CLEAN or RECOVERED.' if compact else 'Risk bands are illustrative; no calibrated fraud probability or confirmed fraud count. HIGH RISK can be CLEAN or RECOVERED.','muted')
    if state.core.risk_error: lines += theme.wrapped('Risk capture incomplete: '+state.core.risk_error,'bad')
    lines += [theme.rule(last=True)]+controls(theme,'o Monitoring | v Risk | b Back | q Exit' if compact else 'v Risk summary | o Novelty / recurrence / distribution | n/p High novelty | b Back | q Exit')
    return lines


def monitoring_dashboard(state, theme, height=40):
    compact = height < 38 or theme.width < 80
    lines=operational_header(state,theme)
    lines += risk_panel(state.core.risk,theme)
    if state.core.risk_error: lines += theme.wrapped('Risk capture incomplete: '+state.core.risk_error,'bad')
    if height>=40 and state.core.risk.recent:
        row=state.core.risk.recent[-1]
        lines += theme.wrapped(f'NEW HIGH RISK | row {row.index} | {risk(row.score)}/100 | {row.session_id} | {row.status.upper()}','bad')
    lines += [theme.rule('01  GROUP-BALANCED NOVELTY  /  ADVISORY')]
    if not compact:
        lines += theme.wrapped('Canonical -> deviations -> 6 group MEANS -> novelty -> calibration rank','accent')
    rate=state.high/state.evaluated if state.evaluated else 0
    lines += theme.wrapped(f'High novelty {state.high:,}/{state.evaluated:,} evaluated ({rate:.2%}) | upper-tail <= 1%','warn')
    if compact:
        lines += theme.wrapped('Drivers: '+' | '.join(f'{LABELS[g]} {state.drivers[g]}' for g in GROUPS),'muted')
    else:
        lines += driver_rows(state,theme)
    lines += [theme.rule('02  RECURRING PATTERNS  /  AFTER HIGH NOVELTY')]
    lines += theme.wrapped('Matching dominant group | >=3 sessions + >=2 accounts | history 256 high-novelty observations','muted')
    lines += theme.wrapped(f'{state.recurring:,} recurring | {state.high-state.recurring:,} non-recurring high-novelty observations','warn')
    if state.recent and not compact:
        row=state.recurring_recent[-1] if state.recurring_recent else state.recent[-1]
        p=row.get('pattern')
        if p: lines += theme.wrapped(f"Latest: {LABELS[p['signature']]} | {p['sessions']} sessions / {p['accounts']} accounts | "+('RECURRING' if p['recurring'] else 'BUILDING SUPPORT'))
    lines += [theme.rule('03  DISTRIBUTION MONITORING  /  POPULATION LEVEL')]
    lines += theme.wrapped('Window 512 | Min 128 | Stride 128 | Consecutive 2 | Cooldown 4','muted')
    lines += theme.wrapped(f'{state.checks:,} checks | {state.warning_checks:,} emitted warning checks | {state.candidates} latest candidates','warn')
    if state.warned and not compact:
        m=state.warned[-1]['monitor']
        lines += theme.wrapped(f"Latest check {m['check']}: "+', '.join(m['alerts'][:3]))
    lines += theme.wrapped('Illustrative risk bands. Novelty and recurring signatures do not confirm fraud; distribution change does not establish predictive degradation.','muted')
    if state.error: lines += theme.wrapped(state.error,'bad')
    return lines+[theme.rule(last=True)]+controls(theme,'v Risk summary | o Overview | n/p High novelty | r Support | w Warnings | row INDEX | b Back | q Exit')


def observation_detail(row, theme, delivered=None):
    lines = [theme.rule('OBSERVATION '+str(row['record_index'])+'  /  NOVELTY -> RECURRENCE', first=True)]
    lines += theme.wrapped(f"Input quality {row['quality']}")
    lines += theme.wrapped(f"Risk {risk(row['risk_score'])}/100 | "+('HIGH RISK' if risk_display.level(row['risk_score'])=='HIGH' else risk_display.level(row['risk_score'])),risk_display.role(row['risk_score']))
    n, d = row.get('novelty'), row.get('novelty_diagnostic')
    if n and d:
        lines += theme.wrapped(f"Novelty percentile {n['percentile']:.3%} | Upper-tail rank {d['upper_tail_rank']:.4%}",'warn')
        lines += theme.wrapped(f"Overall novelty {d['score']:.6f} | "+('HIGH NOVELTY' if n['high'] else 'Below high-novelty criterion'))
        lines += [theme.rule('SIX SOURCE-GROUP MEANS  /  NOVELTY DEVIATIONS')]
        maximum = max(d['group_deviations'].values()) or 1
        for g in GROUPS:
            value = d['group_deviations'][g]
            lines += [theme.row(fit(LABELS[g],13)+' '+theme.ink(bar(value,maximum,max(5,theme.width-34),theme.unicode),'warn')+f' {value:.5f}')]
        lines += theme.wrapped('Group means -> equal mean = novelty score. These are deviations, separate from classifier contributions.', 'muted')
        lines += theme.wrapped('Upper-tail rank = (1 + calibration scores >= current) / (n + 1); ties are conservative. High novelty: rank <= 1%.', 'muted')
    else: lines += theme.wrapped('Novelty evidence unavailable for this observation.', 'muted')
    p = row.get('pattern')
    lines += [theme.rule('RECURRING SUPPORT AT THIS OBSERVATION')]
    if p:
        lines += [theme.row(f"{LABELS[p['signature']]}: {p['sessions']} matching sessions / {p['accounts']} distinct accounts"),
                  theme.row(theme.ink('RECURRING' if p['recurring'] else 'BUILDING SUPPORT', 'warn', True))]
    else: lines += [theme.row('Only high-novelty observations enter recurring-signature history.')]
    lines += theme.wrapped('Rule: >=3 sessions, >=2 accounts, last 256 high-novelty observations. Coarse signatures, not validated fraud clusters.', 'muted')
    lines += [theme.row(theme.ink('Primary CSV delivery: '+('verified for this row' if delivered else 'not asserted by advisory evidence'), 'good' if delivered else 'muted'))]
    lines += theme.wrapped('Risk, novelty and support above belong to the SAME logical record. No account/session identities are displayed.', 'muted')
    lines += [theme.rule(last=True)] + controls(theme, 'n/p High novelty | r Support walkthrough | w Warnings | o Overview | row INDEX | b Back | q Exit')
    return lines


def candidate_metrics(report):
    result = {}
    for name, m in report.get('metrics', {}).items():
        if (m['js'] >= .03 and (m['psi'] >= .2 or m['binned_ks'] >= .2)) or m['missing_delta'] >= .1 or m['unknown_rate'] >= .05:
            result[name] = m
    if any(value >= .1 for value in report.get('quality_delta', {}).values()):
        result['data_quality'] = report['quality_delta']
    return result


def monitoring_event(row, theme):
    m = row['monitor']; candidates = candidate_metrics(m)
    lines = [theme.rule('POPULATION CHECK '+str(m['check']), first=True),
             theme.row(f"Through row {row['record_index']} | Window {m['window_size']} | Eligible support {m['eligible_support']}"),
             theme.row(f"{len(candidates)} candidates | {len(m['alerts'])} emitted conditions | {m['suppressed']} cumulative cooldown suppressions"),
             *theme.wrapped('Candidates need 2 consecutive checks; each emitted condition then has a 4-check cooldown.', 'muted'),
             theme.rule('CONDITION / OBSERVED METRIC / THRESHOLD')]
    names = list(dict.fromkeys(m['alerts']+list(candidates)))[:5]
    for name in names:
        emitted = name in m['alerts']; value = candidates.get(name, m.get('metrics', {}).get(name, {}))
        lines += [theme.row(theme.ink(('EMITTED  ' if emitted else 'CANDIDATE  ')+name, 'warn' if emitted else 'accent', True))]
        if name == 'data_quality':
            detail = ' | '.join(f'{key} increase {v:.3f} >= 0.10' for key,v in value.items() if v >= .1)
        else:
            parts = []
            if value.get('js',0)>=.03 and (value.get('psi',0)>=.2 or value.get('binned_ks',0)>=.2):
                parts.append(f"JSD {value['js']:.3f} >= .03 AND "+(f"PSI {value['psi']:.3f} >= .20" if value['psi']>=.2 else f"binned CDF {value['binned_ks']:.3f} >= .20"))
            for key,label,limit in [('missing_delta','missing delta',.1),('unknown_rate','unseen rate',.05)]:
                if value.get(key,0)>=limit: parts.append(f'{label} {value[key]:.3f} >= {limit:.2f}')
            detail = ' | '.join(parts)
        lines += theme.wrapped(detail, 'muted')
    if not names: lines += [theme.row('No candidate conditions in this check.')]
    if len(candidates)>len(names): lines += [theme.row(f'{len(candidates)-len(names)} more candidate conditions retained in private JSONL.')]
    lines += theme.wrapped('Population-level reference change; neither concept drift nor predictive degradation.', 'muted')
    lines += [theme.rule(last=True)] + controls(theme, 'w Next check | check NUMBER | n/p High novelty | r Support | o Overview | b Back | q Exit')
    return lines


def support_dashboard(rows, drivers, recurring_drivers, theme):
    lines=[theme.rule('HIGH NOVELTY -> MATCHING SIGNATURE -> RECURRING',first=True)]
    if theme.width>=76:
        lines += theme.table(['ROW','SIGNATURE','SESSIONS','ACCOUNTS','STATE'],
            [[str(row['record_index']),LABELS[row['pattern']['signature']],str(row['pattern']['sessions']),
              str(row['pattern']['accounts']),theme.ink('RECURRING' if row['pattern']['recurring'] else 'BUILDING','warn' if row['pattern']['recurring'] else 'muted')]
             for row in rows],[7,13,9,9,12])
    else:
        for row in rows:
            p=row['pattern']
            lines += theme.wrapped(f"row {row['record_index']} | {LABELS[p['signature']]} | {p['sessions']} sessions / {p['accounts']} accounts")
            lines += theme.wrapped('RECURRING' if p['recurring'] else 'BUILDING SUPPORT','warn' if p['recurring'] else 'muted')
    lines += theme.wrapped('First three captured observations per signature. Support is measured at each observation; earlier flags are not retroactively relabeled.','muted')
    lines += theme.wrapped('>=3 matching high-novelty sessions AND >=2 accounts within the last 256 high-novelty observations. No account identities displayed.','muted')
    lines += [theme.rule('SIGNATURE TOTALS  /  RECURRING OBSERVATIONS')]
    for g in GROUPS:
        lines += theme.wrapped(f'{LABELS[g]:<13} {recurring_drivers[g]:>5} recurring / {drivers[g]:>5} high novelty')
    return lines+[theme.rule(last=True)]+controls(theme,'n/p High novelty | w Warnings | o Overview | b Back | q Exit')


def menu(theme):
    return [theme.rule('FRAUD PIPELINE  /  INTERVIEW DEMO', first=True),
            theme.row(theme.ink('Observe. Investigate. Explain.', 'accent', True)),
            theme.row('Pretrained Logistic Regression | opt-in presentation'), theme.rule('CHOOSE A WALKTHROUGH'),
            theme.row('1   Actual Stream Monitoring'), theme.row('2   Multi-session Explainability'),
            theme.row('3   Synthetic Monitoring Demo'), theme.row('4   Inspect Previous Results'),
            theme.row('5   Exit'), theme.rule(last=True), theme.ink('  Enter 1-5. Dashboards return here with b.', 'muted')]
