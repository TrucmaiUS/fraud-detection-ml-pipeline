"""Display boundaries, genuine-ledger aggregation and final-screen persistence."""
import csv
import io
import math
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from fraud_pipeline import terminal_risk as risk
from fraud_pipeline import terminal_view as view
from fraud_pipeline import presentation_view as presentation
from fraud_pipeline.presentation import MonitoringState, Screen, load_monitoring


@pytest.mark.parametrize('value,expected', [
    (None,'N/A'), ('','N/A'), (0,'0.00'), (math.nextafter(0,1),'<0.01'),
    (.0000001,'<0.01'), (.000099999,'<0.01'), (.0001,'0.01'),
    (.01939469256,'1.94'), (.199999999,'20.00'), (.8,'80.00'),
    (.999998321,'>99.99'), (math.nextafter(1,0),'>99.99'), (1,'100.00')])
def test_scaled_score_without_false_endpoints(value,expected):
    assert risk.score(value)==expected


@pytest.mark.parametrize('value,expected', [
    (None,'N/A'),(0,'0.0000'),(.0000001,'<0.0001'),(.999998321,'99.9998'),
    (math.nextafter(1,0),'>99.9999'),(1,'100.0000')])
def test_four_decimal_maximum(value,expected):
    assert risk.score(value,4)==expected


@pytest.mark.parametrize('value,band', [
    (0,'LOW'),(math.nextafter(.2,0),'LOW'),(.2,'MEDIUM'),
    (math.nextafter(.5,0),'MEDIUM'),(.5,'ELEVATED'),
    (.8,'ELEVATED'),(math.nextafter(.8,1),'HIGH'),(1,'HIGH'),(None,'N/A')])
def test_raw_thresholds_before_display_rounding(value,band):
    assert risk.level(value)==band
    assert risk.role(value)==risk.ROLES.get(band,'muted')


@pytest.mark.parametrize('invalid',[-.000001,1.000001,float('nan'),float('inf'),-float('inf')])
def test_invalid_scores_never_become_zero_or_missing(invalid):
    with pytest.raises(ValueError):risk.score(invalid)


def sample_summary():
    summary=risk.RiskSummary()
    values=[0,.199999999,.2,.499999,.5,.8,.80000000001,.9,.99,.99,1,.95,.94,None]
    for i,value in enumerate(values,1):
        summary.add(value,i,f'fictional-session-{i}', 'failed' if value is None else 'recovered' if i%2 else 'clean')
    return summary


def test_reconciled_genuine_counts_raw_order_and_status():
    summary=sample_summary()
    assert summary.scored==13 and summary.rows==14
    assert dict(summary.counts)=={'LOW':2,'MEDIUM':2,'ELEVATED':2,'HIGH':7}
    assert summary.high_rate==7/13 and summary.maximum==1
    assert [r.index for r in summary.top]==[11,9,10,12,13]
    assert [r.status for r in summary.top]==['recovered','recovered','clean','clean','recovered']
    summary.reconcile(dict(scored=13,finalized=14,clean=6,recovered=7))
    with pytest.raises(ValueError,match='reconcile'):
        summary.reconcile(dict(scored=14,finalized=14,clean=7,recovered=7))


def test_bounded_state_and_identity_sanitization():
    summary=risk.RiskSummary()
    for i in range(1,20001):summary.add(.9,i,'f'*1000+'\x1b\n','clean')
    assert summary.scored==20000 and len(summary.top)==5 and len(summary.recent)==3
    assert len(summary.counts)==4 and [r.index for r in summary.top]==[1,2,3,4,5]
    assert all(len(r.session_id)<=128 and '\x1b' not in r.session_id for r in summary.top)


def test_empty_stream_and_missing_are_not_zero_scores(tmp_path):
    file=tmp_path/'scores.csv';file.write_text(','.join(risk.FIELDS)+'\n')
    summary=risk.RiskSummary();risk.ScoreTail(file).drain(summary,final=True)
    summary.reconcile(dict(scored=0,finalized=0,clean=0,recovered=0))
    assert summary.maximum is None and summary.high_rate is None and summary.top==[]
    summary.add(None,1,'fictional-rejected','failed')
    assert summary.scored==0 and summary.rows==1 and summary.maximum is None
    text='\n'.join(view.risk_panel(summary,view.Theme(100,False),final=True,top=True))
    assert 'N/A' in text and 'No HIGH RISK' in text and 'FINAL RISK SUMMARY' in text


def ledger_bytes():
    stream=io.StringIO(newline='');writer=csv.writer(stream,lineterminator='\n')
    writer.writerow(risk.FIELDS)
    writer.writerows([
        [1,'fictional,"quoted"\nUnicode-\u03b1',.95,'clean','[]'],
        [2,'fictional-recovered',.8,'recovered','["fictional"]'],
        [3,'fictional-failed','','failed','[]'],
        [4,'fictional-high',.99,'recovered','[]']])
    return stream.getvalue().encode('utf-8')


def test_tail_is_incremental_and_handles_partial_utf8_multiline_quotes(tmp_path,monkeypatch):
    monkeypatch.setattr(risk,'CHUNK',256)
    file=tmp_path/'scores.csv';file.touch();tail=risk.ScoreTail(file);summary=risk.RiskSummary()
    payload=ledger_bytes()
    # Every byte boundary, including a split UTF-8 codepoint and quoted newline.
    for byte in payload:
        with file.open('ab') as handle:handle.write(bytes([byte]))
        tail.drain(summary)
        assert sum(summary.counts.values())==summary.scored
    tail.drain(summary,final=True)
    assert tail.offset==tail.bytes_read==len(payload)
    assert summary.rows==4 and summary.scored==3 and summary.high==2
    assert [r.index for r in summary.top]==[4,1]
    assert summary.top[1].session_id=='fictional,"quoted"?Unicode-\u03b1'
    assert summary.counts['ELEVATED']==1


def test_partial_row_never_contributes_and_bad_order_fails(tmp_path):
    file=tmp_path/'scores.csv';file.write_bytes((','.join(risk.FIELDS)+'\n1,fictional,.9,clean,[]').encode())
    tail=risk.ScoreTail(file);summary=risk.RiskSummary();tail.drain(summary)
    assert summary.scored==0
    with pytest.raises(ValueError,match='partial'):tail.drain(summary,final=True)
    with file.open('ab') as handle:handle.write(b'\n3,fictional,.9,clean,[]\n')
    with pytest.raises(ValueError,match='order'):tail.drain(summary)


def test_transient_windows_mount_read_keeps_exact_offset(tmp_path,monkeypatch):
    import errno
    file=tmp_path/'scores.csv';file.write_bytes(ledger_bytes())
    original=Path.open;calls=[]
    def transient(path,*args,**kwargs):
        if path==file and not calls:
            calls.append(1)
            raise OSError(errno.ENODATA,'fictional transient mount read')
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',transient)
    tail=risk.ScoreTail(file);summary=risk.RiskSummary();tail.drain(summary,final=True)
    assert calls==[1] and tail.bytes_read==file.stat().st_size and summary.scored==3


@pytest.mark.parametrize('width,height',[(110,48),(110,42),(99,36),(79,30),(59,24),(40,20)])
@pytest.mark.parametrize('color',[True,False])
def test_final_summary_all_bands_top_rows_no_scientific_clipping(width,height,color):
    state=MonitoringState(True,14);state.core.risk=sample_summary();state.complete=True
    state.core.release='ua-major-i00-v1';state.status='COMPLETE / SAVED';state.role='good'
    state.core.counters=dict(received=14,finalized=14,scored=13,clean=6,recovered=7,failed=1)
    theme=view.Theme(width,color);theme.unicode=color
    lines=presentation.risk_dashboard(state,theme,height)
    assert all(view.columns(line)<=width for line in lines)
    text='\n'.join(lines)
    assert 'FINAL RISK SUMMARY' in text and all(band in text for band in risk.BANDS)
    for record in state.core.risk.top:assert record.session_id in text
    assert 'CLEAN' in text and 'RECOVERED' in text and 'HIGH RISK' in text
    assert not re.search(r'\d\.\d+[eE][+-]\d',text)
    if not color:assert '\x1b' not in text


def test_short_terminal_final_summary_retained_in_normal_scrollback(monkeypatch):
    screen=Screen();screen.live=True;screen.height=20
    screen.theme=view.Theme(79,True);screen.theme.unicode=True
    output=io.StringIO();screen.display.write=output.write
    state=MonitoringState(True,14);state.core.risk=sample_summary();state.complete=True
    screen.show(presentation.risk_dashboard(state,screen.theme,screen.height))
    text=output.getvalue()
    assert not screen.live and '\x1b[32m' in text and 'FINAL RISK SUMMARY' in text
    assert '│' in text and '?' not in text and not re.search(r'\x1b\[[0-9]+F',text)
    assert all(record.session_id in text for record in state.core.risk.top)


@pytest.mark.parametrize('width,height',[(58,24),(59,24),(79,24),(99,30)])
def test_compact_summary_with_short_ids_fits_and_keeps_full_processing_status(width,height):
    state=MonitoringState(True,5);state.complete=True;state.status='COMPLETE / SAVED';state.role='good'
    state.core.release='ua-major-i00-v1';state.elapsed=10
    state.core.counters=dict(received=5,finalized=5,scored=5,clean=0,recovered=5,failed=0)
    for i in range(1,6):state.core.risk.add(.9,i,f'demo-{i}','recovered')
    lines=presentation.risk_dashboard(state,view.Theme(width,True),height)
    assert len(lines)<=height-2
    assert sum('RECOVERED' in line for line in lines)>=5
    assert all(view.columns(line)<=width for line in lines)


def test_same_saved_primary_ledger_reused_without_model_imports(tmp_path):
    (tmp_path/'run').mkdir();(tmp_path/'run/scores.csv').write_bytes(ledger_bytes())
    summary={'exit_code':130,'counters':dict(received=4,accepted=4,scored=3,finalized=4,clean=1,recovered=2,failed=1,unfinalized=0,received_not_accepted=0),
        'completion':{'complete':False,'eof':False},'artifact':{'release_id':'fictional'}}
    (tmp_path/'run/summary.json').write_text(json.dumps(summary))
    meta=dict(synthetic=True,expected=4,complete=False,child_exit=130)
    state=load_monitoring(tmp_path,meta)
    assert state.core.risk.scored==3 and state.core.risk.high==2 and state.core.risk.maximum==.99


def test_risk_capture_failure_does_not_stop_inference_worker(tmp_path,monkeypatch):
    from fraud_pipeline.presentation import execute
    import sys
    summary={'exit_code':0,'counters':dict(received=0,accepted=0,scored=0,finalized=0,clean=0,recovered=0,failed=0,unfinalized=0,received_not_accepted=0),
        'completion':{'complete':True,'eof':True},'artifact':{'release_id':'fictional','fitted_state_unchanged':True},'invariants':{'accounting':True}}
    extension=dict(failures={},disabled=[],novelty_fitted_state_unchanged=True,monitor_reference_unchanged=True,rows=0)
    def command(args,action,session,synthetic):
        return [sys.executable,'-c', 'from pathlib import Path; import time; '+
            f'p=Path({str(session)!r}); time.sleep(.3); (p/"worker-finished").touch(); (p/"run").mkdir(); '+
            f'(p/"run/summary.json").write_text({json.dumps(summary)!r}); '+
            f'(p/"run/extensions_summary.json").write_text({json.dumps(extension)!r})']
    monkeypatch.setattr('fraud_pipeline.presentation.child_command',command)
    def fail(*args,**kwargs):raise OSError('fictional risk read failure')
    monkeypatch.setattr(risk.ScoreTail,'drain',fail)
    screen=SimpleNamespace(live=False,theme=view.Theme(80,False),height=30,display=SimpleNamespace(write=lambda _:None),show=lambda _:None)
    args=SimpleNamespace(input=tmp_path/'source',model_dir=tmp_path/'model',output_root=tmp_path/'outputs',no_interact=True)
    assert execute(args,'monitoring',screen,True)==1
    session=next((tmp_path/'outputs').iterdir());meta=json.loads((session/'presentation.json').read_text())
    assert (session/'worker-finished').exists() and meta['child_exit']==0 and meta['child_reaped']
    assert not meta['signal_forwarded'] and not meta['complete'] and 'Risk capture incomplete' in meta['error']
