"""A24 evidence, privacy, numerical fidelity, layout and opt-in failure boundaries."""
from copy import deepcopy
import io
import errno
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from fraud_pipeline.explanations import explain_outcome
from fraud_pipeline.extension_replay import replay
from fraud_pipeline.monitoring_profiles import package_profile
from fraud_pipeline.presentation import (EvidenceEvents, MonitoringState, finalized_row, high_neighbor, observation,
    support_rows, fresh_session, load_monitoring, Screen, execute, child_command, validate_runtime, inspect)
from fraud_pipeline.presentation_explain import build, document, selection, representatives
from fraud_pipeline import presentation_view as view
from fraud_pipeline.release_artifacts import load_release
from fraud_pipeline.streaming import Config
from fraud_pipeline.terminal_view import columns
from fraud_pipeline.validation import RawRecord, process_record, IdentityPolicy
from verification.baseline_artifact import synthetic_cases
from verification.intelligent_demo import synthetic_profile
from verification.streaming_smoke import write_csv, read_rows

MODEL=Path('artifacts/releases/ua-major-i00-v1')


@pytest.fixture(scope='module')
def loaded(): return load_release(MODEL)


@pytest.fixture(scope='module')
def profile(loaded): return synthetic_profile(loaded)


@pytest.mark.parametrize('text,expected', [('1,5,10',[1,5,10]),('1-4',[1,2,3,4]),
    ('2,1-3,2',[2,1,3]),('representative',None),('1-64',list(range(1,65)))])
def test_selection_contract(text,expected): assert selection(text)==expected


@pytest.mark.parametrize('text', ['','0','-1','1-0','1-65','a','1,,2','1;2','2-1','1-2-3','1.5','1\x1b[31m','1-64,65'])
def test_invalid_selection(text):
    with pytest.raises(ValueError): selection(text)


def test_representative_score_order_and_ties_are_deterministic():
    assert representatives([(7,.9),(3,.1),(2,.1),(4,.5),(6,.9)])==[2,4,6]
    assert representatives([(9,.2),(1,.2)])==[1]
    with pytest.raises(ValueError): representatives([])


def test_multi_exact_reconstruction_default_parity_and_coordinate_kinds(tmp_path,loaded):
    source=tmp_path/'synthetic.csv'; write_csv(source,synthetic_cases())
    with patch('fraud_pipeline.presentation_explain.load_release',return_value=loaded) as loader:
        result=build(source,MODEL,'1-9')
    loader.assert_called_once()
    identity=IdentityPolicy()
    for i,(raw,item) in enumerate(zip(synthetic_cases(),result['records'],strict=True),1):
        outcome=process_record(RawRecord(i,raw),identity)
        if not outcome.eligible:
            assert item['risk_score'] is None and item['reconstruction'] is None
            continue
        original=explain_outcome(loaded,outcome)
        assert item['risk_score']==original['risk_score']
        np.testing.assert_allclose(item['logit'],original['logit'],rtol=1e-12,atol=1e-12)
        assert len(item['contributions'])==141
        assert {t['kind'] for t in item['contributions']}=={'numeric transformed','missing indicator','categorical one-hot'}
        for group,value in item['groups'].items():
            np.testing.assert_allclose(value,sum(t['logit_contribution'] for t in item['contributions'] if t['source_group']==group),rtol=1e-12,atol=1e-12)
        assert item['reconstruction']['verified']
    assert result['model_loads']==1 and result['fitted_state_unchanged']
    # Explanation documents contain no source identities or raw feature values.
    text=json.dumps(result)
    assert 'account_id' not in text and 'session_id' not in text


def test_representatives_come_from_genuine_available_scores(tmp_path,loaded):
    source=tmp_path/'synthetic.csv';write_csv(source,synthetic_cases())
    result=build(source,MODEL)
    identity=IdentityPolicy(); scored=[]
    for i,raw in enumerate(synthetic_cases(),1):
        outcome=process_record(RawRecord(i,raw),identity)
        if loaded.inference.eligible(outcome): scored.append((i,loaded.score_outcome(outcome)))
    assert [r['record_index'] for r in result['records']]==representatives(scored)
    assert result['scored_selection_support']==5
    assert 'threshold' in result['selection_policy']
    with pytest.raises(ValueError,match='outside'): build(source,MODEL,'99')


def captures(tmp_path,loaded,profile,observer):
    data,identity=profile; pins=package_profile(deepcopy(data),tmp_path/'reference',loaded,identity)
    rows=synthetic_cases()
    # Repeated high-novelty signature, with at least two accounts.
    for i in range(5):
        raw=synthetic_cases()[0].copy();raw.update(session_id=f'fixture-shift-{i}',account_id=f'fixture-account-{i%2}',connection_type='future_transport')
        rows.append(raw)
    source=tmp_path/'source.csv';write_csv(source,rows)
    return replay(Config(input_path=source,model_dir=MODEL,run_dir=tmp_path/'run',queue_capacity=2),
        direct=True,sidecars=True,explanations=False,profile_dir=tmp_path/'reference',
        profile_manifest_sha256=pins['manifest_sha256'],reference_id=pins['reference_id'],
        stderr=io.StringIO(),presentation_observer=observer)


def test_observer_same_observation_diagnostics_and_unchanged_primary_contract(tmp_path,loaded,profile):
    rows=[]; (tmp_path/'with').mkdir();(tmp_path/'without').mkdir()
    with_capture=captures(tmp_path/'with',loaded,profile,rows.append)
    without=captures(tmp_path/'without',loaded,profile,None)
    assert with_capture.exit_code==without.exit_code==3
    assert (tmp_path/'with/run/scores.csv').read_bytes()==(tmp_path/'without/run/scores.csv').read_bytes()
    assert (tmp_path/'with/run/extensions.jsonl').read_bytes()==(tmp_path/'without/run/extensions.jsonl').read_bytes()
    ledger=read_rows(tmp_path/'with/run/scores.csv')
    for row,item in zip(rows,ledger,strict=True):
        assert row['record_index']==int(item['record_index'])
        assert row['quality']==item['status']
        assert row['risk_score']==(float(item['risk_score']) if item['risk_score'] else None)
        d=row['novelty_diagnostic']
        if d:
            np.testing.assert_allclose(d['score'],np.mean(list(d['group_deviations'].values())),rtol=1e-12,atol=1e-12)
            assert row['novelty']['percentile']==1-d['upper_tail_rank']
            assert row['novelty']['high']==(d['upper_tail_rank']<=.01)
        assert finalized_row(tmp_path/'with',row)
    assert not any(token in json.dumps(rows) for token in ('account_id','session_id','fixture-account','digest'))
    assert 'terminal_delivery' in rows[0] and rows[0]['terminal_delivery']=='not_asserted'


def test_observer_failure_isolated_from_primary_and_detector(tmp_path,loaded,profile):
    calls=[]
    def failed(row): calls.append(row);raise OSError('fictional display storage failure')
    result=captures(tmp_path,loaded,profile,failed)
    assert result.exit_code==3 and result.summary['counters']['scored']==10
    assert len(calls)==1
    summary=json.loads((tmp_path/'run/extensions_summary.json').read_text())
    assert summary['failures']=={'presentation':1} and summary['disabled']==['presentation']
    events=[json.loads(v) for v in (tmp_path/'run/extensions.jsonl').read_text().splitlines()]
    assert all('novelty' in r for r in events if r['record_index']>9)


def sample_row(index=1,high=True):
    return {'event':'presentation_observation','record_index':index,'quality':'clean','risk_score':.17,
        'terminal_delivery':'not_asserted','novelty':{'high':high,'driver':'sensor','percentile':.999},
        'novelty_diagnostic':{'score':1.5,'upper_tail_rank':.001,'group_deviations':dict(zip(view.GROUPS,[1.,3.,2.,1.,1.,1.]))},
        'pattern':{'signature':'sensor','sessions':min(index,256),'accounts':min(index,4),'recurring':index>=3}}


def test_live_state_is_bounded_and_denominators_are_observed():
    state=MonitoringState()
    for i in range(1,10001): state.observe(sample_row(i))
    assert state.rows==state.evaluated==state.high==10000 and state.recurring==9998
    assert len(state.recent)==5 and len(state.drivers)==6 and len(state.warned)<=4
    with pytest.raises(ValueError,match='order'): state.observe(sample_row(10002))
    row=sample_row(10001);row.pop('novelty');row['novelty_diagnostic']=None
    state.observe(row)
    assert state.evaluated==10000 and state.rows==10001


def test_persisted_navigation_without_inference_and_delivery_join(tmp_path):
    rows=[sample_row(i) for i in range(1,7)]
    (tmp_path/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    assert high_neighbor(tmp_path,0)==1 and high_neighbor(tmp_path,6)==1
    assert high_neighbor(tmp_path,1,-1)==6 and observation(tmp_path,4)['risk_score']==.17
    assert [r['record_index'] for r in support_rows(tmp_path)]==[1,2,3]
    assert not finalized_row(tmp_path,rows[0])
    with pytest.raises(ValueError): observation(tmp_path,7)


@pytest.mark.parametrize('width,height',[(110,42),(99,38),(79,30),(59,24),(40,24)])
@pytest.mark.parametrize('color',[True,False])
def test_rendered_widths_semantics_and_reconstruction(width,height,color,loaded):
    t=view.Theme(width,color);t.unicode=color
    state=MonitoringState(True,1);state.observe(sample_row())
    state.core.release='ua-major-i00-v1'
    state.core.counters=dict(received=1,finalized=1,scored=1,clean=1,recovered=0,failed=0)
    outcome=process_record(RawRecord(1,synthetic_cases()[0]),IdentityPolicy())
    data={'release_id':'ua-major-i00-v1','synthetic':True,'selection':'1','records':[document(loaded,outcome)]}
    for lines in (view.monitoring_dashboard(state,t,height),view.explain_dashboard(data,0,t,height),view.observation_detail(sample_row(),t)):
        assert all(columns(line)<=width for line in lines)
        if not color: assert '\x1b' not in '\n'.join(lines)
    text='\n'.join(view.monitoring_dashboard(state,t,height))
    assert 'NOVELTY' in text and 'RECURRING' in text and 'DISTRIBUTION' in text
    explanation='\n'.join(view.explain_dashboard(data,0,t,height))
    assert 'VERIFIED' in explanation and 'causal' in explanation and 'SUM' in explanation


def test_candidate_and_emission_are_separate():
    m={'metrics':{'handshake_ms':{'js':.04,'psi':.3,'binned_ks':.1,'missing_delta':0.,'unknown_rate':0.}},'quality_delta':{'recovered':.11,'failed':0.},
       'check':1,'window_size':128,'eligible_support':128,'suppressed':0,'alerts':[]}
    assert set(view.candidate_metrics(m))=={'handshake_ms','data_quality'}
    text='\n'.join(view.monitoring_event({'record_index':128,'monitor':m},view.Theme(100,False)))
    assert '0 emitted' in text and 'CANDIDATE' in text and 'JSD 0.040 >= .03 AND PSI 0.300 >= .20' in text
    assert 'EMITTED  handshake' not in text


def test_failed_explanation_has_no_fake_reconstruction(loaded):
    outcome=process_record(RawRecord(1,synthetic_cases()[5]),IdentityPolicy())
    item=document(loaded,outcome)
    lines=view.explain_dashboard({'records':[item],'selection':'1','release_id':'ua-major-i00-v1'},0,view.Theme(80,False))
    assert 'no genuine score' in '\n'.join(lines) and 'VERIFIED' not in '\n'.join(lines)


def test_output_overlap_and_collision_guards(tmp_path):
    model=tmp_path/'model';model.mkdir();source=tmp_path/'source.csv';source.touch()
    args=SimpleNamespace(output_root=model/'outputs',model_dir=model,input=source)
    with pytest.raises(ValueError,match='overlap'): fresh_session(args,'monitoring',False)
    args.output_root=tmp_path/'outputs'
    assert fresh_session(args,'explain',False)!=fresh_session(args,'explain',False)


def test_no_color_redirected_screen(monkeypatch):
    monkeypatch.setenv('NO_COLOR','1')
    screen=Screen()
    assert not screen.live and not screen.theme.color and not screen.theme.unicode


def test_transient_capture_read_is_retried_without_losing_events(tmp_path):
    path=tmp_path/'events';path.write_text('{"event":"fixture"}\n')
    reader=EvidenceEvents(path)
    from fraud_pipeline.terminal import Events
    original=Events.read
    calls=[]
    def transient(instance):
        calls.append(1)
        if len(calls)==1: raise OSError(errno.ENODATA,'fictional transient bind read')
        return original(instance)
    with patch.object(Events,'read',transient):
        assert reader.read()[0]==[{'event':'fixture'}]
    assert reader.retries==1
    with patch.object(Events,'read',side_effect=OSError(errno.EIO,'fictional permanent fault')):
        with pytest.raises(OSError): reader.read()


def test_interrupted_worker_displays_final_state_without_waiting_in_browser(tmp_path,monkeypatch):
    from test_terminal import completed
    summary=completed(130)
    summary['completion'].update(complete=False,eof=False)
    summary['counters']={key:0 for key in summary['counters']}
    extension={'failures':{},'disabled':[],'novelty_fitted_state_unchanged':True,'monitor_reference_unchanged':True,'rows':0}
    def command(args,action,session,synthetic):
        return [sys.executable,'-c',
            'from pathlib import Path; import json; '
            f"p=Path({str(session)!r}); (p/'run').mkdir(); "
            f"(p/'run/summary.json').write_text({json.dumps(summary)!r}); "
            f"(p/'run/extensions_summary.json').write_text({json.dumps(extension)!r}); "
            "(p/'observations.jsonl').touch(); raise SystemExit(130)"]
    monkeypatch.setattr('fraud_pipeline.presentation.child_command',command)
    screen=SimpleNamespace(live=False,theme=view.Theme(80,False),height=30,display=SimpleNamespace(write=lambda _:None),show=lambda _:None)
    args=SimpleNamespace(input=tmp_path/'source',model_dir=tmp_path/'model',output_root=tmp_path/'outputs',no_interact=False)
    with patch('fraud_pipeline.presentation.browse') as browser:
        assert execute(args,'monitoring',screen,True)==130
    assert browser.call_args.args[3] is True


def test_invalid_zero_pacing_reaches_authoritative_configuration_validation(tmp_path):
    args=SimpleNamespace(input=tmp_path/'input',model_dir=MODEL,replay_rate=0)
    cmd=child_command(args,'monitoring',tmp_path,True)
    assert cmd[-2:]==['--replay-rate','0']


def test_dashboard_rejects_another_release_before_runtime_checks(tmp_path):
    (tmp_path/'manifest.json').write_text('{"release_id":"another-release"}')
    with pytest.raises(ValueError,match='ua-major-i00-v1'): validate_runtime(tmp_path)


@pytest.mark.parametrize('width',[40,59,79,110])
def test_support_walkthrough_preserves_states_in_narrow_layout(width):
    rows=[sample_row(i) for i in range(1,4)]
    state=MonitoringState()
    for row in rows: state.observe(row)
    lines=view.support_dashboard(rows,state.drivers,state.recurring_drivers,view.Theme(width,False))
    assert all(columns(line)<=width for line in lines)
    text='\n'.join(lines)
    assert 'BUILDING' in text and 'RECURRING' in text


def test_overheight_frame_uses_scrollback_without_cursor_rewind(monkeypatch):
    screen=Screen();screen.live=True;screen.height=24
    screen.theme=view.Theme(80,True);screen.theme.unicode=True
    output=io.StringIO();screen.display.write=output.write
    screen.show([screen.theme.row('Synthetic layout fixture')]*30)
    text=output.getvalue()
    assert not screen.live and screen.theme.color and screen.theme.unicode
    assert '\x1b[90m' in text and '│' in text and '?' not in text
    assert not re.search(r'\x1b\[[0-9]+F',text)


@pytest.mark.parametrize('height',[28,30,32,34])
def test_short_explanation_retains_unicode_colors_and_complete_attribution(height,loaded):
    records=[document(loaded,process_record(RawRecord(i+1,row),IdentityPolicy()))
             for i,row in enumerate(synthetic_cases()[:3])]
    records.sort(key=lambda r:r['risk_score'])
    data={'release_id':'ua-major-i00-v1','selection':'representative','synthetic':True,'records':records}
    screen=Screen();screen.live=True;screen.height=height;screen.needs_clear=True
    screen.theme=view.Theme(110,True);screen.theme.unicode=True
    output=io.StringIO();screen.display.write=output.write
    lines=view.explain_dashboard(data,0,screen.theme,height)
    if height>=30:assert len(lines)<=height-2
    screen.show(lines);text=output.getvalue()
    assert '?' not in text and '━' in text and '│' in text and '\x1b[32m' in text
    assert all(view.LABELS[group] in text for group in view.GROUPS)
    assert 'RECONSTRUCTION' in text and '0.000000000001' in text and '141' in text
    assert 'not causal' in text and 'Clean indicates input quality' in text


def test_ascii_fallback_translates_already_rendered_borders_and_bars(loaded):
    outcome=process_record(RawRecord(1,synthetic_cases()[0]),IdentityPolicy())
    data={'release_id':'ua-major-i00-v1','selection':'1','records':[document(loaded,outcome)]}
    theme=view.Theme(110,True);theme.unicode=True
    lines=view.explain_dashboard(data,0,theme,42)
    screen=Screen(ascii=True);screen.live=False;screen.theme=theme;screen.theme.unicode=False
    output=io.StringIO();screen.display.write=output.write
    screen.show(lines);text=output.getvalue()
    assert text.isascii() and '?' not in text and '===' in text and '+-' in text
    assert 'RECONSTRUCTION' in text and '\x1b[32m' in text


def test_refresh_uses_current_tty_geometry_instead_of_stale_launch_environment(monkeypatch):
    screen=Screen();screen.interactive=True
    monkeypatch.setenv('TERM','xterm-256color');monkeypatch.delenv('NO_COLOR',raising=False)
    monkeypatch.setattr('shutil.get_terminal_size',lambda _:os.terminal_size((190,60)))
    monkeypatch.setattr('os.get_terminal_size',lambda _:os.terminal_size((111,30)))
    with patch('sys.stdout',SimpleNamespace(fileno=lambda:1,encoding='utf-8')):
        screen.refresh()
    assert screen.height==30 and screen.theme.width==110 and screen.live


def test_colored_scrollback_session_restores_terminal_without_erasing_summary(monkeypatch):
    from fraud_pipeline.presentation import main
    output=io.StringIO()
    screen=SimpleNamespace(live=False,theme=view.Theme(110,True),display=SimpleNamespace(write=output.write))
    monkeypatch.setattr('fraud_pipeline.presentation.Screen',lambda *_:screen)
    monkeypatch.setattr('fraud_pipeline.presentation.validate_runtime',lambda _:None)
    monkeypatch.setattr('fraud_pipeline.presentation.inspect',lambda *_:0)
    assert main(['inspect'])==0
    assert output.getvalue()=='\x1b[0m\x1b[?25h'


def test_older_completed_monitoring_results_remain_accessible_after_many_demos(tmp_path):
    for i in range(13):
        session=tmp_path/f'demo-{i:04}';session.mkdir()
        (session/'presentation.json').write_text(json.dumps({'format':'fraud.presentation.session.v1',
            'action':'monitoring','synthetic':False,'complete':True,'child_reaped':True,'error':None}))
    answers=iter(['n','13'])
    screen=SimpleNamespace(interactive=True,theme=view.Theme(110,False),show=lambda _:None,prompt=lambda _:next(answers))
    with patch('fraud_pipeline.presentation.browse') as browser:
        assert inspect(SimpleNamespace(output_root=tmp_path,no_interact=False),screen)==0
    assert browser.call_args.args[0].name=='demo-0000'
