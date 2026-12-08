"""Independent synthetic fixtures for raw distinctions and split accounting."""

import csv

import numpy as np
import pandas as pd
import pytest

from analysis.common import TRAIN_HEADER, number, parse_sensor, parse_ua, private_directory, read_raw, timestamp
from analysis.splits import study


@pytest.mark.parametrize("raw,state,value", [("","blank",None),("N/A","malformed",None),
    ("-","malformed",None),("NaN","nonfinite",None),("inf","nonfinite",None),
    ("0","finite",0.),("-2.5","finite",-2.5)])
def test_raw_numeric_distinctions(raw,state,value):
    assert number(raw)==(value,state)


def test_sensor_nested_errors_are_distinct_from_absence_and_zero():
    assert parse_sensor('{}')==({},[])
    assert parse_sensor('{"x":{"mean":0,"var":0,"n":0}}')[1]==[]
    for raw,issue in [('{"x":','invalid_json'),('{"x":null}','nested_nonobject'),
                      ('{"x":{"mean":true,"var":-1,"n":1.5}}','nested_nonnumeric'),
                      ('{"x":{},"x":{}}','duplicate_key'),
                      ('{"x":{"mean":NaN}}','invalid_json'),
                      ('{"x":{"mean":1e999,"var":0,"n":2}}','nested_nonfinite')]:
        assert issue in parse_sensor(raw)[1]


def test_ua_equivalence_and_unknown():
    variants=['GCApp/4.6.6 (os_a; build=stable)', 'gcapp-4.6.6-STABLE os_a', 'OS_A GCApp v4.6.6 [stable]']
    parsed=[{k:v for k,v in parse_ua(raw).items() if k!='format'} for raw in variants]
    assert parsed[0]==parsed[1]==parsed[2]
    assert parse_ua('unknown client') is None


def test_timestamp_requires_timezone_and_preserves_utc():
    assert timestamp('')[1]=='blank'
    assert timestamp('2026-09-01T00:00:00')[1]=='timezone_missing'
    assert timestamp('not a date')[1]=='malformed'
    assert timestamp('2026-09-01T07:00:00+07:00')[0]==timestamp('2026-09-01T00:00:00Z')[0]


def test_logical_csv_records_and_literal_na(tmp_path):
    path=tmp_path/'input.csv'
    values={name:'x' for name in TRAIN_HEADER}
    values['sensor_payload']='{"note":"two\nlines"}'
    values['handshake_ms']='N/A'
    with path.open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(reversed(TRAIN_HEADER)))
        writer.writeheader(); writer.writerow(values)
    rows,info=read_raw(path,True)
    assert info['logical_records']==1 and info['schema_matches'] and not info['header_order_matches']
    assert rows[0]['handshake_ms']=='N/A'
    path.write_text('session_id,session_id\nx,y\n')
    with pytest.raises(ValueError,match='schema'):
        read_raw(path,True)


def test_private_evidence_cannot_be_written_inside_repo():
    from pathlib import Path
    with pytest.raises(ValueError,match='outside'):
        private_directory(Path(__file__).resolve().parents[1]/'private-test')


def test_group_cv_coverage_and_group_time_purge():
    frame=pd.DataFrame([{'account_id':f'synthetic_group_{g}', 'label':int((g+j)%3==0),
                         'timestamp':pd.Timestamp('2026-01-01',tz='UTC')+pd.Timedelta(days=j)}
                        for g in range(12) for j in range(10)])
    candidates,assignments,cutoff=study(frame)
    assert len(candidates)==23
    for split_id in ('S03','S04','S05','S06'):
        selected=[r for r in assignments if r['split']==split_id]
        validation=[i for r in selected for i in r['validation_indices_zero_based']]
        assert sorted(validation)==list(range(len(frame)))
        assert all(r['account_overlap']==0 for r in candidates if r['split']==split_id)
    purge=next(r for r in candidates if r['split']=='S08' and r['fold']=='all_future')
    assert purge['train']['sessions']==0 and not purge['unseen_account_class_feasible']
    temporal=next(r for r in candidates if r['split']=='S07')
    assert temporal['strict_temporal_separation'] and temporal['account_overlap']==12
    _,repeat,_=study(frame)
    assert assignments==repeat


def test_within_account_correlation_centers_only_paired_observations():
    from analysis.audit import dependence
    frame=pd.DataFrame({'account_id':['a']*4+['b']*4,
                        'label':[0,0,0,1,0,1,1,1],
                        'measurement':[1.,2.,3.,np.nan,1.,2.,np.nan,4.]})
    # Group a has only label 0 among observed pairs; group b has labels 0/1/1.
    x=np.array([-1,0,1,1-7/3,2-7/3,4-7/3])
    y=np.array([0,0,0,-2/3,1/3,1/3])
    expected=np.corrcoef(x,y)[0,1]
    actual=dependence(frame,['measurement'])['measurement']['within_account_pearson_with_label']
    assert actual==pytest.approx(expected)
