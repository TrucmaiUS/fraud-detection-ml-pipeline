"""Opt-in presentation capture. Rendering runs in a separate parent process."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import signal
from unittest.mock import patch

from threadpoolctl import threadpool_limits
from fraud_pipeline.extension_replay import replay
from fraud_pipeline.monitoring_profiles import load_profile
from fraud_pipeline.release_artifacts import load_release
from fraud_pipeline.streaming import Config


def synthetic_rows():
    from verification.baseline_artifact import synthetic_cases
    rows = synthetic_cases()
    for i in range(256):
        row = synthetic_cases()[0].copy()
        row.update(session_id=f'synthetic-shift-{i}', account_id=f'synthetic-demo-account-{i%4}',
                   connection_type='future_transport')
        rows.append(row)
    return rows


def synthetic_source(path):
    from verification.streaming_smoke import write_csv
    write_csv(path, synthetic_rows())


def synthetic_explanation_source(path):
    """Fictional recombinations of public marginal summaries, as in Notebook 06.

    This stdlib-only fixture avoids importing the notebook's plotting dependencies.
    It is not an actual session or a claim of a jointly typical input.
    """
    from fraud_pipeline.artifacts import ROOT
    from fraud_pipeline.schema import STRUCTURED_NUMERIC
    from verification.streaming_smoke import write_csv
    numeric = json.loads((ROOT/'reports/phase1/audit.json').read_text(encoding='utf-8'))['train']['numeric']
    median = lambda name: numeric[name]['all']['quantiles']['0.5']
    base = {name:format(median(name),'.12g') for name in STRUCTURED_NUMERIC}
    payload = {sensor:{stat:median(f'sensor:{sensor}:{stat}') for stat in ('mean','var','n')}
               for sensor in ('accel','gyro','grav','rot','mag')}
    major = int(median('ua_major'))
    base.update(event_ts='2026-10-05T12:00:00Z',sensor_payload=json.dumps(payload),
                granted_permissions='camera;loc.fine;net.state;wifi.state',
                client_ua=f'GCApp/{major}.0.0 (os_a; build=stable)',
                connection_type='wifi',os_family='os_a',app_build_channel='stable')
    variants = [{}, {'sensor_consistency':format(median('sensor_consistency')*.5,'.12g')},
                {'handshake_ms':format(median('handshake_ms')*1.7,'.12g')},
                {'event_ts':''}, {'sensor_payload':'{'}, {'connection_type':'future_transport'},
                {'client_ua':f'GCApp/{major+1}.0.0 (os_a; build=stable)'}]
    rows=[]
    for i,changes in enumerate(variants,1):
        row={**base,**changes,'session_id':f'fictional-explain-{i}','account_id':f'fictional-account-{i}'}
        rows.append(row)
    write_csv(path,rows)


def run(args):
    session = args.session
    stopped = [False]
    previous = {number: signal.signal(number, lambda *_: stopped.__setitem__(0, True))
                for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        if args.action == 'explain':
            from fraud_pipeline.presentation_explain import write
            if args.synthetic:
                synthetic_explanation_source(session/'synthetic.csv')
                args.input = session/'synthetic.csv'
            write(args.input, args.model_dir, session/'explanations.json', args.records)
            return 0
        profile = None
        with ExitStack() as stack:
            if args.synthetic:
                from verification.intelligent_demo import synthetic_profile
                from fraud_pipeline.monitoring_profiles import package_profile
                loaded = load_release(args.model_dir)
                data, identity = synthetic_profile(loaded)
                pins = package_profile(data, session/'synthetic-reference', loaded, identity)
                profile = load_profile(session/'synthetic-reference', loaded, pins['reference_id'], pins['manifest_sha256'])
                synthetic_source(session/'synthetic.csv')
                args.input = session/'synthetic.csv'
                # Synthetic reference preparation is complete; serving must never fit.
                from sklearn.linear_model import LogisticRegression
                from sklearn.preprocessing import StandardScaler, OneHotEncoder
                from fraud_pipeline.extension_novelty import ReferenceNovelty
                from fraud_pipeline.extension_monitor import WindowMonitor
                def forbidden(*_, **__): raise AssertionError('Fit during presentation serving')
                for cls in (LogisticRegression, StandardScaler, OneHotEncoder, ReferenceNovelty, WindowMonitor):
                    for method in ('fit', 'fit_transform', 'partial_fit'):
                        if hasattr(cls, method): stack.enter_context(patch.object(cls, method, forbidden))
            else:
                if not all((args.profile_dir, args.profile_manifest_sha256, args.reference_id)):
                    raise ValueError('Actual monitoring requires a trusted compatible private reference and both pins.')
                # Kind is checked inside strict validated loading before any ingestion.
                manifest = json.loads((args.profile_dir/'manifest.json').read_text(encoding='utf-8'))
                if manifest['reference']['kind'] != 'private_training_reference':
                    raise ValueError('Actual monitoring requires a private_training_reference, not a synthetic reference.')
            with (session/'observations.jsonl').open('x', encoding='utf-8') as handle:
                def observe(value):
                    handle.write(json.dumps(value, allow_nan=False, separators=(',', ':'))+'\n')
                    handle.flush()
                result = replay(Config(input_path=args.input, model_dir=args.model_dir, run_dir=session/'run',
                    queue_capacity=64, metric_sample_capacity=1024, replay_rate=args.replay_rate),
                    direct=True, sidecars=True, explanations=False, profile=profile,
                    profile_dir=None if args.synthetic else args.profile_dir,
                    profile_manifest_sha256=args.profile_manifest_sha256, reference_id=args.reference_id,
                    stop_requested=lambda: stopped[0], presentation_observer=observe)
            return result.exit_code
    finally:
        for number, handler in previous.items(): signal.signal(number, handler)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('monitoring', 'explain'))
    p.add_argument('--session', required=True, type=Path)
    p.add_argument('--input', type=Path, default=Path('/input/stream.csv'))
    p.add_argument('--model-dir', type=Path, default=Path('/models'))
    p.add_argument('--synthetic', action='store_true')
    p.add_argument('--records', default='representative')
    p.add_argument('--profile-dir', type=Path)
    p.add_argument('--profile-manifest-sha256'); p.add_argument('--reference-id')
    p.add_argument('--replay-rate', type=float)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        return run(args)


if __name__ == '__main__': raise SystemExit(main())
