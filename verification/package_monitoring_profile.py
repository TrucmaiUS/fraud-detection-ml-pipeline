"""Explicitly wrap an accepted trusted A17 reference without fitting or changing its bytes."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import hashlib
import joblib
from fraud_pipeline.release_artifacts import load_release
from fraud_pipeline.monitoring_profiles import package_profile, load_profile, reference_identity, ProfileLoadError


def package(legacy_path, expected_sha256, model_dir, output, proper_rows, calibration_rows):
    payload=Path(legacy_path).read_bytes()
    if hashlib.sha256(payload).hexdigest()!=expected_sha256:
        raise ProfileLoadError('Trusted legacy profile checksum mismatch')
    profile=joblib.load(BytesIO(payload)) # Only an explicitly supplied trusted reference.
    loaded=load_release(model_dir)
    identity=reference_identity('private_training_reference',profile['source_sha256'],expected_sha256,proper_rows,calibration_rows)
    pins=package_profile(profile,output,loaded,identity,original_bytes=payload)
    validated=load_profile(output,loaded,pins['reference_id'],pins['manifest_sha256'])
    assert joblib.hash(validated.data)==joblib.hash(profile)
    result={'status':'PASS','classifier_fits':0,'novelty_fits':0,'reference_bytes_unchanged':True,
            'reference_kind':'private_training_reference','proper_rows':proper_rows,'calibration_rows':calibration_rows,**pins}
    print(json.dumps(result));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['legacy-profile','legacy-sha256','model-dir','output']:p.add_argument('--'+name,required=True)
    p.add_argument('--proper-rows',required=True,type=int);p.add_argument('--calibration-rows',required=True,type=int)
    a=p.parse_args();package(a.legacy_profile,a.legacy_sha256,a.model_dir,a.output,a.proper_rows,a.calibration_rows)
