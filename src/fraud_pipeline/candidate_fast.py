"""A15A candidate-only single-record allocation prototype; protected A12 core unchanged."""
import numpy as np
import pandas as pd
from fraud_pipeline.candidate_ua import CandidateInference,MajorPreprocessor
from fraud_pipeline.schema import FEATURE_NAMES,NUMERIC,CATEGORICAL,SchemaInvariantError

NUMERIC_POSITIONS=tuple(FEATURE_NAMES.index(n) for n in NUMERIC)
CATEGORY_POSITIONS={n:FEATURE_NAMES.index(n) for n in CATEGORICAL}


def _typed_single_frame(features):
    """INTERNAL allocation only; caller MUST use the full validating U01 transform.

    Numeric block is constructed once instead of 66 column assignments/casts.
    This is not a replacement for public canonical_frame or schema validation.
    No unvalidated frame is passed to a classifier or returned by score_outcome.
    """
    if len(features.values)!=len(FEATURE_NAMES):raise SchemaInvariantError('Canonical slot count mismatch')
    numeric=np.asarray([[features.values[i] for i in NUMERIC_POSITIONS]],dtype=np.float64)
    frame=pd.DataFrame(numeric,columns=NUMERIC)
    for name,index in CATEGORY_POSITIONS.items():
        frame[name]=pd.array([features.values[index]],dtype=pd.StringDtype(storage='python'))
    return frame.loc[:,FEATURE_NAMES]


class FastCandidateInference(CandidateInference):
    """Same learned state/projection; existing transform checks all69 slots once."""
    def __init__(self,preprocessor,estimator,representation='major_numeric'):
        if representation!='major_numeric':raise ValueError('Only U01 is authorized for this prototype')
        if not isinstance(preprocessor,MajorPreprocessor) or preprocessor.representation!='major_numeric':
            raise ValueError('Full validating U01 preprocessor is required')
        if preprocessor.base_.model_id!='M02' or preprocessor.base_.variant!='F05':
            raise ValueError('Unchanged validating A9 LR/F05 base is required')
        super().__init__(preprocessor,estimator,representation)

    def score_outcome(self,outcome):
        if not self.eligible(outcome):raise ValueError('Ineligible candidate input cannot be scored')
        # U01 checks exact header + three UA fields; its unchanged A9 base
        # validates every non-UA dtype/value and joint sensor/permission rule.
        return float(self.predict_canonical(_typed_single_frame(outcome.features))[0])
