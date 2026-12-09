"""A14 isolated candidate representations; the approved baseline core is unchanged."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.utils.validation import check_is_fitted
from fraud_pipeline.preprocessing import ModelPreprocessor,MISSING_CATEGORY
from fraud_pipeline.schema import canonical_frame,feature_names_for,validate_frame,FEATURE_NAMES,UA_FEATURES,SchemaInvariantError
from fraud_pipeline.inference import positive_class_scores


class MajorPreprocessor(TransformerMixin,BaseEstimator):
    """Reuse F05 transforms, append only explicitly versioned UA major features."""
    def __init__(self,representation):
        if representation not in ('major_numeric','major_onehot'):raise ValueError('Unknown A14 UA representation')
        self.representation=representation

    def categories(self,frame):
        values=frame['ua_major'].to_numpy()
        return np.array([[MISSING_CATEGORY if np.isnan(v) else f'major_{int(v)}'] for v in values],dtype=object)

    def fit(self,frame):
        validate_frame(frame)
        self.base_=ModelPreprocessor('M02','F05').fit(frame.loc[:,feature_names_for('F05')])
        values=frame[['ua_major']].to_numpy(dtype=float)
        self.statistics_=0. if np.isnan(values).all() else float(np.nanmedian(values))
        if self.representation=='major_numeric':
            self.scaler_=StandardScaler().fit(np.where(np.isnan(values),self.statistics_,values))
            extra=['value__ua_major','missing__ua_major']
        else:
            categories=sorted(set(self.categories(frame).ravel())|{MISSING_CATEGORY})
            self.encoder_=OneHotEncoder(categories=[categories],handle_unknown='ignore',sparse_output=False,dtype=np.float64)
            self.encoder_.fit(self.categories(frame));extra=[f'category__ua_major__{v}' for v in categories]
        self.output_names_=np.r_[self.base_.get_feature_names_out(),extra]
        return self

    def transform(self,frame):
        check_is_fitted(self,'output_names_')
        if not isinstance(frame,pd.DataFrame) or tuple(frame.columns)!=FEATURE_NAMES:
            raise SchemaInvariantError('Canonical feature names/order mismatch; metadata is forbidden')
        # The unchanged A9 base transform validates all 66 retained non-UA
        # columns, including joint sensor/permission constraints. Validate the
        # remaining three here, avoiding a SECOND validation of the same 66.
        validate_frame(frame.loc[:,UA_FEATURES],UA_FEATURES)
        base=self.base_.transform(frame.loc[:,feature_names_for('F05')])
        if self.representation=='major_numeric':
            values=frame[['ua_major']].to_numpy(dtype=float);missing=np.isnan(values)
            extra=np.c_[self.scaler_.transform(np.where(missing,self.statistics_,values)),missing.astype(float)]
        else:extra=self.encoder_.transform(self.categories(frame))
        return np.c_[base,extra]

    def get_feature_names_out(self):return self.output_names_.copy()

    def manifest(self):
        base=self.base_.manifest()
        extra=[{'name':str(n),'base_feature':'ua_major','source':['client_ua'],'ablation_dependencies':['ua_version'],
            'operation':'scaled_value' if str(n).startswith('value__') else 'pre_imputation_missing_mask' if str(n).startswith('missing__') else 'one_hot'} for n in self.output_names_[len(base['output_names']):]]
        return {'candidate_contract':'a14.ua.1.0.0','representation':self.representation,
            'output_feature_names':self.output_names_.tolist(),'encoded_dimension':len(self.output_names_),
            'output_dtype':'float64','provenance':base['provenance']+extra,
            'ua_imputation_fallback':0,'ua_categories':None if self.representation=='major_numeric' else self.encoder_.categories_[0].tolist()}


class CandidateInference:
    """Inference-only composition; no final loader/promotion or training orchestration."""
    def __init__(self,preprocessor,estimator,representation):
        self.preprocessor=preprocessor;self.estimator=estimator;self.representation=representation

    def eligible(self,outcome):
        if not outcome.eligible or outcome.features is None:return False
        if self.representation=='F05':
            return bool(set(outcome.features.substantive_sources)-{'client_ua'})
        return True

    def predict_canonical(self,frame):
        selected=frame.loc[:,feature_names_for('F05')] if self.representation=='F05' else frame
        return positive_class_scores(self.estimator,self.preprocessor.transform(selected))

    def score_outcome(self,outcome):
        if not self.eligible(outcome):raise ValueError('Ineligible candidate input cannot be scored')
        return float(self.predict_canonical(canonical_frame([outcome.features]))[0])
