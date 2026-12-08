"""Owned run directories, flushed terminal CSV rows and structured stderr events."""
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import threading
import uuid

OUTPUT_COLUMNS=('record_index','session_id','risk_score','status','issue_codes')


def utc_now():return datetime.now(timezone.utc).isoformat()


class ConfigError(ValueError):
    def __init__(self,code,message):super().__init__(message);self.code=code


def destination(input_path,model_dir,output_root,run_dir=None):
    root=Path(output_root).resolve()
    if root.exists() and not root.is_dir():raise ConfigError('output_root','Output root must be a directory')
    candidate=Path(run_dir).resolve() if run_dir is not None else root/('run-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')+'-'+uuid.uuid4().hex[:8])
    source=Path(input_path).resolve();model=Path(model_dir).resolve()
    if (candidate==source or candidate in source.parents or candidate==model or candidate in model.parents or model in candidate.parents):
        raise ConfigError('protected_output','Output destination overlaps input or model paths')
    # Different bind-mount names can expose the same protected model directory.
    if model.exists() and any(parent.exists() and parent.samefile(model) for parent in candidate.parents):
        raise ConfigError('protected_output','Output destination aliases the model directory')
    if candidate.exists():raise ConfigError('run_collision','Run destination already exists; choose a new directory')
    return candidate


def create_run(path):
    try:path.mkdir(parents=True,exist_ok=False)
    except FileExistsError as error:raise ConfigError('run_collision','Run destination already exists') from error


class JsonLogger:
    def __init__(self,stream):self.stream=stream;self.lock=threading.RLock()
    def emit(self,event,**values):
        line=json.dumps({'timestamp_utc':utc_now(),'event':event,**values},sort_keys=True,allow_nan=False)
        with self.lock:self.stream.write(line+'\n');self.stream.flush()


class CsvSink:
    def __init__(self,path):
        self.handle=Path(path).open('x',encoding='utf-8',newline='')
        try:
            self.writer=csv.writer(self.handle,lineterminator='\n');self.writer.writerow(OUTPUT_COLUMNS);self.handle.flush()
        except BaseException:
            try:self.handle.close()
            except BaseException:pass
            raise

    def emit(self,outcome,score):
        self.writer.writerow([outcome.record_index,outcome.session_id if outcome.session_id is not None else '',
            '' if score is None else repr(float(score)),outcome.quality,json.dumps(list(outcome.issue_codes),separators=(',',':'))])
        self.handle.flush()

    def close(self):self.handle.close()


def write_summary(directory,summary):
    # The directory is exclusively owned by this run. A failed write leaves no
    # misleading complete summary; a temporary file may remain for diagnostics.
    temporary=directory/'summary.json.tmp'
    with temporary.open('x',encoding='utf-8') as handle:
        json.dump(summary,handle,indent=2,sort_keys=True,allow_nan=False);handle.write('\n');handle.flush()
    temporary.replace(directory/'summary.json')
