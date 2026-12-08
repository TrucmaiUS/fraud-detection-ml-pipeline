"""Check generated aggregate deliverables for private IDs and notebook state."""

import argparse
import csv
import json
import re
from pathlib import Path

from PIL import Image


def check(root, source_dir, notebook_names=None):
    root, source_dir=Path(root),Path(source_dir)
    private_ids=set()
    for name in ('sessions_train.csv','stream_sessions.csv'):
        with (source_dir/name).open(newline='',encoding='utf-8') as handle:
            for row in csv.DictReader(handle):
                private_ids.update((row['session_id'],row['account_id']))
    private_ids.discard('')
    if notebook_names is None:
        notebooks_to_check=sorted((root/'notebooks').glob('*.ipynb'))
    else:
        assert all(Path(name).name==name and name.endswith('.ipynb') for name in notebook_names)
        notebooks_to_check=[root/'notebooks'/name for name in notebook_names]
        assert all(path.is_file() for path in notebooks_to_check)
    paths=sorted((root/'reports/phase1').rglob('*'))+notebooks_to_check
    texts=images=notebooks=0
    for path in paths:
        if not path.is_file():
            continue
        if path.suffix=='.png':
            with Image.open(path) as im:
                assert not im.getexif(), 'Unexpected chart EXIF metadata'
                assert set(im.info)<= {'Software','dpi'}, 'Unexpected chart metadata'
            images+=1
            continue
        assert path.suffix in {'.json','.md','.ipynb'}, 'Unexpected report artifact'
        text=path.read_text(encoding='utf-8')
        tokens=set(re.findall(r'[A-Za-z0-9_-]+',text))
        assert not tokens.intersection(private_ids), 'Private identifier found in public artifact'
        assert not re.search(r'\b[A-Za-z]:[\\/]|/(?:mnt/[a-z]|Users|home)/',text), 'Local path found'
        if path.suffix=='.ipynb':
            nb=json.loads(text)
            assert set(nb['metadata'])<= {'kernelspec','language_info'}
            counts=[]
            for cell in nb['cells']:
                assert not cell.get('metadata') and not cell.get('attachments')
                if cell['cell_type']=='code':
                    counts.append(cell['execution_count'])
                    assert cell['execution_count'] is not None
                    for output in cell.get('outputs',[]):
                        assert output['output_type']!='error'
                        assert not output.get('metadata')
                        assert set(output.get('data',{})) <= {'text/plain','text/html'}
            assert counts==list(range(1,len(counts)+1)), 'Execution history is not sequential'
            notebooks+=1
        texts+=1
    assert notebooks>=1 and images>=1
    result={'text_artifacts_checked':texts,'charts_metadata_checked':images,
            'executed_notebooks_checked':notebooks,'private_identifier_intersections':0}
    print(result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir',required=True)
    parser.add_argument('--notebook',action='append',help='Explicit public notebook basename; default scans all notebooks')
    args=parser.parse_args()
    check(Path(__file__).resolve().parents[1],args.source_dir,args.notebook)
