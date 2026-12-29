from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone
import json, hashlib, subprocess, sys, os, time, gc
import numpy as np
from PIL import Image
ASSETS=Path('/content/drive/MyDrive/ForenReID/PLOT_official_assets')
REPO=Path('/content/PLOT_source_audit/official_repo')
CKPT=Path('/content/PLOT_checkpoint_audit/CUHK_best.pth')
SAMPLE=ASSETS/'target_dev_review_152770f2a4b9'
COMMIT='cf5690165b1063b8dc0b6302641d78a7b65d059c'
HASHES={'train':'68049e7fe922ca033955d75504e8720524ed6d0cbf697591a6fcc22af9d99061',
        'development':'db66449d23882556251c40cde8d83905e593ed6c614804d6a4744336977e5035'}
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''): h.update(chunk)
    return h.hexdigest()
def save_json(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==COMMIT
assert not subprocess.check_output(['git','-C',str(REPO),'status','--porcelain','--untracked-files=no'],text=True).strip()
assert sha(CKPT)=='e045759993c89fca1ed1b52488cd762cd6a23e5d43a763c64db1b48c13c49fdd'
splits={}
for name,digest in HASHES.items():
    path=ASSETS/'training_protocol_v1'/f'{name}_manifest.json'
    assert sha(path)==digest, name
    splits[name]=json.loads(path.read_text())
train,dev=splits['train'],splits['development']
assert all(r['split']=='train' for r in train)
assert all(r['split']=='val' for r in dev)
assert {r['id'] for r in train}.isdisjoint(r['id'] for r in dev)
assert len(dev)==1692 and sum(len(r['captions']) for r in dev)==3386
assert len({r['id'] for r in dev})==550
assert sha(SAMPLE/'sample_manifest.json')=='152770f2a4b9e7e8838a713d5b3a5a54b46a407de77836a62f6ac79aaee8521e'
sample=json.loads((SAMPLE/'sample_manifest.json').read_text())
assert len(sample)==48 and {r['review_id'] for r in sample}=={f'D{i:02d}' for i in range(48)}
root=Path(root)
lookup={r['file_path']:r for r in dev}
for row in sample:
    assert row['split']=='development' and row['file_path'] in lookup
    assert row['captions']==lookup[row['file_path']]['captions']
    assert row['identity']==lookup[row['file_path']]['id']
    assert sha(root/row['file_path'])==row['image_sha256']
for row in dev: assert (root/row['file_path']).is_file(),row['file_path']
RUN=ASSETS/('studied_workflow_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
RUN.mkdir()
save_json(RUN/'protocol.json',dict(dataset='CUHK-PEDES',scope='development',
    manifests=HASHES,source_commit=COMMIT,checkpoint_sha256=sha(CKPT),
    sample_sha256=sha(SAMPLE/'sample_manifest.json'),test_accessed=False,verification_accessed=False,
    detector_threshold=.30,text_threshold=.25,caption_policy='unchanged',
    target_selection_scope='within-image diagnostic, never gallery identity reassignment',
    packages={n:__import__('importlib.metadata',fromlist=['version']).version(n)
              for n in ['torch','torchvision','transformers','numpy','Pillow']}))
print('INPUTS_LOCKED',RUN)
