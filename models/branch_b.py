import torch.nn.functional as F
from torch.utils.data import DataLoader
sys.path.insert(0,str(REPO))
# Fresh runtime matters: `model` and `datasets` must be PLOT modules.
import model as plot_module
assert Path(plot_module.__file__).resolve().is_relative_to(REPO.resolve()), plot_module.__file__
from model import build_model_local_slot_detachRecon
from datasets.bases import ImageDataset, TextDataset
from datasets.build import build_transforms
from utils.metrics_local_slot import Evaluator
audit=json.loads((ASSETS/'CUHK_strict_load_audit.json').read_text())
assert audit['strict_load_ok']
args=SimpleNamespace(**audit['args']); args.img_size=tuple(args.img_size)
args.training=False; args.vis_f=False; args.num_workers=0
assert args.img_size==(384,128) and args.num_slots==8
torch.manual_seed(20261201); torch.cuda.manual_seed_all(20261201)
torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
model=build_model_local_slot_detachRecon(args,num_classes=11003).cpu().float()
payload=torch.load(CKPT,map_location='cpu',weights_only=True,mmap=True)
state=payload['model']
if all(k.startswith('module.') for k in state): state={k[7:]:v for k,v in state.items()}
model.load_state_dict(state,strict=True)
del payload,state; gc.collect()
model=model.cuda().eval(); model.requires_grad_(False)
transform=build_transforms(args.img_size,is_train=False)

@torch.inference_mode()
def embeddings(image_paths,captions):
    il=DataLoader(ImageDataset(list(range(len(image_paths))),list(map(str,image_paths)),transform),
                  batch_size=8,shuffle=False,num_workers=0)
    tl=DataLoader(TextDataset(list(range(len(captions))),captions,text_length=args.text_length),
                  batch_size=8,shuffle=False,num_workers=0)
    q,g,qi,gi,ql,gl,*_=Evaluator(il,tl,args)._compute_embedding(model,None,999)
    assert qi.cpu().tolist()==list(range(len(captions)))
    assert gi.cpu().tolist()==list(range(len(image_paths)))
    weights=F.softmax(model.text_slot_classifier(q),dim=1).cpu().numpy()
    glob=(F.normalize(q,dim=1)@F.normalize(g,dim=1).T).cpu().numpy()
    ql,gl=F.normalize(ql,dim=2),F.normalize(gl,dim=2)
    parts=torch.stack([(ql[:,k]@gl[:,k].T).cpu() for k in range(args.num_slots)],dim=1).numpy()
    scores=glob+3*np.einsum('qkg,qk->qg',parts,weights)
    assert np.isfinite(scores).all()
    return scores,glob,parts,weights
paths=[root/r['file_path'] for r in dev]
captions=[c for r in dev for c in r['captions']]
query_ids=np.array([r['id'] for r in dev for c in r['captions']])
gallery_ids=np.array([r['id'] for r in dev])
source_indices=np.array([i for i,r in enumerate(dev) for c in r['captions']])
t0=time.perf_counter(); torch.cuda.reset_peak_memory_stats()
base_scores,global_scores,part_scores,text_weights=embeddings(paths,captions)
baseline,per_query=retrieval_metrics(base_scores,query_ids,gallery_ids,source_indices)
# Independent agreement with the pinned official metric implementation.
from utils.metrics_local_slot import rank as official_rank
cmc,omap,oinp,_=official_rank(torch.from_numpy(base_scores),torch.from_numpy(query_ids),torch.from_numpy(gallery_ids))
assert abs(float(omap)-baseline['mAP'])<1e-3
assert abs(float(oinp)-baseline['mINP'])<1e-3
assert abs(float(cmc[0])-baseline['Rank1'])<1e-3
save_json(RUN/'baseline_summary.json',dict(**baseline,seconds=time.perf_counter()-t0,
    peak_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3,scope='development',
    source_manifest_sha256=HASHES['development']))
save_json(RUN/'gallery_manifest.json',dev)
np.savez_compressed(RUN/'baseline_scores.npz',scores=base_scores,global_scores=global_scores,
    part_scores=part_scores,text_weights=text_weights,query_ids=query_ids,gallery_ids=gallery_ids,
    source_indices=source_indices,**{k:v for k,v in per_query.items() if k!='identity'})
print(baseline)
# A discrepancy triggers diagnosis, not fitting to the historical number.
assert abs(baseline['mAP']-72.943260)<.05, 'Baseline drift: inspect source/data/precision before additions.'
print('PLOT_DEVELOPMENT_BASELINE_READY')
