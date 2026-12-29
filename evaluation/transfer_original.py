"""Development-only fixed-weight three-seed fusion probe. Run in the initialized notebook."""
import ast
import gc
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

def probe(seed, dev, image_root, base_scores):
    src = Path("/content/full_slot_backbones_dev.py")
    raw = src.read_bytes()
    directory = ASSETS / ("full_slot_backbones_dev_" + hashlib.sha256(raw).hexdigest()[:12])
    branch = directory / f"B_{seed}"
    assert (branch / "done.json").is_file(), f"Completed {branch.name} required: {branch}"
    protocol = json.loads((directory/"protocol.json").read_text())
    # Load the exact training definitions, omitting the training entry point.
    tree = ast.parse(raw)
    entry = tree.body.pop()
    assert isinstance(entry, ast.Expr) and ast.unparse(entry.value) == "run()"
    evaluate_fn = next(n for n in tree.body if getattr(n,"name",None)=="evaluate")
    assert isinstance(evaluate_fn.body[-1], ast.Return)
    evaluate_fn.body[-1].value = ast.Name(id="matrix", ctx=ast.Load())
    ns = dict(globals())
    exec(compile(ast.fix_missing_locations(tree), str(src), "exec"), ns)
    ns.update(dev=dev, root=image_root)
    model.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    repo = ns["BACKBONES"]["B"]
    rev = protocol["revisions"]["B"]
    tok = ns["AutoTokenizer"].from_pretrained(repo,revision=rev)
    net = ns["Retrieval"](repo,rev,model)
    net.load_state_dict(torch.load(branch/"best_model.pth", map_location="cpu", weights_only=True))
    b = ns["evaluate"](net.cuda(),tok)
    del net
    gc.collect()
    torch.cuda.empty_cache()

    return b

def evaluate_transfer():
    import kagglehub
    from datetime import datetime, timezone
    assert all(r["split"] == "val" for r in dev)
    assert ap.shape == (3, 101, 3386) and gap_delta.shape == (3, 3386)
    assert tuple(seeds_used) == (42, 1024, 2026)
    candidates = []
    for slope in (0., -.5, .5, -1., 1., -2., 2.):
        for centre in range(101):
            weights = weights_for(centre, slope)
            value = ap[np.arange(3)[:, None], weights, np.arange(3386)].mean()
            candidates.append((float(value), centre, slope))
    _, centre, slope = max(candidates, key=lambda item: item[0])
    fixed_pct = int(ap.mean(axis=(0, 2)).argmax())
    frozen = dict(centre=centre, slope=slope, fixed_B_percent=fixed_pct,
                  fit_split="CUHK development", objective="mean mAP across three seeds")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = Path(grid_path).parent / ("transfer_gap_" + stamp)
    dest.mkdir()
    (dest/"frozen.json").write_text(json.dumps(frozen, indent=2))
    print("CUHK_RULE_FROZEN", frozen, flush=True)
    cache = Path(kagglehub.dataset_download("hoanggv/tbps-benchmark/versions/1"))
    matches = [p for p in cache.rglob("data_captions.json") if "rstp" in p.parent.name.lower()]
    if len(matches) != 1:
        raise ValueError(f"Expected one RSTP manifest; found {matches}")
    manifest = matches[0]
    rows = [dict(r, file_path=r["img_path"]) for r in json.loads(manifest.read_text()) if r["split"] == "test"]
    gallery = manifest.parent / "imgs"
    paths = [gallery/r["file_path"] for r in rows]
    captions = [c for r in rows for c in r["captions"]]
    assert len(paths)==len(set(paths))==1000 and len(captions)==2000
    assert len({r["id"] for r in rows})==200 and all(p.is_file() for p in paths)
    model.cuda().eval()
    plot_scores = embeddings(paths,captions)[0]
    ids = np.array([r["id"] for r in rows])
    src = np.repeat(np.arange(len(rows)),[len(r["captions"]) for r in rows])
    def zscore(x):
        return (x-x.mean(axis=1, keepdims=True))/x.std(axis=1, keepdims=True).clip(1e-8)

    az = zscore(plot_scores)
    all_runs = {}
    vectors = {}
    for seed in (42,1024,2026):
        bz = zscore(probe(seed, rows, gallery, plot_scores))
        assert bz.shape == az.shape == (2000,1000)
        delta = top_gap(bz) - top_gap(az)
        if slope == 0 or centre in (0,100):
            pct = np.full(len(delta), centre)
        else:
            logits = np.log(centre/(100-centre)) + slope*delta
            pct = np.rint(100/(1+np.exp(-np.clip(logits,-40,40))))
        rules = {"fixed31": .31, "calibrated_fixed": fixed_pct/100,
                 "adaptive": pct.astype(az.dtype)[:,None]/100}
        all_runs[seed] = {}
        for name, weight in rules.items():
            summary, per = retrieval_metrics((1-weight)*az + weight*bz,ids[src],ids,src)
            all_runs[seed][name] = {m: float(summary[m]) for m in ("mAP","Rank1")}
            vectors.setdefault(name, []).append(np.stack([per["AP"], per["rank"]==1]))
        print("RSTP seed",seed,all_runs[seed],flush=True)
    means = {name: np.mean(values,axis=0) for name,values in vectors.items()}
    metrics = ("mAP","Rank1")
    aggregate = {name: dict(zip(metrics,(100*v.mean(axis=1)).tolist())) for name,v in means.items()}
    ci = {name: {m: paired_identity_ci(means[name][i],means["adaptive"][i],ids[src])
                 for i,m in enumerate(metrics)} for name in ("calibrated_fixed","fixed31")}
    result = dict(frozen=frozen,per_seed=all_runs,mean_percent=aggregate,adaptive_minus=ci)
    (dest/"rstp_results.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(mean_percent=aggregate,adaptive_minus=ci),indent=2))
    print("RSTP_ADAPTIVE_TRANSFER_READY",dest)

evaluate_transfer()
