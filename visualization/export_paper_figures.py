"""Export thesis figures from the CUHK Colab session and its archived runs."""
import json
import textwrap
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def export():
    assets = Path(ASSETS)
    gallery = Path(root)
    folder = assets/"full_slot_backbones_dev_66ca315724cc"
    output = folder/"paper_figures_v1"
    output.mkdir(exist_ok=True)
    notes = {}
    def finish(fig,name,caption):
        for ext in ("pdf","png"):
            fig.savefig(output/f"{name}.{ext}",dpi=300,bbox_inches="tight",facecolor="white")
        plt.close(fig)
        notes[name] = caption
        (output/"captions.json").write_text(json.dumps(notes,indent=2),encoding="utf-8")
        print(name,flush=True)
    def photo(ax,path):
        with Image.open(path) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_xticks([])
        ax.set_yticks([])
    sample = read(assets/"target_dev_review_152770f2a4b9"/"sample_manifest.json")
    bytag = {r["review_id"]:r for r in sample}
    pilot = read(folder/"crowding_dev_20261209T204724672803Z.json")
    boxes = read(Path(pilot["archive"])/"detector"/"detections.json")
    roles = read(folder/"crowding_person_roles_v1.json")["roles"]
    choices = sorted(pilot["choices"],key=lambda r:r["query"])
    cases = {}
    for r in choices:
        tag = r["tag"]
        pair = (roles[tag+"/P00"],roles[tag+"/"+r["chosen"]])
        cases.setdefault(pair,r)
    fig,axes = plt.subplots(2,2,figsize=(7,9))
    for row,(pair,title) in enumerate([(("other","target"),"Text corrects the detector"),
                                       (("target","other"),"Detector selects the target")]):
        r = cases[pair]
        tag = r["tag"]
        for ax,candidate,method in zip(axes[row],["P00",r["chosen"]],["Detector","Text-guided fusion"]):
            photo(ax,gallery/bytag[tag]["file_path"])
            rec = next(b for b in boxes[tag] if b["candidate"]==candidate)
            x,y,u,v = rec["box_xyxy"]
            role = roles[tag+"/"+candidate]
            ax.add_patch(Rectangle((x,y),u-x,v-y,fill=False,lw=2.4,
                                   edgecolor="#008657" if role=="target" else "#bd382c",
                                   linestyle="-" if role=="target" else "--"))
            ax.set_title(f"{method} · {role}",fontsize=10)
        axes[row,0].set_ylabel(f"{tag} · {title}",fontsize=9)
        axes[row,0].set_xlabel(textwrap.fill(r["caption"],52),fontsize=8)
    fig.tight_layout()
    finish(fig,"crowded_selection","First reviewed disagreement in each direction, by query order. Solid green: reviewed target; dashed red: other person. CUHK development, seed 42. Detector 42/44; text-guided fusion 41/44.")
    occ = read(folder/"occlusion_dev_seed42_20261209T203750Z.json")
    cond = ["clean_0","lower_20","lower_30","middle_20","middle_30"]
    fig = plt.figure(figsize=(10,6),layout="constrained")
    grid = fig.add_gridspec(2,5,height_ratios=[1,1.3])
    with Image.open(gallery/bytag["D17"]["file_path"]) as im:
        original = im.convert("RGB")
    labels = ["Clean","Lower 20%","Lower 30%","Middle 20%","Middle 30%"]
    for i,key in enumerate(cond):
        pos,pct = key.split("_")
        im = original.copy()
        w,h = im.size
        k = round(h*int(pct)/100)
        if k:
            y = h-k if pos=="lower" else (h-k)//2
            im.paste((123,117,104),(0,y,w,y+k))
        ax = fig.add_subplot(grid[0,i])
        ax.imshow(im)
        ax.axis("off")
        ax.set_title(labels[i],fontsize=10)
    ax = fig.add_subplot(grid[1,:])
    for method,label,marker in [("PLOT_parts_plus_global","PLOT","o"),("B","Branch B","s"),("fusion","Fixed fusion 69/31","D")]:
        ax.plot(labels,[occ[c][method]["mAP"]["drop_pp"] for c in cond],marker=marker,label=label)
    ax.set_ylabel("Decrease from clean mAP (percentage points)")
    ax.legend(frameon=False)
    ax.grid(axis="y",alpha=.2)
    finish(fig,"synthetic_occlusion","Example mask placement on D17; curves summarize all development queries, seed 42. Under lower 30% occlusion, fusion reduced the mAP drop versus PLOT by 0.785 pp (paired 95% CI 0.434 to 1.158).")
    transfer = read(folder/"transfer_gap_20261209T192724692944Z"/"rstp_results.json")
    fig,axes = plt.subplots(1,2,figsize=(8,3.3),layout="constrained")
    for ax,metric in zip(axes,["mAP","Rank1"]):
        for seed,run in transfer["per_seed"].items():
            ax.plot(["Fixed 31% B","Fixed 33% B","Adaptive"],[run[m][metric] for m in ("fixed31","calibrated_fixed","adaptive")],marker="o",label=seed)
        ax.set_ylabel(metric+" (%)")
        ax.grid(axis="y",alpha=.2)
    axes[1].legend(title="Training seed",fontsize=8)
    finish(fig,"external_transfer","Transfer from CUHK to RSTP without target training. Connected points correspond to the same checkpoint; all weights and adaptive parameters were chosen on CUHK development.")
    import kagglehub
    cache = Path(kagglehub.dataset_download("hoanggv/tbps-benchmark/versions/1"))
    manifest, = [p for p in cache.rglob("data_captions.json") if "rstp" in p.parent.name.lower()]
    rstp = sorted((r for r in read(manifest) if r["split"]=="train"),key=lambda r:str(r["img_path"]))
    cuhk = sorted((r for r in read(gallery.parent/"reid_raw.json") if r["split"]=="train"),key=lambda r:r["file_path"])
    fig,axes = plt.subplots(2,2,figsize=(8,8),layout="constrained")
    for axs,rows,base,field,name in [(axes[0],cuhk,gallery,"file_path","CUHK-PEDES"),(axes[1],rstp,manifest.parent/"imgs","img_path","RSTPReid")]:
        selected = [rows[0],next(r for r in rows if r["id"]!=rows[0]["id"])]
        for ax,r in zip(axs,selected):
            photo(ax,base/r[field])
            ax.set_title(name)
            ax.set_xlabel(textwrap.fill(r["captions"][0],45),fontsize=8)
    finish(fig,"dataset_examples","Two distinct training identities per dataset; original human captions. Examples selected in image-path order.")
    if all(k in globals() for k in ("plot_z","b_scores","dev")):
        paths = [gallery/r["file_path"] for r in dev]
        gids = np.asarray([r["id"] for r in dev])
        src = np.repeat(np.arange(len(dev)),[len(r["captions"]) for r in dev])
        captions = [c for r in dev for c in r["captions"]]
        base = np.asarray(plot_z)
        fused = .69*base+.31*b_scores[42]
        assert base.shape==fused.shape==(len(src),len(paths))
        a = gids[base.argmax(1)]==gids[src]
        b = gids[fused.argmax(1)]==gids[src]
        for label,mask in [("gain",~a & b),("loss",a & ~b)]:
            idx = np.flatnonzero(mask)
            if not len(idx):
                continue
            q = int(idx[0])
            fig,axes = plt.subplots(2,10,figsize=(13,4),layout="constrained")
            fig.suptitle(textwrap.fill(captions[q],100),fontsize=11)
            for axs,scores,title in [(axes[0],base,"PLOT"),(axes[1],fused,"Fusion")]:
                for rank,(ax,j) in enumerate(zip(axs,np.argsort(-scores[q],kind="stable")[:10]),1):
                    photo(ax,paths[j])
                    match = gids[j]==gids[src[q]]
                    ax.set_title(f"{rank} {'+' if match else '−'}",fontsize=9)
                    for edge in ax.spines.values():
                        edge.set_color("#008657" if match else "#bd382c")
                        edge.set_linewidth(2)
                axs[0].set_ylabel(title)
            finish(fig,"retrieval_"+label,f"First development {label} at Rank-1 in manifest order; query index {q}, seed 42. Green (+) indicates a matching identity. Gallery includes the source image.")
    else:
        print("Top-10 panels require plot_z, b_scores and dev from ADAPTIVE_INPUTS_READY.")
    print("PAPER_FIGURES_READY",output)
export()
