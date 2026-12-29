"""Export only the crowded-scene fusion figures from the reviewed pilot."""
import json
import math
import subprocess
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def export(root, assets):
    folder = Path(assets) / "full_slot_backbones_dev_66ca315724cc"
    out = folder / "crowding_fusion_figures"
    out.mkdir(exist_ok=True)
    pilot = read(folder / "crowding_dev_20261209T204724672803Z.json")
    roles = read(folder / "crowding_person_roles_v1.json")["roles"]
    boxes = read(Path(pilot["archive"]) / "detector/detections.json")
    rows = read(Path(assets) / "target_dev_review_152770f2a4b9/sample_manifest.json")
    by_tag = {row["review_id"]:row for row in rows}

    # One example per outcome, chosen in the original query order.
    examples = {}
    counts = Counter()
    for row in sorted(pilot["choices"], key=lambda r:r["query"]):
        tag = row["tag"]
        outcome = roles[tag+"/P00"], roles[tag+"/"+row["chosen"]]
        counts[outcome] += 1
        examples.setdefault(outcome, row)

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(out/f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    for outcome,name in [(("other","target"),"text_corrects_selection"),
                         (("target","other"),"text_selects_distractor")]:
        if outcome not in examples:
            continue
        row = examples[outcome]
        tag = row["tag"]
        with Image.open(Path(root)/by_tag[tag]["file_path"]) as im:
            image = im.convert("RGB")
        candidates = {b["candidate"]:b["box_xyxy"] for b in boxes[tag]}
        fig, axes = plt.subplots(1,3,figsize=(9,4.6),layout="constrained")
        fig.suptitle(textwrap.fill(row["caption"],85),fontsize=11)
        for ax,title,key in zip(axes[:2],("Detector selection","Text-guided fusion"),("P00",row["chosen"])):
            x,y,u,v = candidates[key]
            target = roles[tag+"/"+key]=="target"
            color = "#007755" if target else "#b23626"
            ax.imshow(image)
            ax.add_patch(Rectangle((x,y),u-x,v-y,fill=False,edgecolor=color,
                                   linewidth=2.5,linestyle="-" if target else "--"))
            ax.set_title(title)
            ax.set_xlabel("Reviewed target" if target else "Other person",color=color)
        x,y,u,v = candidates[row["chosen"]]
        axes[2].imshow(image.crop((math.floor(x),math.floor(y),math.ceil(u),math.ceil(v))))
        axes[2].set_title("Fusion-selected crop")
        axes[2].set_xlabel(f"Reviewed example {tag}")
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
        save(fig,name)

    keys = [("target","target"),("other","target"),("target","other"),("other","other")]
    assert sum(counts[k] for k in keys)==len(pilot["choices"])==44
    fig,ax = plt.subplots(figsize=(7,3.2),layout="constrained")
    vals = [counts[k] for k in keys]
    bars = ax.barh(["Both select target","Fusion alone selects target",
                    "Detector alone selects target","Both select another person"],vals,
                   color=["#788897","#008462","#c07435","#a8afb4"])
    ax.bar_label(bars,padding=4)
    ax.invert_yaxis()
    ax.set_xlim(0,44)
    ax.set_xlabel("Reviewed descriptions (44 descriptions of 22 people)")
    save(fig,"paired_selection")

    dot = """digraph Selection {
      graph [rankdir=LR, bgcolor=white, pad=0.2, nodesep=.32, ranksep=.45];
      node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12,
            color="#657783", fillcolor="#edf2f4", margin="0.13,0.10"];
      edge [color="#48606c", arrowsize=.7];
      scene [label="Crowded image"]; detector [label="Person detector"];
      crop [label="Candidate crops"]; query [label="Text description"];
      first [label="Image-text matcher 1"]; second [label="Image-text matcher 2"];
      fuse [label="Normalize each score vector\nFuse scores: 0.69 / 0.31",fillcolor="#d9efe9"];
      pick [label="Highest-scoring crop\nSelected person",fillcolor="#d9efe9"];
      scene -> detector -> crop; crop -> first; crop -> second;
      query -> first; query -> second; first -> fuse; second -> fuse; fuse -> pick;
    }"""
    src = out/"crowding_fusion.dot"
    src.write_text(dot,encoding="utf-8")
    for ext in ("svg","pdf","png"):
        subprocess.run(["dot",f"-T{ext}","-Gdpi=300",str(src),"-o",str(out/f"crowding_fusion.{ext}")],check=True)
    print("CROWDING_FIGURES_READY",out)

if __name__=="__main__":
    export(root, ASSETS)
