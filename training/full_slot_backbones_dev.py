"""Run from the CUHK notebook after input lock, metrics and baseline cells."""
import copy
import gc
import hashlib
import json
import math
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import CLIPModel, AutoTokenizer
from huggingface_hub import model_info

SEEDS = (42, 1024, 2026)
EPOCHS = 3
MICRO_BATCH = 16
ACCUMULATION = 4
BACKBONES = {"A": "openai/clip-vit-base-patch16", "B": "openai/clip-vit-large-patch14"}

def clean(text):
    return " ".join(unicodedata.normalize("NFC", text).split())

def atomic(path, writer):
    tmp = path.with_name(path.name + ".tmp")
    writer(tmp)
    tmp.replace(path)

def save(path, obj):
    atomic(path, lambda tmp: tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf8"))

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def prepare():
    assert all(r["split"] == "train" for r in train)
    assert all(r["split"] == "val" for r in dev)
    assert not ({r["id"] for r in train} & {r["id"] for r in dev})
    plan = ASSETS / "studied_workflow_20261202T073345_518919Z/caption_training_plan.json"
    accepted = json.loads(plan.read_text())["accepted"]
    assert len(accepted) == 251 and set(accepted) <= {r["file_path"] for r in train}
    records, excluded = [], []
    for r in train:
        name = r["file_path"]
        try:
            with Image.open(root / name) as im:
                im.convert("RGB").load()
        except (OSError, ValueError) as exc:
            excluded.append([name, str(exc)])
            continue
        texts = [clean(c) for c in r["captions"]]
        if name in accepted:
            # Preserve the previous second-caption substitution policy.
            texts[1:2] = [clean(accepted[name])]
        texts = list(dict.fromkeys(c for c in texts if c))
        if texts:
            records.append(dict(file_path=name, id=r["id"], captions=texts))
        else:
            excluded.append([name, "no usable caption"])
    return records, excluded

normalize = transforms.Compose([transforms.ToTensor(), transforms.Normalize(
    (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])

def picture(name):
    with Image.open(root / name) as im:
        return normalize(ImageOps.pad(im.convert("RGB"), (224, 224),
                         method=Image.Resampling.BICUBIC, color=(123, 117, 104)))

class Pairs:
    def __init__(self, rows):
        self.items = [(r["file_path"], c, r["id"]) for r in rows for c in r["captions"]]
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        name, c, pid = self.items[i]
        return picture(name), c, pid

class Retrieval(nn.Module):
    def __init__(self, repo, revision, reference):
        super().__init__()
        self.clip = CLIPModel.from_pretrained(repo, revision=revision)
        self.clip.gradient_checkpointing_enable()
        width = self.clip.config.projection_dim
        self.bridge = nn.Linear(width, 512, bias=False)
        nn.init.orthogonal_(self.bridge.weight)
        if width == 512:
            nn.init.eye_(self.bridge.weight)
        self.slots = nn.Parameter(reference.slots.detach().float().clone())
        self.visual_parts = copy.deepcopy(reference.slot_attention).float()
        self.text_parts = copy.deepcopy(reference.slot_attention_t).float()
        self.weights = copy.deepcopy(reference.text_slot_classifier).float()
        self.requires_grad_(True)

    def image(self, x):
        tower = self.clip.vision_model
        h = tower.post_layernorm(tower(pixel_values=x).last_hidden_state)
        h = self.bridge(self.clip.visual_projection(h))
        slots, _ = self.visual_parts(self.slots, h[:, 1:])
        return F.normalize(h[:, 0].float()), F.normalize(slots[-1].float(), dim=-1)

    def text(self, tok):
        out = self.clip.text_model(**tok)
        h = self.bridge(self.clip.text_projection(out.last_hidden_state))
        g = self.bridge(self.clip.text_projection(out.pooler_output))
        valid = tok["attention_mask"].bool().clone()
        valid.scatter_(1, (valid.sum(1)-1)[:, None], False)
        valid[:, 0] = False
        slots, _ = self.text_parts(self.slots, h, mask=~valid)
        return F.normalize(g.float()), F.normalize(slots[-1].float(), dim=-1), self.weights(g).float().softmax(-1)

def score(text, image):
    q,t,w = text
    g,v = image
    return q @ g.T + 3 * torch.einsum("qkd,gkd,qk->qg", t, v, w)

def tokenize(tokenizer, captions):
    return tokenizer(list(captions), padding="max_length", max_length=77,
                     truncation=True, return_tensors="pt").to("cuda")

@torch.no_grad()
def evaluate(net, tokenizer):
    net.eval()
    imgs, txt = [], []
    captions = [c for r in dev for c in r["captions"]]
    with torch.autocast("cuda", dtype=torch.float16):
        for i in range(0,len(dev),8):
            batch = torch.stack([picture(r["file_path"]) for r in dev[i:i+8]]).cuda()
            imgs.append(net.image(batch))
        for i in range(0,len(captions),16):
            txt.append(net.text(tokenize(tokenizer,captions[i:i+16])))
    gallery = tuple(torch.cat(x) for x in zip(*imgs))
    matrix = torch.cat([score(x, gallery).cpu() for x in txt]).numpy()
    gids = np.array([r["id"] for r in dev])
    src = np.repeat(np.arange(len(dev)), [len(r["captions"]) for r in dev])
    return retrieval_metrics(matrix, gids[src], gids, src)

def fit(branch, seed, revision, data, folder):
    folder.mkdir(exist_ok=True)
    if (folder/"done.json").exists():
        return
    repo = BACKBONES[branch]
    seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    net = Retrieval(repo, revision, model).cuda()
    groups = [{"params":net.clip.parameters(),"lr":1e-5},
              {"params":[p for n,p in net.named_parameters() if not n.startswith("clip.")],"lr":1e-4}]
    opt = torch.optim.AdamW(groups, foreach=False)
    scaler = torch.amp.GradScaler("cuda")
    n_batches = math.ceil(len(data)/MICRO_BATCH)
    steps = math.ceil(n_batches/ACCUMULATION)*EPOCHS
    warm = max(1,steps//10)
    def factor(s):
        if s < warm:
            return (s+1)/warm
        return 0.5*(1+math.cos(math.pi*(s-warm)/max(1,steps-warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    latest = folder/"last.pth"
    start, best = 0, -1
    if latest.exists():
        state = torch.load(latest,map_location="cpu",weights_only=True)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        start,best = state["epoch"],state["best"]
        del state
    for epoch in range(start,EPOCHS):
        seed_all(seed+epoch)
        loader = DataLoader(data,batch_size=MICRO_BATCH,shuffle=True,num_workers=0,
                            generator=torch.Generator().manual_seed(seed+epoch))
        net.train()
        opt.zero_grad(set_to_none=True)
        for i,(x,c,pid) in enumerate(loader):
            with torch.autocast("cuda",dtype=torch.float16):
                t = net.text(tokenize(tokenizer,c))
                v = net.image(x.cuda())
            z = score(t,v)/0.07
            pid = pid.cuda()
            target = (pid[:,None]==pid).float()
            target /= target.sum(1,keepdim=True)
            loss = -0.5*(target*(z.log_softmax(1)+z.T.log_softmax(1))).sum(1).mean()
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss at {branch}/{seed}/{epoch}/{i}")
            window = min(ACCUMULATION,len(loader)-(i//ACCUMULATION)*ACCUMULATION)
            scaler.scale(loss/window).backward()
            if (i+1)%ACCUMULATION==0 or i+1==len(loader):
                scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= scale:
                    sched.step()
                opt.zero_grad(set_to_none=True)
            if (i+1)%100==0:
                print(branch,seed,epoch+1,i+1,"/",len(loader),float(loss.detach()),flush=True)
        metrics, per = evaluate(net,tokenizer)
        print(branch,seed,epoch+1,metrics,flush=True)
        save(folder/f"epoch_{epoch+1}.json",metrics)
        if metrics["mAP"] > best:
            best = metrics["mAP"]
            atomic(folder/"best_model.pth",lambda p:torch.save(net.state_dict(),p))
            with (folder/"best_queries.npz").open("wb") as f:
                np.savez(f,**per)
        atomic(latest,lambda p:torch.save(dict(net=net.state_dict(), opt=opt.state_dict(),
               sched=sched.state_dict(),scaler=scaler.state_dict(),epoch=epoch+1,best=best),p))
    save(folder/"done.json",{"best_dev_mAP":best})

def run():
    model.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    tag=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    folder=ASSETS/f"full_slot_backbones_dev_{tag}"
    folder.mkdir(exist_ok=True)
    cache=folder/"clean_train.json"
    if not cache.exists():
        rows,rejected=prepare()
        save(folder/"excluded.json",rejected)
        save(cache,rows)
    data=Pairs(json.loads(cache.read_text()))
    protocol=folder/"protocol.json"
    if not protocol.exists():
        save(protocol,dict(revisions={k:model_info(v).sha for k,v in BACKBONES.items()},
             seeds=SEEDS,epochs=EPOCHS,train_pairs=len(data),train_sha=HASHES["train"],
             dev_sha=HASHES["development"],checkpoint=sha(CKPT),micro_batch=MICRO_BATCH,
             accumulation=ACCUMULATION,selection="best development mAP"))
    rev=json.loads(protocol.read_text())["revisions"]
    result={}
    for seed in SEEDS:
        for b in BACKBONES:
            fit(b,seed,rev[b],data,folder/f"{b}_{seed}")
            gc.collect()
            torch.cuda.empty_cache()
        with np.load(folder/f"A_{seed}/best_queries.npz") as a, np.load(folder/f"B_{seed}/best_queries.npz") as b:
            assert np.array_equal(a["identity"],b["identity"])
            result[str(seed)]={m:float(100*(y.mean()-x.mean())) for m,x,y in
                      [("mAP",a["AP"],b["AP"]),("Rank1",a["rank"]==1,b["rank"]==1)]}
        # Optional reviewed dev labels keyed by source image file_path.
        label_file = ASSETS / "development_visibility_labels.json"
        labels = json.loads(label_file.read_text()) if label_file.exists() else {}
        with np.load(folder/f"A_{seed}/best_queries.npz") as a, np.load(folder/f"B_{seed}/best_queries.npz") as b:
            groups = {}
            for name in ("crowded", "occluded", "bag"):
                selected = np.array([labels.get(r["file_path"], {}).get(name) is True
                                     for r in dev for _ in r["captions"]])
                groups[name] = {"queries": int(selected.sum())}
                if selected.any():
                    groups[name].update(
                        mAP_delta_pp=float(100*(b["AP"][selected]-a["AP"][selected]).mean()),
                        Rank1_delta_pp=float(100*((b["rank"][selected]==1).mean()-
                                                   (a["rank"][selected]==1).mean())))
            result[str(seed)]["reviewed_subgroups"] = groups
        save(folder/"B_minus_A.json",result)
    for m in ("mAP","Rank1"):
        values=[result[str(s)][m] for s in SEEDS]
        print(m,"B-A mean / SD (pp)",np.mean(values),np.std(values,ddof=1))
    print("FULL_SLOT_BACKBONES_DEV_READY",folder)
run()
