# QAF-ReID
## Query-Adaptive Score Fusion for Text-to-Image Person Retrieval

**Ali B. Mohammed and Hussam J. Mohammed** · University of Anbar, Iraq

[Main notebook](notebooks/QAF_ReID.ipynb) · [Fusion code](fusion/adaptive_fusion.py) · [Configuration](configs/protocol.json) · [Reported results](results/reported.csv)

Two vision–language models can rank different pedestrians first for the same description. QAF-ReID measures how far each model’s top score lies above its next nine scores. It uses the difference between these margins to assign one pair of weights to the entire query.

**What runs immediately?** The NumPy example and the default notebook run on synthetic scores without a GPU. Replaying the study requires saved scores. Training requires additional data, checkpoints and project files.

## Quick start

From the project root, install the numerical dependency.

```bash
python -m pip install -r requirements.txt
```

Run this example from the same directory. Both models agree on the first query. On the second, the L-branch gives a different candidate a much higher score.

```python
import numpy as np
from fusion.adaptive_fusion import fuse

b = np.tile(np.arange(10, dtype=float), (2, 1))
l = b.copy()
l[1, 0] = 30

scores, w_l = fuse(b, l)
top3 = np.argsort(-scores, axis=1, kind="stable")[:, :3]
print("L weights", w_l)
print("Top three gallery indices", top3)
assert np.isclose(w_l[0], 0.44) and w_l[1] > w_l[0]
```

Open [QAF_ReID.ipynb](notebooks/QAF_ReID.ipynb) in Jupyter for the complete walkthrough. In Colab, open the notebook and upload an archive named `/content/QAF-ReID.zip` containing a top-level `QAF-ReID/` directory. Keep `TRAIN=False`, `DEV=None`, `FOLDS=None` and `RSTP={}` for the demo. The last cell reads historical study results from a CSV.

## Architecture

```mermaid
flowchart TD
    G["Gallery images"] --> B["B · CLIP ViT-B/16"]
    G --> L["L · CLIP ViT-L/14"]
    Q["Full text query"] --> B
    Q --> L
    B --> ZB["Global and part matching → standardized B scores"]
    L --> ZL["Global and part matching → standardized L scores"]
    ZB --> M["Compare ranking margins"]
    ZL --> M
    M --> W["Sigmoid gate · one weight per query"]
    ZB --> F["Weighted sum"]
    ZL --> F
    W --> F
    F --> R["Ranked gallery images"]
```

Each branch compares overall appearance with the full description and matches local details through eight pairs of 512-dimensional slots. Its score combines global similarity with three times the weighted part similarity. The B-branch uses a released PLOT model. The L-branch uses a fine-tuned ViT-L/14 model with part modules initialized from the reference model.

### Fusion rule

[Standardize](fusion/normalization.py) each branch’s scores separately across the gallery for each query. Let B and L denote the resulting rows. For either row Z, let Z(r) be its r-th highest score.

```text
M(Z) = Z(1) − mean(Z(2), …, Z(10))
u    = clip(log(c / (1 − c)) + s × (M(L) − M(B)), −40, 40)
w    = round(100 × sigmoid(u)) / 100
final[i] = (1 − w) × B[i] + w × L[i]
```

The [margin](fusion/ranking_margin.py) requires at least ten candidates. The default centre is 0.44 and the slope is 1. Equal margins give L a 44% weight. A large margin can still accompany an incorrect match. For c equal to 0 or 1, or s equal to zero, the gate returns c directly. Use `fuse(b, l, c=0.33, s=0)` for the calibrated 67/33 comparison.

## Experimental results

Three-run means in percent, rounded to two decimals. Each run was scored separately. [Reported CSV](results/reported.csv)

| Evaluation | B training data | L training data | Rank-1 | mAP |
|---|---|---|---:|---:|
| CUHK-PEDES test | CUHK-PEDES | CUHK-PEDES | 75.78 | 68.50 |
| RSTPReid transfer | CUHK-PEDES | CUHK-PEDES | 57.70 | 44.48 |
| RSTPReid test | RSTPReid | CUHK-PEDES | 63.33 | 50.32 |

Both RSTPReid evaluations use the same gallery. In transfer, adaptive weighting improved Rank-1 by 0.63 percentage points and mAP by 0.47 points over 67/33. With the RSTPReid-trained B-branch, the corresponding differences were −0.22 and −0.03 points. Both confidence intervals in the latter setting included zero.

## Replay saved scores

Use authorized data from the [CUHK-PEDES project](https://github.com/ShuangLI59/Person-Search-with-Natural-Language-Description) and [RSTPReid project](https://github.com/NjtechCVLab/RSTPReid-Dataset). Dataset downloads alone do not contain the score matrices.

| Notebook variable | Required input |
|---|---|
| DEV | Path to `QAF_CUHK_DEV_scores.npz` with 3,386 queries and 1,692 images |
| FOLDS | Optional NumPy vector of original development folds, numbered 0–4 and grouped by identity |
| RSTP | Dictionary mapping `transfer` or `rstp_test` to saved scores for 2,000 queries and 1,000 images |

The common NPZ schema contains `B_scores`, `L_seed42`, `L_seed1024`, `L_seed2026`, `query_ids`, `gallery_ids` and `source_indices`. Use raw scores with identical query and gallery order. Supply this schema for transfer. For `rstp_test`, the loader also accepts a directory with `B_test.npz`, `L_42.npz`, `L_1024.npz` and `L_2026.npz`.

[Calibration](fusion/calibration.py) searches 101 centres and seven slopes on development data. Each held-out fold uses parameters selected on the other four folds. The full-development replay is an in-sample estimate. Never tune on test data.

[Evaluation](evaluation/metrics.py) computes Rank-1, Rank-5, Rank-10 and mAP. Paired intervals resample identities 10,000 times. Sorting and numerical precision can affect ties. The [weight histogram](visualization/weights.py) shows the final seed.

## Training and original experiments

Use a fresh Colab GPU runtime. Install [Colab dependencies](requirements-colab.txt) from the project root. Review [bootstrap.py](training/bootstrap.py) and [lock_inputs.py](training/lock_inputs.py) before enabling training. The bootstrap mounts Drive, installs dependencies and restores files.

The original workspace expects `MyDrive/ForenReID/PLOT_official_assets`, bootstrap backups, PLOT source and checkpoints, `CUHK_strict_load_audit.json`, `training_protocol_v1` manifests, reviewed captions and the `target_dev_review_152770f2a4b9` sample manifest. These assets are excluded. Dependency files do not pin the full original environment.

1. Set `TRAIN=True` after preparing those assets. The notebook loads the reference model and launches [training](training/train.py). Supply DEV separately for replay.
2. The [original training script](training/full_slot_backbones_dev.py) uses three epochs per seed (42, 1024, 2026). Its SHA-256 prefix is `66ca315724cc`. Training labels A and B refer to ViT-B/16 and ViT-L/14 respectively. **Training B supplies the paper’s L-branch.** The matched A runs are separate from the released B-branch.
3. For independent RSTPReid reproduction, review the [baseline notebook](notebooks/PLOT_RSTP_Test_Fixed.ipynb) and [three-seed notebook](notebooks/RSTP_Mixed_Test_3Seeds.ipynb). Use separate sessions and set `ALLOW_RSTP_RUN=True` in a new first cell only after checking prerequisites. Preserve completed reports.

## Repository guide

| Directory | Contents |
|---|---|
| [configs](configs/) | Gate parameters, seeds and model dimensions |
| [datasets](datasets/) | Saved score loaders and alignment checks |
| [models](models/) | Reference branch setup, training definitions and slot checks |
| [training](training/) | Colab initialization, input checks and fine-tuning |
| [fusion](fusion/) | Normalization, margins, weighting and calibration |
| [evaluation](evaluation/) | Metrics, uncertainty estimates and transfer workflows |
| [notebooks](notebooks/) | Main walkthrough and RSTPReid companions |
| [results](results/) | Aggregate study results |
| [visualization](visualization/) | Weight histogram, crowded-scene pilot and figure scripts |

The transfer and figure scripts require session variables and saved artifacts. The repository excludes pedestrian images, per-query scores, private annotations, weights and the CUHK test runner. Review local paths and redistribution permissions before public release.

## Research credits and contact

**Manuscript:** Ali B. Mohammed and Hussam J. Mohammed, “QAF-ReID: Query-Adaptive Score Fusion for Text-to-Image Person Retrieval.”

The study uses CLIP and PLOT for retrieval, LLaVA-NeXT for supplementary training descriptions and Grounding DINO for the separate person-selection pilot. Third-party materials remain subject to the providers’ terms.

**Corresponding author:** Ali B. Mohammed · University of Anbar, Iraq · [ali25c1006@uoanbar.edu.iq](mailto:ali25c1006@uoanbar.edu.iq)
