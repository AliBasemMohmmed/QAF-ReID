"""Numerical contracts for the staged CUHK/PLOT notebook (no dataset access)."""
import numpy as np


def retrieval_metrics(scores, query_ids, gallery_ids, source_indices):
    scores = np.asarray(scores)
    q, g, source = map(np.asarray, (query_ids, gallery_ids, source_indices))
    if scores.shape != (len(q), len(g)) or not np.isfinite(scores).all():
        raise ValueError('Invalid score matrix')
    if source.shape != q.shape or np.any(source < 0) or np.any(source >= len(g)):
        raise ValueError('Invalid source indices')
    if not np.array_equal(g[source], q):
        raise ValueError('Caption source identity mismatch')
    order = np.argsort(-scores, axis=1, kind='stable')
    hits = g[order] == q[:, None]
    count = hits.sum(1)
    if np.any(count == 0):
        raise ValueError('Query without a positive')
    positions = np.arange(1, len(g) + 1)
    first = hits.argmax(1) + 1
    last = (hits * positions).max(1)
    ap = ((hits.cumsum(1) / positions) * hits).sum(1) / count
    source_rank = (order == source[:, None]).argmax(1) + 1
    per = dict(identity=q, AP=ap, INP=count / last, rank=first,
               source_rank=source_rank, top1=order[:, 0])
    summary = {f'Rank{k}': float(100 * (first <= k).mean()) for k in (1, 5, 10)}
    summary.update(mAP=float(100 * ap.mean()), mINP=float(100 * (count / last).mean()),
                   source_MRR=float(100 * (1 / source_rank).mean()))
    return summary, per


def paired_identity_ci(base, new, identities, resamples=10000, seed=20261201):
    """Cluster bootstrap; query-weighted mean, variable queries per identity allowed."""
    base, new, identities = map(np.asarray, (base, new, identities))
    if base.shape != new.shape or base.shape != identities.shape or base.ndim != 1:
        raise ValueError('Paired vectors must share a one-dimensional order')
    if not len(base) or not np.isfinite(base).all() or not np.isfinite(new).all():
        raise ValueError('Empty/nonfinite bootstrap inputs')
    groups = np.unique(identities)
    sums = np.array([(new[identities == k] - base[identities == k]).sum() for k in groups])
    counts = np.array([(identities == k).sum() for k in groups])
    rng = np.random.default_rng(seed)
    values = np.empty(resamples)
    for start in range(0, resamples, 128):
        selected = rng.integers(len(groups), size=(min(128, resamples-start), len(groups)))
        values[start:start+len(selected)] = sums[selected].sum(1) / counts[selected].sum(1)
    return dict(delta_pp=float(100 * (new-base).mean()),
                ci95_pp=(100 * np.quantile(values, [.025, .975])).tolist(),
                resamples=resamples, seed=seed, unit='identity', estimator='query-weighted')


def mask_slot_support(attention, patch_foreground):
    """Foreground support, NOT calibrated visibility or anatomical part labels.

    PLOT's last slot attention is [batch,192,8]; foreground is [batch,192].
    The RGB input and mask must share the exact full-image resize geometry.
    """
    a, m = np.asarray(attention), np.asarray(patch_foreground)
    if a.ndim != 3 or m.shape != a.shape[:2]:
        raise ValueError('Expected [B,P,K] attention and [B,P] mask')
    if not np.isfinite(a).all() or not np.isfinite(m).all():
        raise ValueError('Nonfinite support inputs')
    if np.any(a < 0) or np.any(m < 0) or np.any(m > 1):
        raise ValueError('Invalid attention/mask range')
    mass = a.sum(1)
    if np.any(mass <= 0):
        raise ValueError('Empty attention slot')
    return np.einsum('bpk,bp->bk', a, m) / mass


def gated_scores(global_scores, part_cosines, text_weights, support, reliable, strength):
    """Conservative experimental reweighting; strength=0 is exact original PLOT.

    Original global context retained. Unknown/empty masks fall back to baseline.
    This is a score-level proxy, not a trained observability module.
    """
    glob, local, weights, support = map(np.asarray,
        (global_scores, part_cosines, text_weights, support))
    reliable = np.asarray(reliable, dtype=bool)
    if local.ndim != 3:
        raise ValueError('Expected [Q,K,G] part scores')
    q, k, g = local.shape
    if glob.shape != (q,g) or weights.shape != (q,k) or support.shape != (g,k) or reliable.shape != (g,):
        raise ValueError('Shape mismatch')
    if not 0 <= strength <= 1 or not all(np.isfinite(x).all() for x in (glob,local,weights,support)):
        raise ValueError('Invalid strength/nonfinite input')
    if np.any(weights < 0) or not np.allclose(weights.sum(1), 1, atol=1e-5):
        raise ValueError('TDPA weights must sum to one')
    if np.any(support < 0) or np.any(support > 1 + 1e-6):
        raise ValueError('Support outside [0,1]')
    base = glob + 3 * np.einsum('qkg,qk->qg', local, weights)
    reliability = (1-strength) + strength * support
    modified = weights[:, :, None] * reliability.T[None, :, :]
    denominator = modified.sum(1, keepdims=True)
    usable = reliable[None, :] & (denominator[:, 0, :] > 1e-8) & (support.sum(1)[None, :] > 1e-8)
    modified = modified / np.maximum(denominator, 1e-8)
    proposed = glob + 3 * (local * modified).sum(1)
    return np.where(usable, proposed, base)


def selection_metrics(choices, annotations):
    """All reviewed captions in denominator; empty detections count as failures.

    Unresolved annotations are reported separately, never silently treated as negatives.
    Annotation candidate IDs must be fixed before choices are revealed.
    """
    rows=[]
    for item in choices:
        ann=annotations[item['review_id']]
        if ann['status'] not in ('reviewed', 'uncertain'):
            raise ValueError('Unfinished candidate annotation')
        eligible=ann['status']=='reviewed'
        acceptable=ann['acceptable_candidates']
        rows.append(dict(**item, evaluable=eligible,
            correct=bool(item['choice'] in acceptable) if eligible else None,
            target_detected=bool(acceptable) if eligible else None,
            singleton=item['candidate_count']==1,
            discriminative=eligible and bool(acceptable) and item['candidate_count']>len(acceptable)))
    def summarize(subset):
        n=len(subset)
        return dict(queries=n, correct=sum(r['correct'] for r in subset),
                    accuracy_percent=100*sum(r['correct'] for r in subset)/n if n else None)
    known=[r for r in rows if r['evaluable']]
    return dict(total_queries=len(rows), unresolved_queries=len(rows)-len(known),
                all_reviewed=summarize(known),
                discriminative=summarize([r for r in known if r['discriminative']]),
                singleton_queries=sum(r['singleton'] for r in known),
                missing_target_queries=sum(not r['target_detected'] for r in known)), rows
