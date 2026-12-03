"""Section 6, further baselines and the gap-adjusted repair (20 labelled target images, 20 draws per target).

  randomised_aps     randomised APS and RAPS scores, clean-calibrated or with the natural prior (weight 25)
  synthetic_powered  synthetic-powered inference with the other domains as the synthetic sample (Bashari et al.)
  certified          the gap-adjusted image-level repair (src/conformal/certified.py; the code keeps its earlier
                     name, "certified") against target-only, a fixed prior weight and the oracle

Every function draws from a generator seeded by the run and condition names, so reruns give the same numbers.
Output columns: mean_under / short = mean points short of 90% over scored classes, set_size = mean set size.
"""
from __future__ import annotations

import numpy as np

from ..conformal import certified as CERT
from ..conformal.baselines import spi_class
from ..conformal.class_conditional import SortedPrior, mondrian_thresholds
from ..conformal.scores import randomised_aps_all, raps_all
from ..data.pixels import K, load_pixels
from ..utils import config
from ..utils.seeding import rng_for
from .common import run_name

LABELLED_IMAGES = 20


def _setup(run_dir):
    C = config.conditions()
    src = load_pixels(run_dir, C["source"])
    targets = C["natural"] + [C["no_shift_control"]]
    data = {c: load_pixels(run_dir, c) for c in targets} if src is not None else {}
    return C, src, targets, data


def _others(C, data, cond):
    return [data[c] for c in C["natural"] if c != cond and data[c] is not None]


def randomised_aps(run_dir, alpha=0.1, draws=20, min_px=200, prior_weight=25, lam=0.01, k_reg=2) -> list[dict]:
    run = run_name(run_dir)
    C, src, targets, data = _setup(run_dir)
    if src is None:
        return []
    rng = rng_for(run, "raps")
    scores = {}  # per condition: {score name: (all-class scores (n, K), true-class scores (n,))}

    def add(x):
        u = rng.random((len(x.p), 1)).astype(np.float32)
        S = {"aps_rand": randomised_aps_all(x.p, u).astype(np.float32),
             "raps": raps_all(x.p, u, lam, k_reg).astype(np.float32)}
        return {nm: (v, v[np.arange(len(x.gt)), x.gt]) for nm, v in S.items()}

    scores["__src"] = add(src)
    for c in targets:
        if data[c] is not None:
            scores[c] = add(data[c])
    names = list(scores["__src"])
    q_src = {None: mondrian_thresholds(src.s, src.gt, K, alpha)}
    for nm in names:
        q_src[nm] = mondrian_thresholds(scores["__src"][nm][1], src.gt, K, alpha)
    rows = []
    for cond in targets:
        x = data[cond]
        if x is None:
            continue
        envs = [("__src", src)] + [(c, data[c]) for c in C["natural"] if c != cond and data[c] is not None]
        g = np.concatenate([e.gt for _, e in envs])
        prior = {None: SortedPrior(np.concatenate([e.s for _, e in envs]), g, K)}
        for nm in names:
            prior[nm] = SortedPrior(np.concatenate([scores[c][nm][1] for c, _ in envs]), g, K)
        I = x.img.max() + 1
        for d in range(draws):
            lab = rng.choice(I, LABELLED_IMAGES, replace=False)
            lm = np.isin(x.img, lab); tm = ~lm
            meth = {}
            for nm in [None] + names:
                tag = "lac" if nm is None else nm
                s_lab = x.s[lm] if nm is None else scores[cond][nm][1][lm]
                meth[f"{tag}_src"] = (q_src[nm], nm)
                meth[f"{tag}_nat_{prior_weight}"] = (prior[nm].thresholds(s_lab, x.gt[lm], prior_weight, alpha), nm)
            q = mondrian_thresholds(x.s[tm], x.gt[tm], K, alpha)
            meth["lac_oracle"] = (np.where(np.isfinite(q), q, q_src[None]), None)
            gt = x.gt[tm]
            n = np.bincount(gt, minlength=K).astype(float)
            for name, (q, nm) in meth.items():
                if nm is None:
                    s, S = x.s[tm], 1 - x.p[tm]
                else:
                    s, S = scores[cond][nm][1][tm], scores[cond][nm][0][tm]
                cov = np.bincount(gt, weights=(s <= q[gt]).astype(float), minlength=K) / np.maximum(n, 1)
                loss = 100 * (1 - alpha) - 100 * cov[n >= min_px]
                rows.append(dict(run=run, cond=cond, draw=d, method=name, mean_under=float(np.maximum(loss, 0).mean()),
                                 lose_gt10=int((loss > 10).sum()), set_size=float((S <= q[None, :]).sum(1).mean())))
    return rows


def synthetic_powered(run_dir, alpha=0.1, draws=20, min_px=200, prior_weight=25, n_synthetic=2000, beta=0.4,
                      max_px_size=200000) -> list[dict]:
    run = run_name(run_dir)
    C, src, targets, data = _setup(run_dir)
    if src is None:
        return []
    rng = rng_for(run, "spi")
    q_src = mondrian_thresholds(src.s, src.gt, K, alpha)
    rows = []
    for cond in targets:
        x = data[cond]
        if x is None:
            continue
        envs = [src] + _others(C, data, cond)
        ps, py = np.concatenate([e.s for e in envs]), np.concatenate([e.gt for e in envs])
        prior = SortedPrior(ps, py, K)
        syn = []
        for k in range(K):
            sk = ps[py == k]
            syn.append(np.sort(rng.choice(sk, min(n_synthetic, len(sk)), replace=False)) if len(sk) else None)
        I = x.img.max() + 1
        for d in range(draws):
            lab = rng.choice(I, LABELLED_IMAGES, replace=False)
            lm = np.isin(x.img, lab); tm = ~lm
            gt_t, s_t, pt = x.gt[tm], x.s[tm], x.p[tm]
            sub = rng.choice(len(pt), min(max_px_size, len(pt)), replace=False)
            S1 = 1 - pt[sub]
            n_t = np.bincount(gt_t, minlength=K)
            ok = n_t >= min_px
            cov, inset, bands = np.zeros(K), np.zeros(len(sub)), []
            for k in range(K):
                real = np.sort(x.s[lm][x.gt[lm] == k])
                if syn[k] is None:
                    cov[k] = 1.0; inset += 1; continue
                inc, band = spi_class(real, syn[k], alpha, beta, with_band=True)
                bands.append(band)
                if n_t[k]:
                    cov[k] = inc(s_t[gt_t == k]).mean()
                inset += inc(S1[:, k])
            meth = {"spi": (cov, float(inset.mean()))}
            qs = {"lac_src": q_src, f"lac_nat_{prior_weight}": prior.thresholds(x.s[lm], x.gt[lm], prior_weight, alpha),
                  "lac_tgt": mondrian_thresholds(x.s[lm], x.gt[lm], K, alpha),
                  "lac_oracle": mondrian_thresholds(s_t, gt_t, K, alpha)}
            for nm, q in qs.items():
                c = np.bincount(gt_t, weights=(s_t <= q[gt_t]).astype(float), minlength=K) / np.maximum(n_t, 1)
                meth[nm] = (c, float((S1 <= q[None, :]).sum(1).mean()))
            for nm, (c, size) in meth.items():
                loss = 100 * (1 - alpha) - 100 * c[ok]
                rows.append(dict(run=run, cond=cond, draw=d, method=nm, short=float(np.maximum(loss, 0).mean()),
                                 signed=float(loss.mean()), below85=float((loss > 5).mean()), set_size=size,
                                 band_lo=float(np.mean([b[0] for b in bands])) if nm == "spi" else np.nan,
                                 band_hi=float(np.mean([b[1] for b in bands])) if nm == "spi" else np.nan))
    return rows


def certified(run_dir, alpha=0.1, draws=20, G=400, min_img_px=5, min_imgs=20, ref_weight=20,
              max_px_size=200000) -> list[dict]:
    run = run_name(run_dir)
    C, src, targets, data = _setup(run_dir)
    if src is None:
        return []
    rng = rng_for(run, "certified")
    half = LABELLED_IMAGES // 2
    rows = []
    for cond in targets:
        x = data[cond]
        if x is None:
            continue
        envs = [src] + _others(C, data, cond)
        grids, prior, nd, curves = [], [], [], []
        for k in range(K):
            allk = np.concatenate([e.s[e.gt == k] for e in envs] + [x.s[x.gt == k]])
            gk = np.unique(np.r_[np.quantile(allk, np.linspace(0, 1, G - 1)) if len(allk) else np.zeros(0), 1.0])
            gk = np.r_[gk, np.full(G - len(gk), 1.0)]
            grids.append(gk)
            R, n = [], []
            for e in envs:
                Cv, _ = CERT.image_curves(e.s, e.gt, e.img, k, gk, min_img_px)
                R.append(Cv.mean(0) if len(Cv) else np.zeros(G)); n.append(len(Cv))
            prior.append(np.array(R)); nd.append(np.array(n, float))
            curves.append(CERT.image_curves(x.s, x.gt, x.img, k, gk, min_img_px))
        thr = lambda k, j: grids[k][j] if j < G else 1.0
        I = x.img.max() + 1
        for d in range(draws):
            lab = rng.choice(I, LABELLED_IMAGES, replace=False)
            perm = rng.permutation(lab)
            A, B = perm[:half], perm[half:]
            tm = ~np.isin(x.img, lab)
            sub = lambda S: [curves[k][0][np.isin(curves[k][1], S)] for k in range(K)]
            Lk, Ak, Bk = sub(lab), sub(A), sub(B)
            Tk = [curves[k][0][~np.isin(curves[k][1], lab)] for k in range(K)]
            stats = {h: CERT.gap_stats(prior, nd, f, alpha, G, ref_weight) for h, f in (("L", Lk), ("A", Ak), ("B", Bk))}
            U = {"plugin": CERT.gap_bounds(*stats["L"], upper=False), "cert_nosplit": CERT.gap_bounds(*stats["L"], upper=True),
                 "A": CERT.gap_bounds(*stats["A"], upper=True), "B": CERT.gap_bounds(*stats["B"], upper=True)}
            names = ["tgt_only", "fixed_20", "plugin", "cert_nosplit", "certified", "oracle"]
            q = {nm: np.full(K, 1.0) for nm in names}
            cov = {nm: np.full(K, np.nan) for nm in names}
            for k in range(K):
                P, ndk, L, T = prior[k], nd[k], Lk[k], Tk[k]
                if ndk.sum() == 0 and len(L) == 0:
                    continue
                w_pool = ref_weight * ndk / ndk.sum() if ndk.sum() else np.zeros(len(ndk))
                zero = np.zeros(len(P))
                j = {"tgt_only": CERT.crc_index(P, zero, L, alpha, G), "fixed_20": CERT.crc_index(P, w_pool, L, alpha, G),
                     "oracle": CERT.crc_index(P, zero, T, alpha, G)}
                j["plugin"], _ = CERT.choose(P, ndk, U["plugin"][k], L, L, alpha, G)
                j["cert_nosplit"], _ = CERT.choose(P, ndk, U["cert_nosplit"][k], L, L, alpha, G)
                ja, _ = CERT.choose(P, ndk, U["A"][k], Ak[k], Bk[k], alpha, G)
                jb, _ = CERT.choose(P, ndk, U["B"][k], Bk[k], Ak[k], alpha, G)
                j["certified"] = max(ja, jb)
                for nm, jj in j.items():
                    q[nm][k] = thr(k, jj)
                    if len(T) >= min_imgs:
                        cov[nm][k] = 1 - (T[:, jj].mean() if jj < G else 0.0)
            pt = x.p[tm]
            if len(pt) > max_px_size:
                pt = pt[rng.choice(len(pt), max_px_size, replace=False)]
            scored = np.isfinite(cov["oracle"])
            for nm in q:
                c = cov[nm][scored] * 100
                loss = 100 * (1 - alpha) - c
                inset = (1 - pt) <= q[nm][None, :]
                rows.append(dict(run=run, cond=cond, draw=d, method=nm, short=float(np.maximum(loss, 0).mean()),
                                 signed=float(loss.mean()), below85=float((c < 85).mean()), classes=len(c),
                                 size_scored=float(inset[:, scored].sum(1).mean()), set_size=float(inset.sum(1).mean())))
    return rows


def certified_aligned(run_dir, alpha=0.1, n0=20, min_px_img=5, min_imgs=20, G=400) -> list[dict]:
    """The gap-adjusted repair on exactly the label draws, scoring and set-size convention of the image-level repair
    (image_repair at 20 labelled images), so its rows compare directly with Table 1 and the image-level table.

    Draws: rng_for(run, cond, "img_m20"), as image_repair. The half split uses its own stream, so the draws are
    untouched. Rows: the image-level repair at fixed weight n0 and the oracle (both recomputed exactly as in
    image_repair) and the gap-adjusted variant. Scored with image_level_summary; set size over all test pixels."""
    from ..conformal.risk_control import PriorCRC, fit_crc
    from ..evaluation.coverage import image_level_summary
    run = run_name(run_dir)
    C, src, targets, data = _setup(run_dir)
    if src is None:
        return []
    ones = lambda z: np.ones(z.n_images)
    q_src = fit_crc([(src.s, src.gt, src.img, ones(src))], K, alpha, min_px_img)
    m, half = LABELLED_IMAGES, LABELLED_IMAGES // 2
    rows = []
    for cond in targets:
        x = data[cond]
        if x is None or m > x.n_images // 2:
            continue
        parts = [src] + _others(C, data, cond)
        prior_crc = PriorCRC([(p.s, p.gt, p.img) for p in parts], K, min_px_img)
        grids, prior, nd, curves = [], [], [], []
        for k in range(K):
            allk = np.concatenate([e.s[e.gt == k] for e in parts] + [x.s[x.gt == k]])
            gk = np.unique(np.r_[np.quantile(allk, np.linspace(0, 1, G - 1)) if len(allk) else np.zeros(0), 1.0])
            gk = np.r_[gk, np.full(G - len(gk), 1.0)]
            grids.append(gk)
            R, n = [], []
            for e in parts:
                Cv, _ = CERT.image_curves(e.s, e.gt, e.img, k, gk, min_px_img)
                R.append(Cv.mean(0) if len(Cv) else np.zeros(G)); n.append(len(Cv))
            prior.append(np.array(R)); nd.append(np.array(n, float))
            curves.append(CERT.image_curves(x.s, x.gt, x.img, k, gk, min_px_img))
        rng = rng_for(run, cond, f"img_m{m}")
        for d in range(20):
            lab = rng.choice(x.n_images, m, replace=False)
            perm = rng_for(run, cond, "certified_split", d).permutation(lab)
            A, Bh = perm[:half], perm[half:]
            lm = np.isin(x.img, lab)
            tm = ~lm
            _, li = np.unique(x.img[lm], return_inverse=True)
            _, ti = np.unique(x.img[tm], return_inverse=True)
            sub = lambda S: [curves[k][0][np.isin(curves[k][1], S)] for k in range(K)]
            Ak, Bk = sub(A), sub(Bh)
            UA = CERT.gap_bounds(*CERT.gap_stats(prior, nd, Ak, alpha, G, n0), upper=True)
            UB = CERT.gap_bounds(*CERT.gap_stats(prior, nd, Bk, alpha, G, n0), upper=True)
            q_cert = np.ones(K)
            for k in range(K):
                if nd[k].sum() == 0 and len(Ak[k]) + len(Bk[k]) == 0:
                    continue
                ja, _ = CERT.choose(prior[k], nd[k], UA[k], Ak[k], Bk[k], alpha, G)
                jb, _ = CERT.choose(prior[k], nd[k], UB[k], Bk[k], Ak[k], alpha, G)
                j = max(ja, jb)
                q_cert[k] = grids[k][j] if j < G else 1.0
            q_o = fit_crc([(x.s[tm], x.gt[tm], ti, np.ones(ti.max() + 1))], K, alpha, min_px_img)
            meth = {f"repair_crc_{int(n0)}": prior_crc.thresholds(x.s[lm], x.gt[lm], li, n0, alpha),
                    "oracle_crc": np.where(np.isfinite(q_o), q_o, q_src), "certified": q_cert}
            for name, q in meth.items():
                r = image_level_summary(x.gt[tm], x.s[tm], ti, q, alpha, min_px_img, min_imgs)
                size = float(((1 - x.p[tm]) <= q[None, :]).sum(1).mean())
                rows.append(dict(run=run, cond=cond, m=m, draw=d, method=name, set_size=size, **r))
    return rows
