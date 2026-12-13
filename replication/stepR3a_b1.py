"""Step R3a (ANALYSIS_PLAN §12A D3 / R3, §12B C-R3): baseline B1 (all channels, full-montage pipeline) only.
ds003846: feature sets S (65 x 9) and T (65 x 5); the primary set is fixed from these two results (D3), then stop.
VR-HAND: set S (62 x 9), primary windows (rest fix+[3,5) vs active cue+[4,6)) and secondary windows (fix+[1,3) vs
cue+[0.5,2.5)).
Rows: included participants, windows passing A2/A3 (ds003846: trial kept; VR-HAND: both windows of the pair kept).
Features z-scored within participant on its retained rows (N1). LDA(OAS); ds003846 priors equal (D1), VR-HAND empirical
(balanced by design). Outer GroupKFold(10, shuffle=True, random_state=0) over sorted included participants.
Per participant: balanced accuracy and macro F1. Summary: mean, SD, t-based 95 % CI, one-sided sign-flip test vs 0.5
(10,000 sign vectors, seed 0).
Outputs: stepR3a_b1_per_participant.csv, stepR3a_b1_summary.csv, stepR3a_folds.csv, stepR3a_run.log
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import OAS
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

SEED, N_OUTER, N_SIGNFLIP = 0, 10, 10_000
LOG = open("stepR3a_run.log", "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def meta_of(z):
    return pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})


def zs(X, part):
    X = X.astype(np.float64).copy()
    for p in np.unique(part):
        m = part == p
        mu, sd = X[m].mean(0), X[m].std(0)
        X[m] = (X[m] - mu) / np.where(sd > 0, sd, 1)
    return X


def folds(parts):
    u = np.unique(parts)
    fo = {}
    for f, (_, te) in enumerate(GroupKFold(N_OUTER, shuffle=True, random_state=SEED).split(np.zeros(len(u)), groups=u)):
        for s in u[te]:
            fo[s] = f
    return fo


def summarise(ba):
    ba = np.asarray(ba, float)
    n, d = len(ba), ba - 0.5
    null = (np.random.default_rng(SEED).choice([-1, 1], size=(N_SIGNFLIP, n)) * d).mean(1)
    h = stats.t.ppf(0.975, n - 1) * ba.std(ddof=1) / np.sqrt(n)
    return dict(n=n, mean_ba=ba.mean(), sd=ba.std(ddof=1), ci_low=ba.mean() - h, ci_high=ba.mean() + h,
                p_signflip=(np.sum(null >= d.mean()) + 1) / (N_SIGNFLIP + 1))


def b1(X, y, part, fo, priors):
    fold = np.array([fo[p] for p in part])
    pred = np.empty_like(y)
    for f in range(N_OUTER):
        te = fold == f
        m = LinearDiscriminantAnalysis(solver="lsqr", covariance_estimator=OAS(), priors=priors)
        m.fit(X[~te], y[~te])
        pred[te] = m.predict(X[te])
    rows = []
    for p in np.unique(part):
        k = part == p
        rows.append(dict(participant=p, fold=fo[p], n_test=int(k.sum()), n_class1=int(y[k].sum()),
                         ba=balanced_accuracy_score(y[k], pred[k]), f1=f1_score(y[k], pred[k], average="macro")))
    return pd.DataFrame(rows)


PP, SM, FO = [], [], []

# ---------------- ds003846
z = np.load("stepR2_ds003846_features.npz", allow_pickle=True)
M = meta_of(z)
sel = (z["keep"].astype(bool) & (M.included.astype(str) == "True")).values
part = M.participant.values[sel]
y = (M.cls.values[sel] == "conflict").astype(int)
fo = folds(part)
FO += [dict(dataset="ds003846", participant=p, fold=f) for p, f in sorted(fo.items())]
log(f"ds003846: rows {sel.sum()} (mismatch {y.sum()}, match {(y == 0).sum()}), participants {len(fo)}, "
    f"fold sizes {np.bincount(list(fo.values())).tolist()}")
for fs in ["S", "T"]:
    X = z[f"{fs}_full"][sel].reshape(sel.sum(), -1)
    assert np.isfinite(X).all()
    r = b1(zs(X, part), y, part, fo, priors=[0.5, 0.5])
    r.insert(0, "model", f"B1 set {fs}")
    r.insert(0, "dataset", "ds003846")
    PP.append(r)
    SM.append(dict(dataset="ds003846", model=f"B1 set {fs}", n_features=X.shape[1], **summarise(r.ba),
                   mean_f1=r.f1.mean()))

# ---------------- VR-HAND
z = np.load("stepR2_cisir_features.npz", allow_pickle=True)
M = meta_of(z)
inc = (M.included.astype(str) == "True").values
fo = folds(M.participant.values[inc])
FO += [dict(dataset="cisir", participant=p, fold=f) for p, f in sorted(fo.items())]
for lab, wins, kcol in [("primary", ("rest_p", "act_p"), "keep_primary"),
                        ("secondary", ("rest_s", "act_s"), "keep_secondary")]:
    sel = inc & M.window.isin(wins).values & (M[kcol].astype(str) == "True").values
    part = M.participant.values[sel]
    y = (M.label.values[sel] == "active").astype(int)
    X = z["S_full"][sel].reshape(sel.sum(), -1)
    assert np.isfinite(X).all()
    log(f"cisir {lab}: rows {sel.sum()} (active {y.sum()}, rest {(y == 0).sum()}), participants {len(np.unique(part))}, "
        f"fold sizes {np.bincount(list(fo.values())).tolist()}")
    r = b1(zs(X, part), y, part, fo, priors=None)
    r.insert(0, "model", f"B1 set S, {lab} windows")
    r.insert(0, "dataset", "cisir")
    PP.append(r)
    SM.append(dict(dataset="cisir", model=f"B1 set S, {lab} windows", n_features=X.shape[1], **summarise(r.ba),
                   mean_f1=r.f1.mean()))

PP, SM = pd.concat(PP, ignore_index=True), pd.DataFrame(SM)
PP.to_csv("stepR3a_b1_per_participant.csv", index=False)
SM.to_csv("stepR3a_b1_summary.csv", index=False)
pd.DataFrame(FO).to_csv("stepR3a_folds.csv", index=False)
pd.set_option("display.width", 250, "display.max_rows", 200)
log(SM.round(4).to_string(index=False))
log(PP.pivot_table(index=["dataset", "participant"], columns="model", values="ba").round(3).to_string())
LOG.close()
