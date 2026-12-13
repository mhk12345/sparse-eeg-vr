"""Shared loader for the raw-reference analyses (step6m, step6n).

Loads the Step 6e raw-reference cache (cache/step6e/sub-XX.npz: raw CPz reference, notch + 1-45 Hz only) in Step 4 row
order, the pre-ICA EOG-proxy features (Step 4), the outer folds (as step6_selection, checked against Step 6), and the
A2/A3 trial rule on a channel subset. Nothing here learns from labels.
"""
import os
import numpy as np, pandas as pd
from sklearn.covariance import OAS
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GroupKFold
import step4_features as s4

HERE = os.path.dirname(os.path.abspath(__file__))
CH = s4.CH; CPZ = CH.index("CPz"); N_OUTER, SEED = 10, 0

_z = np.load(f"{HERE}/step4_features.npz", allow_pickle=True)
_meta = pd.DataFrame({k[5:]: _z[k] for k in _z.files if k.startswith("meta_")})
subs = sorted(_meta.participant.unique()); assert len(subs) == 47
_order = np.concatenate([np.where(_meta.participant.values == s)[0] for s in subs])
meta = _meta.iloc[_order].reset_index(drop=True)
_R = {s: np.load(f"{HERE}/cache/step6e/{s}.npz") for s in subs}
for s in subs:
    assert np.array_equal(_R[s]["manifest_index"], meta[meta.participant == s].manifest_index.values[::2])
Fr = np.concatenate([_R[s]["feats"] for s in subs]).astype(np.float64)            # (rows, 60, 9)
flat_t = np.concatenate([_R[s]["flat"] for s in subs]); ptp_t = np.concatenate([_R[s]["ptp"] for s in subs])
y_all = (meta.window.values == "maintenance").astype(int)
sess_all = (meta.session.values == "stick").astype(int)
part_all = meta.participant.values
cue_all = meta.cue_sample.values
trial_row = np.arange(len(meta)) // 2
_en = _z["eog_feature_names"].astype(str)
E_pre = _z["X_eog"][_order][:, np.char.startswith(_en, "preICA")].astype(np.float64)  # (rows, 18)

# outer folds exactly as step6_selection (GroupKFold over the sorted unique participants of the Step 6 data)
_sel = (_meta.keep.astype(bool) & _meta.included.astype(bool)).values
_u = np.unique(_meta.participant.values[_sel]); fold_of = {}
for f, (_, te) in enumerate(GroupKFold(N_OUTER, shuffle=True, random_state=SEED).split(np.zeros(len(_u)), groups=_u)):
    for s in _u[te]: fold_of[s] = f
_pp6 = pd.read_csv(f"{HERE}/step6_per_participant.csv")
assert all(fold_of[p] == f for p, f in zip(_pp6.participant, _pp6.fold)), "fold mismatch with Step 6"
fold_all = np.array([fold_of[p] for p in part_all])

FRONTAL = lambda c: c.startswith(("Fp", "AF", "F"))                                   # as step5b (incl. FC, FT)
POSTERIOR = lambda c: c.startswith(("CP", "TP", "P", "O"))                            # as step5b
POOL_ALL = [i for i, c in enumerate(CH) if i != CPZ]                                   # 59
POOL_POST = [i for i, c in enumerate(CH) if POSTERIOR(c) and i != CPZ]                 # 27


def keep_rows(ci):
    """Window rows kept by A2 (flat / non-finite) and A3 (ptp > 150 uV) on channels ci; either window -> trial out."""
    ci = list(ci)
    bad = flat_t[:, ci].any(1) | (ptp_t[:, ci] > s4.THRESH_UV).any(1)
    return ~bad[trial_row]


def zs(X, part):
    X = X.copy()
    for p in np.unique(part):
        m = part == p; mu, sd = X[m].mean(0), X[m].std(0); X[m] = (X[m] - mu) / np.where(sd > 0, sd, 1)
    return X


def lda():
    return LinearDiscriminantAnalysis(solver="lsqr", covariance_estimator=OAS())


def feats(ci, keep):
    """z-scored raw-reference features of channels ci on kept rows: (n_kept, 9*len(ci)), channel-major."""
    return zs(Fr[keep][:, list(ci)].reshape(keep.sum(), -1), part_all[keep])

# Step 6 row set (keep & included, original Step 4 order): used only to rebuild Step 6's inner participant folds
part_main = _meta.participant.values[_sel]


class ClassStats:   # two-class LDA with OAS shrinkage, as step6_selection (verified there against sklearn)
    def __init__(self, X, yy):
        self.n = np.array([(yy == c).sum() for c in (0, 1)]); self.priors = self.n / self.n.sum()
        self.means = np.stack([X[yy == c].mean(0) for c in (0, 1)])
        self.S = [np.cov(X[yy == c], rowvar=False, bias=True).reshape(X.shape[1], X.shape[1]) for c in (0, 1)]

    @staticmethod
    def _oas(S, n):
        p = S.shape[0]
        if p == 1: return S
        alpha, mu = np.mean(S ** 2), np.trace(S) / p
        num, den = alpha + mu ** 2, (n + 1) * (alpha - mu ** 2 / p)
        sh = 1.0 if den == 0 else min(num / den, 1.0)
        out = (1 - sh) * S; out.flat[:: p + 1] += sh * mu; return out

    def fit(self):
        cov = sum(pr * self._oas(S, n) for pr, S, n in zip(self.priors, self.S, self.n))
        M = self.means; coef = np.linalg.lstsq(cov, M.T, rcond=None)[0].T
        icpt = -0.5 * np.diag(M @ coef.T) + np.log(self.priors)
        return coef[1] - coef[0], icpt[1] - icpt[0]
