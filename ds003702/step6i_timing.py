"""Step 6i: timing.
(a) Optimiser wall time per outer fold (Step 6 and Step 6f runs; 14 parallel workers, 1 BLAS thread each).
(b) Per-window cost, single thread: multitaper feature extraction (9 features/channel, Step 4 settings) + LDA(OAS)
    decision on one 0.5-s window (250 samples), k = 4 vs 60 channels; 1,000 repetitions after 20 warm-up runs;
    median and IQR. Filtering, ICA and referencing are not included.
Outputs: step6i_optimiser_time.csv, step6i_inference_time.csv
"""
import os, sys
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
sys.argv = sys.argv[:1]
import time
import numpy as np, pandas as pd
from sklearn.covariance import OAS
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import step4_features as s4

H = os.path.dirname(os.path.abspath(__file__))
R = pd.concat([pd.read_csv(f"{H}/step6_runs.csv"), pd.read_csv(f"{H}/step6f_runs.csv")])
R = R[~R.config.str.endswith("_s0")]
R["group"] = R.config.str.replace(r"_s\d$", "", regex=True)
T = R.groupby("group").agg(algorithm=("algorithm", "first"), runs=("seconds", "size"), k_mean=("k", "mean"),
                           evals_mean=("n_eval", "mean"), unique_evals_mean=("n_unique_eval", "mean"),
                           minutes_median=("seconds", lambda s: s.median() / 60), minutes_min=("seconds", lambda s: s.min() / 60),
                           minutes_max=("seconds", lambda s: s.max() / 60)).reset_index()
T.to_csv(f"{H}/step6i_optimiser_time.csv", index=False)

rng = np.random.default_rng(0); rows = []
for k in (4, 60):
    w = rng.standard_normal((1, k, 250)) * 10
    Xtr = rng.standard_normal((2000, 9 * k)); ytr = rng.integers(0, 2, 2000)
    lda = LinearDiscriminantAnalysis(solver="lsqr", covariance_estimator=OAS()).fit(Xtr, ytr)
    coef, b = lda.coef_[0], lda.intercept_[0]
    for _ in range(20):
        x = s4.spectral_features(w).reshape(1, -1); _ = x @ coef + b
    tf, tl = [], []
    for _ in range(1000):
        t0 = time.perf_counter(); x = s4.spectral_features(w).reshape(1, -1).astype(np.float64)
        t1 = time.perf_counter(); d = x @ coef + b; t2 = time.perf_counter()
        tf.append(t1 - t0); tl.append(t2 - t1)
    tf, tl, tt = np.array(tf) * 1e3, np.array(tl) * 1e3, (np.array(tf) + np.array(tl)) * 1e3
    for name, v in [("feature extraction", tf), ("LDA inference", tl), ("total", tt)]:
        rows.append(dict(k=k, stage=name, median_ms=np.median(v), q25_ms=np.percentile(v, 25), q75_ms=np.percentile(v, 75)))
I = pd.DataFrame(rows); I.to_csv(f"{H}/step6i_inference_time.csv", index=False)
pd.set_option("display.width", 250)
print(T.round(3).to_string(index=False)); print(); print(I.round(4).to_string(index=False)); print("done")
