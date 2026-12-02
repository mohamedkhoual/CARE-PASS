"""CARE-PASS core pipeline, re-implemented from the manuscript (Section 3) for the revision."""
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from scipy.optimize import linprog
import xgboost as xgb

PROTECTED = ["Nacionality", "Educational special needs", "Gender", "International"]
CAT = ["Marital status", "Application mode", "Course", "Daytime/evening attendance", "Previous qualification",
       "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation",
       "Displaced", "Debtor", "Tuition fees up to date", "Scholarship holder"]
NUM_RAW = ["Application order", "Previous qualification (grade)", "Admission grade", "Age at enrollment",
           "Unemployment rate", "Inflation rate", "GDP"]
ACA = ["Approval Rate", "Grade Progression", "Academic Momentum", "Nonapproved Units", "Mean Semester Grade"]
FIN = ["Debtor", "Tuition fees up to date", "Scholarship holder", "Financial AdminRisk"]
CTX = ["Marital status", "Application mode", "Application order", "Course", "Daytime/evening attendance",
       "Previous qualification", "Previous qualification (grade)", "Admission grade", "Age at enrollment",
       "Displaced", "Mother's qualification", "Father's qualification", "Mother's occupation",
       "Father's occupation", "Unemployment rate", "Inflation rate", "GDP"]
GROUPS = {"aca": ACA, "fin": FIN, "ctx": CTX}
S = ["aca", "fin", "ctx"]
PARAMS = {"aca": (0.30, 0.03), "fin": (0.40, 0.03), "ctx": (0.15, 0.08)}  # (alpha, delta)


def load(path="data.csv"):
    d = pd.read_csv(path, sep=";")
    d.columns = [c.strip() for c in d.columns]
    y = (d["Target"].str.strip() == "Dropout").astype(int).to_numpy()
    s = lambda k, sem: d[f"Curricular units {sem} sem ({k})"].astype(float)
    enr1, appr1, g1 = s("enrolled", "1st"), s("approved", "1st"), s("grade", "1st")
    enr2, appr2, g2 = s("enrolled", "2nd"), s("approved", "2nd"), s("grade", "2nd")
    rate = lambda a, e: np.where(e > 0, a / e.replace(0, np.nan), 0.0)
    ar1, ar2 = rate(appr1, enr1), rate(appr2, enr2)
    X = pd.DataFrame(index=d.index)
    for c in CAT + NUM_RAW:
        X[c] = d[c]
    X["Financial AdminRisk"] = d["Debtor"] + (1 - d["Tuition fees up to date"])
    X["Approval Rate"] = rate(appr1 + appr2, enr1 + enr2)
    X["Grade Progression"] = g2 - g1
    X["Academic Momentum"] = ar2 - ar1
    X["Nonapproved Units"] = (enr1 - appr1) + (enr2 - appr2)
    X["Mean Semester Grade"] = (g1 + g2) / 2
    # first-semester-only academic indicators (A3)
    X["Approval Rate S1"] = ar1
    X["Grade S1"] = g1
    X["Nonapproved Units S1"] = enr1 - appr1
    X["Enrolled Units S1"] = enr1
    X["Evaluations S1"] = s("evaluations", "1st")
    for c in CAT:
        X[c] = X[c].astype(str)
    prot = d[PROTECTED].copy()
    return X, y, prot


def split(y, seed):
    idx = np.arange(len(y))
    rest, te = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y)
    tr, va = train_test_split(rest, test_size=0.2, random_state=seed, stratify=y[rest])
    return tr, va, te


class Enc:
    def __init__(self, cols):
        self.cols = cols
    def fit(self, X):
        self.cats = {c: sorted(X[c].unique()) for c in self.cols if c in CAT}
        self.names, self.src = [], []
        for c in self.cols:
            if c in self.cats:
                for v in self.cats[c]:
                    self.names.append(f"{c}={v}"); self.src.append(c)
            else:
                self.names.append(c); self.src.append(c)
        return self
    def transform(self, X):
        out = []
        for c in self.cols:
            if c in self.cats:
                for v in self.cats[c]:
                    out.append((X[c] == v).astype(float).to_numpy())
            else:
                out.append(X[c].astype(float).to_numpy())
        return np.column_stack(out)


def fit_model(Xtr, ytr, seed=42):
    m = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.9,
                          colsample_bytree=0.8, min_child_weight=2, reg_alpha=0.1, reg_lambda=1.0,
                          tree_method="hist", random_state=seed, eval_metric="logloss", n_jobs=4)
    m.fit(Xtr, ytr)
    return m


def source_shap(model, Xm, enc):
    contrib = model.get_booster().predict(xgb.DMatrix(Xm), pred_contribs=True)[:, :-1]
    srcs = list(dict.fromkeys(enc.src))
    out = np.zeros((Xm.shape[0], len(srcs)))
    src_arr = np.array(enc.src)
    for k, s_ in enumerate(srcs):
        out[:, k] = contrib[:, src_arr == s_].sum(1)
    return pd.DataFrame(out, columns=srcs)


def raw_intensity(phi, groups=GROUPS, mode="pos"):
    B = {}
    for s_, vars_ in groups.items():
        v = [c for c in vars_ if c in phi.columns]
        P = phi[v].to_numpy()
        B[s_] = (np.maximum(P, 0) if mode == "pos" else np.abs(P)).sum(1)
    return pd.DataFrame(B)


def profile(B, mu=None, variant="V3", ref=None):
    """Return q (n x 3). ref = training-set raw intensities for alternative normalizations."""
    A = B[S].to_numpy().astype(float)
    if variant in ("V1", "V2"):
        T = A
    elif variant == "V4":
        T = A ** 2
    elif variant == "V3":
        T = A / np.array([mu[s_] for s_ in S])
    elif variant == "SD":
        T = A / ref[S].std().to_numpy()
    elif variant == "MEDIAN":
        T = A / np.maximum(ref[S].median().to_numpy(), 1e-9)
    elif variant == "MAX":
        T = A / ref[S].max().to_numpy()
    elif variant == "QUANTILE":
        R = ref[S].to_numpy()
        T = np.column_stack([np.searchsorted(np.sort(R[:, k]), A[:, k], side="right") / len(R) for k in range(3)])
    else:
        raise ValueError(variant)
    tot = T.sum(1, keepdims=True)
    q = np.where(tot > 0, T / np.where(tot > 0, tot, 1), 1 / 3)
    return q


def low_approval(X):
    return (X["Approval Rate"] < 0.5).to_numpy()


def proxies(X):
    fin = ((X["Debtor"].astype(int) == 1) | (X["Tuition fees up to date"].astype(int) == 0)).to_numpy()
    aca = ((X["Approval Rate"] < 0.5).to_numpy()) & ~fin
    return fin, aca


def need_accuracy(q, fin, aca, idx_top):
    dom = np.where(q[:, 0] >= q[:, 1], 0, 1)  # restricted to aca(0) / fin(1)
    f, a = fin[idx_top], aca[idx_top]
    d = dom[idx_top]
    ok_f = (d[f] == 1); ok_a = (d[a] == 0)
    n = f.sum() + a.sum()
    return dict(overall=(ok_f.sum() + ok_a.sum()) / n, fin=ok_f.mean(), aca=ok_a.mean(), nf=f.sum(), na=a.sum())


def eff(q, params=PARAMS, form="linear", extra=None):
    """Effectiveness matrix e_is (n x 3) under various functional forms."""
    al = np.array([params[s_][0] for s_ in S]); de = np.array([params[s_][1] for s_ in S])
    extra = extra or {}
    if form == "linear":
        g = q
    elif form == "concave":
        g = np.sqrt(q)
    elif form == "convex":
        g = q ** 2
    elif form == "threshold":
        g = (q >= extra.get("tau", 0.4)).astype(float)
    elif form == "interaction":
        # need in the targeted category is less effective when other needs remain unaddressed
        gam = extra.get("gamma", 0.5)
        g = q * (1 - gam * (1 - q))
    elif form == "saturating":
        k = extra.get("k", 5.0)
        g = (1 - np.exp(-k * q)) / (1 - np.exp(-k))
    else:
        raise ValueError(form)
    e = de + al * g
    if "compliance" in extra:
        e = e * np.array(extra["compliance"])
    if "hetero" in extra:  # per-student multiplier (n,) or (n,3)
        h = np.asarray(extra["hetero"])
        e = e * (h[:, None] if h.ndim == 1 else h)
    return np.clip(e, -1, 1)


def solve_assign(W, caps, allow_empty=True):
    """max sum W x  s.t. each row <=1, column sums <= caps. LP relaxation (TU). Returns assignment (-1 = none)."""
    n, k = W.shape
    c = -W.ravel()
    A_rows = np.zeros((n, n * k));
    for i in range(n):
        A_rows[i, i * k:(i + 1) * k] = 1
    A_cols = np.zeros((k, n * k))
    for s_ in range(k):
        A_cols[s_, s_::k] = 1
    A = np.vstack([A_rows, A_cols]); b = np.concatenate([np.ones(n), caps])
    res = linprog(c, A_ub=A, b_ub=b, bounds=(0, 1), method="highs")
    x = res.x.reshape(n, k)
    dev = np.abs(x - np.round(x)).max()
    a = np.full(n, -1)
    r, cidx = np.where(np.round(x) == 1)
    a[r] = cidx
    return a, dev, -res.fun


def solve_assign_sparse(W, caps):
    from scipy.sparse import lil_matrix
    n, k = W.shape
    A = lil_matrix((n + k, n * k))
    for i in range(n):
        for s_ in range(k):
            A[i, i * k + s_] = 1; A[n + s_, i * k + s_] = 1
    b = np.concatenate([np.ones(n), caps])
    res = linprog(-W.ravel(), A_ub=A.tocsr(), b_ub=b, bounds=(0, 1), method="highs")
    x = res.x.reshape(n, k)
    a = np.full(n, -1); r, cidx = np.where(np.round(x) == 1); a[r] = cidx
    return a, np.abs(x - np.round(x)).max(), -res.fun


def greedy(R, q, caps, order=None):
    caps = np.array(caps).copy(); n = len(R); a = np.full(n, -1)
    order = np.argsort(-R, kind="stable") if order is None else order
    for i in order:
        for s_ in np.argsort(-q[i], kind="stable"):
            if caps[s_] > 0:
                a[i] = s_; caps[s_] -= 1; break
    return a


def expert(R, finp, caps):
    caps = np.array(caps).copy(); n = len(R); a = np.full(n, -1)
    for i in np.argsort(-R, kind="stable"):
        pref = [1, 0, 2] if finp[i] else [0, 2, 1]
        for s_ in pref:
            if caps[s_] > 0:
                a[i] = s_; caps[s_] -= 1; break
    return a


def random_policy(n, caps, rng):
    slots = np.concatenate([np.full(int(c), s_) for s_, c in enumerate(caps)])
    rng.shuffle(slots)
    return slots[:n]


def benefit(y, E, a):
    m = a >= 0
    return float((y[m] * E[m, a[m]]).sum())


def alignment(a, finp, acap):
    """acap = approval rate < 0.5 (regardless of financial difficulty); both -> either service counts."""
    served = a >= 0
    has = served & (finp | acap)
    ok = (finp & (a == 1)) | (acap & (a == 0))
    return ok[has].mean(), has.sum()


class Run:
    """Fits the full CARE-PASS pipeline on one split."""
    def __init__(self, X, y, seed=42, features=None, groups=None, model_seed=42, split_seed=None):
        self.X, self.y = X, y
        self.groups = groups or GROUPS
        self.features = features or (CTX + FIN + ACA)
        tr, va, te = split(y, seed if split_seed is None else split_seed)
        self.tr, self.va, self.te = tr, va, te
        self.enc = Enc(self.features).fit(X.iloc[tr])
        M = lambda idx: self.enc.transform(X.iloc[idx])
        self.Mtr, self.Mva, self.Mte = M(tr), M(va), M(te)
        self.model = fit_model(self.Mtr, y[tr], model_seed)
        pva = self.model.predict_proba(self.Mva)[:, 1]
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pva, y[va])
        self.p_te = self.model.predict_proba(self.Mte)[:, 1]
        self.R_te = self.iso.predict(self.p_te)
        self.p_va = pva
        # cross-fitted isotonic on validation
        cf = np.zeros(len(va))
        for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=42).split(pva, y[va]):
            cf[b_] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pva[a_], y[va][a_]).predict(pva[b_])
        self.R_va = cf
        self.phi_tr = source_shap(self.model, self.Mtr, self.enc)
        self.phi_va = source_shap(self.model, self.Mva, self.enc)
        self.phi_te = source_shap(self.model, self.Mte, self.enc)
        g = {k: [c for c in v if c in self.features] for k, v in self.groups.items()}
        self.g = g
        self.Btr, self.Bva, self.Bte = (raw_intensity(p, g) for p in (self.phi_tr, self.phi_va, self.phi_te))
        self.mu = self.Btr.mean().to_dict()

    def q(self, part="te", variant="V3"):
        B = {"tr": self.Btr, "va": self.Bva, "te": self.Bte}[part]
        if variant == "V2":
            phi = {"tr": self.phi_tr, "va": self.phi_va, "te": self.phi_te}[part]
            B = raw_intensity(phi, self.g, mode="abs")
        return profile(B, self.mu, variant, ref=self.Btr)

    def need_acc(self, part="te", variant="V3", top=0.30):
        Xp = self.X.iloc[self.te if part == "te" else self.va]
        R = self.R_te if part == "te" else self.R_va
        fin, aca = proxies(Xp)
        k = int(round(top * len(R)))
        idx = np.argsort(-R, kind="stable")[:k]
        return need_accuracy(self.q(part, variant), fin, aca, idx)

    def caps(self, pct=(0.15, 0.05, 0.05)):
        n = len(self.te)
        return np.array([int(round(p * n)) for p in pct])
