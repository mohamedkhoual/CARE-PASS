"""All analyses for the SOIC revision. Writes results/results.json."""
import json, sys, time, numpy as np, pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import core
from core import *

OUT = {}
X, y, prot = load()
rng_master = np.random.default_rng(2026)


def ece(y_, p, bins=10):
    e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for k in range(bins):
        m = (p >= edges[k]) & ((p < edges[k + 1]) if k < bins - 1 else (p <= edges[k + 1]))
        if m.sum():
            e += m.mean() * abs(y_[m].mean() - p[m].mean())
    return e


def pool(R, K):
    return np.argsort(-R, kind="stable")[:K]


def policies(R, q, E, caps, finp, rng, extra=False, acaAll=None, qraw=None, y_=None):
    a, dev, _ = solve_assign(R[:, None] * E, caps)
    out = {"CARE": a, "Greedy": greedy(R, q, caps), "Expert": expert(R, finp, caps),
           "Random": random_policy(len(R), caps, rng)}
    if extra:
        # record-based rule: financial proxy -> aid, low approval -> tutoring, else advisor; overflow to next
        capsr = np.array(caps).copy(); ar = np.full(len(R), -1)
        for i in np.argsort(-R, kind="stable"):
            pref = [1, 0, 2] if finp[i] else ([0, 2, 1] if acaAll[i] else [2, 0, 1])
            for s_ in pref:
                if capsr[s_] > 0:
                    ar[i] = s_; capsr[s_] -= 1; break
        out["Record"] = ar
        # regret greedy on the same weights
        W = R[:, None] * E
        capsg = np.array(caps).copy(); ag = np.full(len(R), -1); left = set(range(len(R)))
        while left and capsg.sum() > 0:
            best, bi, bs = -1e9, None, None
            for i in left:
                avail = [s_ for s_ in range(3) if capsg[s_] > 0]
                w = sorted(W[i, avail], reverse=True)
                reg = w[0] - (w[1] if len(w) > 1 else 0)
                if reg > best:
                    best, bi, bs = reg, i, avail[int(np.argmax(W[i, avail]))]
            ag[bi] = bs; capsg[bs] -= 1; left.remove(bi)
        out["RegretGreedy"] = ag
        if qraw is not None:
            Eraw = eff(qraw)
            out["ILP_raw"] = solve_assign(R[:, None] * Eraw, caps)[0]
            out["Greedy_raw"] = greedy(R, qraw, caps)
        if y_ is not None:
            out["Oracle"] = solve_assign(y_[:, None] * E + 1e-9 * R[:, None] * E, caps)[0]
    return out, dev


t0 = time.time()
# ------------------------------------------------------------------ main split
r = Run(X, y, 42)
te = r.te; yt = y[te]; Xt = X.iloc[te]; R = r.R_te
fin_t, aca_t = proxies(Xt); low_t = low_approval(Xt)
caps = r.caps(); K = caps.sum()
P = pool(R, K)
q_all = r.q("te", "V3"); q1_all = r.q("te", "V1")
qP = q_all[P]; E = eff(qP)
pol, dev = policies(R[P], qP, E, caps, fin_t[P], np.random.default_rng(42), extra=True, acaAll=low_t[P],
                    qraw=q1_all[P], y_=yt[P])
pred = (R >= 0.5).astype(int)
tp = int(((pred == 1) & (yt == 1)).sum()); fp = int(((pred == 1) & (yt == 0)).sum())
tn = int(((pred == 0) & (yt == 0)).sum()); fn = int(((pred == 0) & (yt == 1)).sum())
OUT["pred"] = dict(auc=roc_auc_score(yt, R), prauc=average_precision_score(yt, R), brier=brier_score_loss(yt, R),
                   ece=ece(yt, R), acc=(tp + tn) / len(yt), prec=tp / (tp + fp), rec=tp / (tp + fn),
                   spec=tn / (tn + fp), bacc=(tp / (tp + fn) + tn / (tn + fp)) / 2, f1=2 * tp / (2 * tp + fp + fn), tp=tp)
OUT["split"] = dict(tr=len(r.tr), va=len(r.va), te=len(te), ytr=int(y[r.tr].sum()), yva=int(y[r.va].sum()), yte=int(yt.sum()))
OUT["mu"] = r.mu
OUT["need"] = {v: dict(val=r.need_acc("va", v)["overall"], **{k: float(x) for k, x in r.need_acc("te", v).items()})
               for v in ["V1", "V2", "V3", "V4"]}
OUT["caps"] = caps.tolist()
main = {}
for nm, a in pol.items():
    al, nal = alignment(a, fin_t[P], low_t[P])
    main[nm] = dict(B=benefit(yt[P], E, a), align=al, n_align=int(nal), cov=float(yt[P].sum() / yt.sum()),
                    n_fin=int((a == 1).sum()))
OUT["main"] = main
OUT["main_extra"] = dict(dev=float(dev), differ=int((pol["CARE"] != pol["Greedy"]).sum()),
                         covered=int(yt[P].sum()), boundary=float(R[P[-1]]), ties=int((R == R[P[-1]]).sum()),
                         ties_in=int((R[P] == R[P[-1]]).sum()), n_fin_dom=int((qP.argmax(1) == 1).sum()))
a_c, a_g = pol["CARE"], pol["Greedy"]
OUT["mech"] = dict(qfin_care=float(qP[a_c == 1, 1].mean()), qfin_greedy=float(qP[a_g == 1, 1].mean()),
                   R_care=float(R[P][a_c == 1].mean()), R_greedy=float(R[P][a_g == 1].mean()),
                   fin_ok_care=float(fin_t[P][a_c == 1].mean()), fin_ok_greedy=float(fin_t[P][a_g == 1].mean()),
                   moved=int(((a_g == 1) & (a_c != 1)).sum()),
                   moved_q=float(qP[(a_g == 1) & (a_c != 1), 1].mean()),
                   moved_to_ctx=int(((a_g == 1) & (a_c == 2)).sum()), moved_to_aca=int(((a_g == 1) & (a_c == 0)).sum()))
# oracle regret
B_or = main["Oracle"]["B"]
OUT["oracle"] = {k: main[k]["B"] / B_or for k in main}
# one-stage benchmark (A4)
E_all = eff(q_all)
a1, dev1, _ = solve_assign_sparse(R[:, None] * E_all, caps)
served1 = a1 >= 0
inP = np.zeros(len(te), bool); inP[P] = True
al1, nal1 = alignment(a1, fin_t, low_t)
OUT["onestage"] = dict(B=benefit(yt, E_all, a1), cov=float(yt[served1].sum() / yt.sum()), align=al1,
                       changed=int((served1 & ~inP).sum()), meanR=float(R[served1].mean()), meanR_two=float(R[P].mean()),
                       minR=float(R[served1].min()), dev=float(dev1))
a1o, _, _ = solve_assign_sparse(yt[:, None] * E_all + 1e-9 * R[:, None] * E_all, caps)
OUT["onestage"]["B_oracle"] = benefit(yt, E_all, a1o)
print("main done", time.time() - t0, flush=True)

# ------------------------------------------------------------------ paired bootstrap (1000)
NB = 1000
rngb = np.random.default_rng(7)
names = ["CARE", "Greedy", "Expert", "Random", "Record", "RegretGreedy", "ILP_raw", "Greedy_raw"]
diffs = {k: [] for k in names[1:]}; dal = {k: [] for k in names[1:]}; wins = {k: 0 for k in names[1:]}
for b in range(NB):
    idx = rngb.integers(0, len(te), len(te))
    Rb = R[idx]; Pb = idx[pool(Rb, K)]
    qb = q_all[Pb]; Eb = eff(qb)
    pb, _ = policies(R[Pb], qb, Eb, caps, fin_t[Pb], np.random.default_rng(b), extra=True, acaAll=low_t[Pb], qraw=q1_all[Pb])
    Bc = benefit(yt[Pb], Eb, pb["CARE"]); Ac = alignment(pb["CARE"], fin_t[Pb], low_t[Pb])[0]
    for k in names[1:]:
        Bk = benefit(yt[Pb], Eb, pb[k]); diffs[k].append(Bc - Bk); wins[k] += Bc > Bk
        dal[k].append(Ac - alignment(pb[k], fin_t[Pb], low_t[Pb])[0])
OUT["boot"] = {k: dict(lo=float(np.percentile(diffs[k], 2.5)), hi=float(np.percentile(diffs[k], 97.5)),
                       win=int(wins[k]), al_lo=float(np.percentile(dal[k], 2.5)), al_hi=float(np.percentile(dal[k], 97.5)))
               for k in names[1:]}
print("boot done", time.time() - t0, flush=True)


# ------------------------------------------------------------------ effectiveness scenarios + functional forms (A1)
def draw_params(rng):
    return {s_: (rng.uniform(0.10, 0.50), rng.uniform(0.0, 0.10)) for s_ in S}


fixed_main = {"CARE": pol["CARE"], "Greedy": pol["Greedy"], "Expert": pol["Expert"], "Random": pol["Random"]}
low25 = (Xt["Age at enrollment"].to_numpy() >= 25)[P]
evening = (Xt["Daytime/evening attendance"].astype(int).to_numpy() == 0)[P]


def scenario_E(form, rng, params):
    ex = {}
    f = form
    if form == "linear_param":
        f = "linear"
    elif form == "threshold":
        ex["tau"] = rng.uniform(0.25, 0.60)
    elif form == "interaction":
        ex["gamma"] = rng.uniform(0.2, 1.0)
    elif form == "saturating":
        ex["k"] = rng.uniform(2, 10)
    elif form == "negative_baseline":
        f = "linear"
        params = {s_: (params[s_][0], rng.uniform(-0.05, 0.02)) for s_ in S}
    elif form == "compliance":
        f = "linear"; ex["compliance"] = [rng.uniform(0.4, 1.0) for _ in S]
    elif form == "heterogeneous":
        f = "linear"
        h = np.ones((len(P), 3))
        for grp in (low25, evening):
            mult = rng.uniform(0.3, 1.7, 3)
            h[grp] = h[grp] * mult
        ex["hetero"] = h
    return eff(qP, params, f, ex)


FORMS = ["linear_param", "concave", "convex", "threshold", "saturating", "interaction", "negative_baseline",
         "compliance", "heterogeneous"]
NS = 500
forms_out = {}
for form in FORMS:
    rng = np.random.default_rng(500 + FORMS.index(form))
    g_re, g_fx, ge_re, ge_fx, unass = [], [], [], [], []
    for sidx in range(NS):
        params = draw_params(rng)
        Es = scenario_E(form, rng, params)
        a_re, _, _ = solve_assign(R[P][:, None] * Es, caps)
        # greedy and expert are rule-based and do not depend on the effectiveness model
        Bg = benefit(yt[P], Es, pol["Greedy"]); Be = benefit(yt[P], Es, pol["Expert"])
        Bre = benefit(yt[P], Es, a_re); Bfx = benefit(yt[P], Es, pol["CARE"])
        g_re.append(Bre / Bg - 1 if Bg > 0 else np.nan); g_fx.append(Bfx / Bg - 1 if Bg > 0 else np.nan)
        ge_re.append(Bre / Be - 1 if Be > 0 else np.nan); ge_fx.append(Bfx / Be - 1 if Be > 0 else np.nan)
        unass.append(int((a_re < 0).sum()))
    g_re, g_fx = np.array(g_re), np.array(g_fx)
    forms_out[form] = dict(re_win=int((g_re > 0).sum()), re_mean=float(np.nanmean(g_re)), re_min=float(np.nanmin(g_re)),
                           re_max=float(np.nanmax(g_re)), fx_win=int((g_fx > 0).sum()), fx_mean=float(np.nanmean(g_fx)),
                           fx_min=float(np.nanmin(g_fx)), fx_max=float(np.nanmax(g_fx)),
                           re_exp_mean=float(np.nanmean(ge_re)), fx_exp_mean=float(np.nanmean(ge_fx)),
                           fx_exp_win=int((np.array(ge_fx) > 0).sum()), unassigned_mean=float(np.mean(unass)), n=NS)
OUT["forms"] = forms_out
print("forms done", time.time() - t0, flush=True)

# ------------------------------------------------------------------ capacity settings
capset = {"main": (0.15, 0.05, 0.05), "tight_fin": (0.15, 0.03, 0.05), "scarce": (0.10, 0.03, 0.02), "generous": (0.20, 0.08, 0.05)}
OUT["capacity"] = {}
for nm, pct in capset.items():
    cp = r.caps(pct); Pc = pool(R, cp.sum()); qc = q_all[Pc]; Ec = eff(qc)
    pc, _ = policies(R[Pc], qc, Ec, cp, fin_t[Pc], np.random.default_rng(42))
    OUT["capacity"][nm] = dict(caps=cp.tolist(), **{k: benefit(yt[Pc], Ec, v) for k, v in pc.items()},
                               **{f"al_{k}": alignment(v, fin_t[Pc], low_t[Pc])[0] for k, v in pc.items()})

# ------------------------------------------------------------------ tie-breaking
order_tb = np.lexsort((-r.p_te, -R))
Ptb = order_tb[:K]; qt = q_all[Ptb]; Et = eff(qt)
ptb, _ = policies(R[Ptb], qt, Et, caps, fin_t[Ptb], np.random.default_rng(42))
OUT["tiebreak"] = dict(changed=int(len(set(P) - set(Ptb))), cov=float(yt[Ptb].sum() / yt.sum()),
                       CARE=benefit(yt[Ptb], Et, ptb["CARE"]), Greedy=benefit(yt[Ptb], Et, ptb["Greedy"]))


# ------------------------------------------------------------------ generic variant runner
def run_variant(run, groups_override=None, proxy_fn=None, part_note=""):
    Rv = run.R_te; tev = run.te; Xv = X.iloc[tev]; yv = y[tev]
    fv, av = proxies(Xv) if proxy_fn is None else proxy_fn(Xv)
    lowv = low_approval(Xv) if proxy_fn is None else av | (fv & (Xv["Approval Rate"] < 0.5).to_numpy())
    capsv = run.caps(); Pv = pool(Rv, capsv.sum())
    res = dict(auc=roc_auc_score(yv, Rv), brier=brier_score_loss(yv, Rv))
    accs = {}
    for v in ["V1", "V3"]:
        qv = run.q("te", v)
        k = int(round(0.3 * len(Rv))); idx = np.argsort(-Rv, kind="stable")[:k]
        accs[v] = need_accuracy(qv, fv, av, idx)
        # validation
        Xva = X.iloc[run.va]; fva, ava = proxies(Xva) if proxy_fn is None else proxy_fn(Xva)
        kv = int(round(0.3 * len(run.R_va))); iv = np.argsort(-run.R_va, kind="stable")[:kv]
        accs[v]["val"] = need_accuracy(run.q("va", v), fva, ava, iv)["overall"]
    res["need"] = {v: {k: float(x) for k, x in d.items()} for v, d in accs.items()}
    sel = max(["V1", "V3"], key=lambda v: accs[v]["val"])
    qv = run.q("te", sel)[Pv]; Ev = eff(qv)
    pv, _ = policies(Rv[Pv], qv, Ev, capsv, fv[Pv], np.random.default_rng(42))
    res.update({k: benefit(yv[Pv], Ev, a) for k, a in pv.items()})
    res["align"] = {k: alignment(a, fv[Pv], lowv[Pv])[0] for k, a in pv.items()}
    res["cov"] = float(yv[Pv].sum() / yv.sum()); res["selected"] = sel
    return res


# no composite indicator
r_nc = Run(X, y, 42, features=CTX + ["Debtor", "Tuition fees up to date", "Scholarship holder"] + ACA)
OUT["no_composite"] = run_variant(r_nc)
print("variants 1", time.time() - t0, flush=True)

# A3: first-semester model
ACA1 = ["Approval Rate S1", "Grade S1", "Nonapproved Units S1", "Enrolled Units S1", "Evaluations S1"]
g1 = {"aca": ACA1, "fin": FIN, "ctx": CTX}


def proxies_s1(Xp):
    f = ((Xp["Debtor"].astype(int) == 1) | (Xp["Tuition fees up to date"].astype(int) == 0)).to_numpy()
    a = (Xp["Approval Rate S1"] < 0.5).to_numpy() & ~f
    return f, a


r_t1 = Run(X, y, 42, features=CTX + FIN + ACA1, groups=g1)
OUT["t1"] = run_variant(r_t1, proxy_fn=proxies_s1)
# A3: no financial-timing variables
gnf = {"aca": ACA, "fin": ["Scholarship holder"], "ctx": CTX}
r_nf = Run(X, y, 42, features=CTX + ["Scholarship holder"] + ACA, groups=gnf)
OUT["no_fin_timing"] = run_variant(r_nf)
# A3: both restrictions (first semester, no debtor/tuition)
r_strict = Run(X, y, 42, features=CTX + ["Scholarship holder"] + ACA1, groups={"aca": ACA1, "fin": ["Scholarship holder"], "ctx": CTX})
OUT["strict"] = run_variant(r_strict, proxy_fn=proxies_s1)
print("variants A3", time.time() - t0, flush=True)

# A7: macro variables separated (not actionable)
MACRO = ["Unemployment rate", "Inflation rate", "GDP"]
r_mac = Run(X, y, 42, groups={"aca": ACA, "fin": FIN, "ctx": [c for c in CTX if c not in MACRO]})
OUT["no_macro_need"] = run_variant(r_mac)

# A2: leave-proxy-out need attribution (same model, reduced groups)
def lpo(drop):
    gg = {k: [c for c in v if c not in drop] for k, v in GROUPS.items()}
    Btr = raw_intensity(r.phi_tr, gg); Bte = raw_intensity(r.phi_te, gg); Bva = raw_intensity(r.phi_va, gg)
    mu = Btr.mean().to_dict()
    k = int(round(0.3 * len(R))); idx = np.argsort(-R, kind="stable")[:k]
    kv = int(round(0.3 * len(r.R_va))); iv = np.argsort(-r.R_va, kind="stable")[:kv]
    fva, ava = proxies(X.iloc[r.va])
    out = {}
    for v in ["V1", "V3"]:
        d = need_accuracy(profile(Bte, mu, v), fin_t, aca_t, idx)
        d["val"] = need_accuracy(profile(Bva, mu, v), fva, ava, iv)["overall"]
        out[v] = {kk: float(x) for kk, x in d.items()}
    out["mu"] = mu
    return out


OUT["lpo1"] = lpo(["Debtor", "Tuition fees up to date", "Financial AdminRisk", "Approval Rate"])
OUT["lpo2"] = lpo(["Debtor", "Tuition fees up to date", "Financial AdminRisk", "Approval Rate", "Nonapproved Units", "Academic Momentum"])
k30 = int(round(0.3 * len(R))); i30 = np.argsort(-R, kind="stable")[:k30]
OUT["trivial"] = dict(all_fin=float(fin_t[i30].sum() / (fin_t[i30].sum() + aca_t[i30].sum())))

# A7: alternative normalizations
OUT["norms"] = {}
for v in ["V1", "V3", "SD", "MEDIAN", "MAX", "QUANTILE"]:
    qv = r.q("te", v); qvP = qv[P]; Ev = eff(qvP)
    pv, _ = policies(R[P], qvP, Ev, caps, fin_t[P], np.random.default_rng(42))
    k = int(round(0.3 * len(R))); idx = np.argsort(-R, kind="stable")[:k]
    fva, ava = proxies(X.iloc[r.va]); kv = int(round(0.3 * len(r.R_va))); iv = np.argsort(-r.R_va, kind="stable")[:kv]
    OUT["norms"][v] = dict(val=need_accuracy(r.q("va", v), fva, ava, iv)["overall"],
                           **{kk: float(x) for kk, x in need_accuracy(qv, fin_t, aca_t, idx).items()},
                           gain=benefit(yt[P], Ev, pv["CARE"]) / benefit(yt[P], Ev, pv["Greedy"]) - 1,
                           align_care=alignment(pv["CARE"], fin_t[P], low_t[P])[0])
print("A2/A7", time.time() - t0, flush=True)

# A7/B3: SHAP need-profile stability under refitting (bootstrap of training set) and model seed
dom_main = q_all.argmax(1)
stab = []
for b in range(50):
    rb = np.random.default_rng(1000 + b)
    tri = rb.choice(r.tr, len(r.tr), replace=True)
    m = fit_model(r.Mtr[np.searchsorted(r.tr, tri)] if False else r.enc.transform(X.iloc[tri]), y[tri], 42 + b)
    pva = m.predict_proba(r.Mva)[:, 1]
    iso = core.IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pva, y[r.va])
    Rb = iso.predict(m.predict_proba(r.Mte)[:, 1])
    phtr = source_shap(m, r.enc.transform(X.iloc[tri]), r.enc); phte = source_shap(m, r.Mte, r.enc)
    mu_b = raw_intensity(phtr).mean().to_dict()
    qb = profile(raw_intensity(phte), mu_b, "V3")
    qb1 = profile(raw_intensity(phte), mu_b, "V1")
    Pb = pool(Rb, K); Eb = eff(qb[Pb])
    ab, _, _ = solve_assign(Rb[Pb][:, None] * Eb, caps)
    common = np.intersect1d(P, Pb)
    map_main = dict(zip(P, pol["CARE"])); map_b = dict(zip(Pb, ab))
    same = np.mean([map_main[i] == map_b[i] for i in common])
    # greedy stability for comparison
    gb = greedy(Rb[Pb], qb[Pb], caps); map_gb = dict(zip(Pb, gb)); map_g = dict(zip(P, pol["Greedy"]))
    same_g = np.mean([map_g[i] == map_gb[i] for i in common])
    stab.append(dict(dom_agree_top=float((qb.argmax(1)[i30] == dom_main[i30]).mean()),
                     dom_agree_v1=float((qb1.argmax(1)[i30] == q1_all.argmax(1)[i30]).mean()),
                     qfin_corr=float(np.corrcoef(qb[i30, 1], q_all[i30, 1])[0, 1]),
                     pool_overlap=float(len(common) / K), assign_same=float(same), assign_same_greedy=float(same_g),
                     acc=float(need_accuracy(qb, fin_t, aca_t, np.argsort(-Rb, kind="stable")[:k30])["overall"]),
                     acc_v1=float(need_accuracy(qb1, fin_t, aca_t, np.argsort(-Rb, kind="stable")[:k30])["overall"]),
                     gain=benefit(yt[Pb], Eb, ab) / benefit(yt[Pb], Eb, gb) - 1))
OUT["stability"] = {k: dict(mean=float(np.mean([s[k] for s in stab])), min=float(np.min([s[k] for s in stab])),
                            max=float(np.max([s[k] for s in stab]))) for k in stab[0]}
print("stability", time.time() - t0, flush=True)

# ------------------------------------------------------------------ repeated splits (seeds 100-109)
rep = []
for sd in range(100, 110):
    rr = Run(X, y, sd)
    Rr = rr.R_te; yr = y[rr.te]; Xr = X.iloc[rr.te]; fr, ar_ = proxies(Xr); lr_ = low_approval(Xr)
    accs = {v: rr.need_acc("va", v)["overall"] for v in ["V1", "V2", "V3", "V4"]}
    sel = max(accs, key=accs.get)
    cr = rr.caps(); Pr = pool(Rr, cr.sum()); qr = rr.q("te", sel)[Pr]; Er = eff(qr)
    pr, _ = policies(Rr[Pr], qr, Er, cr, fr[Pr], np.random.default_rng(sd))
    rep.append(dict(seed=sd, sel=sel, val_v3=accs["V3"], val_v1=accs["V1"], cov=float(yr[Pr].sum() / yr.sum()),
                    auc=roc_auc_score(yr, Rr),
                    **{k: benefit(yr[Pr], Er, a) for k, a in pr.items()},
                    **{f"al_{k}": alignment(a, fr[Pr], lr_[Pr])[0] for k, a in pr.items()}))
OUT["repeated"] = rep
print("repeated", time.time() - t0, flush=True)

# ------------------------------------------------------------------ fairness (A5): metrics + bootstrap CIs
gender_m = (prot["Gender"].to_numpy()[te] == 1)
grpdefs = {"Gender (F vs M)": ~gender_m, "Age at enrollment (<25 vs >=25)": Xt["Age at enrollment"].to_numpy() < 25,
           "Displaced (no vs yes)": Xt["Displaced"].astype(int).to_numpy() == 0,
           "International (no vs yes)": prot["International"].to_numpy()[te] == 0,
           "Scholarship (no vs yes)": Xt["Scholarship holder"].astype(int).to_numpy() == 0}


def fair_metrics(Rv, yv, a_full, g):
    served = a_full >= 0; hi = Rv >= 0.5
    def rate(mask):
        return served[mask].mean() if mask.sum() else np.nan
    finaid = a_full == 1
    def frate(mask):
        m = mask & served
        return finaid[m].mean() if m.sum() else np.nan
    return dict(access=rate(hi & g) - rate(hi & ~g), eo=rate((yv == 1) & g) - rate((yv == 1) & ~g),
                dp=rate(g) - rate(~g), fin=frate(g) - frate(~g),
                n_g=int((hi & g).sum()), n_ng=int((hi & ~g).sum()),
                access_g=rate(hi & g), access_ng=rate(hi & ~g), fin_g=frate(g), fin_ng=frate(~g),
                eo_g=rate((yv == 1) & g), eo_ng=rate((yv == 1) & ~g))


def full_assign(Pv, a):
    out = np.full(len(te), -1); out[Pv] = a; return out


a_full = full_assign(P, pol["CARE"]); g_full = full_assign(P, pol["Greedy"])
fair = {}
for gname, g in grpdefs.items():
    point = fair_metrics(R, yt, a_full, g); point_g = fair_metrics(R, yt, g_full, g)
    bs = {k: [] for k in ["access", "eo", "dp", "fin"]}
    rb = np.random.default_rng(11)
    for b in range(1000):
        idx = rb.integers(0, len(te), len(te))
        Pb_ = pool(R[idx], K); qb = q_all[idx][Pb_]
        ab, _, _ = solve_assign(R[idx][Pb_][:, None] * eff(qb), caps)
        af = np.full(len(idx), -1); af[Pb_] = ab
        m = fair_metrics(R[idx], yt[idx], af, g[idx])
        for k in bs:
            bs[k].append(m[k])
    fair[gname] = dict(point={k: float(v) for k, v in point.items()}, greedy={k: float(v) for k, v in point_g.items()},
                       ci={k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in bs.items()})
OUT["fair"] = fair

# B13: fairness-constrained assignment: |fin-aid share F - M| <= eps among served (pool fixed)
def fair_constrained(eps):
    n = len(P); W = (R[P][:, None] * E).ravel()
    gF = (~gender_m)[P]; nF, nM = gF.sum(), (~gF).sum()
    A = []; lb = []; ub = []
    for i in range(n):
        row = np.zeros(n * 3); row[i * 3:(i + 1) * 3] = 1; A.append(row); lb.append(0); ub.append(1)
    for s_ in range(3):
        row = np.zeros(n * 3); row[s_::3] = 1; A.append(row); lb.append(0); ub.append(caps[s_])
    row = np.zeros(n * 3)
    for i in range(n):
        row[i * 3 + 1] = (1 / nF) if gF[i] else (-1 / nM)
    A.append(row); lb.append(-eps); ub.append(eps)
    res = milp(-W, constraints=LinearConstraint(np.array(A), lb, ub), integrality=np.ones(n * 3), bounds=Bounds(0, 1))
    x = np.round(res.x).reshape(n, 3); a = np.where(x.sum(1) > 0, x.argmax(1), -1)
    return dict(B=benefit(yt[P], E, a), gap=float((a[gF] == 1).mean() - (a[~gF] == 1).mean()),
                align=alignment(a, fin_t[P], low_t[P])[0])


OUT["fair_constrained"] = {str(e): fair_constrained(e) for e in [0.10, 0.05, 0.02]}
print("fair", time.time() - t0, flush=True)

# ------------------------------------------------------------------ implementation sensitivity (encoding / column order)
BIN = ["Daytime/evening attendance", "Displaced", "Debtor", "Tuition fees up to date", "Scholarship holder"]
impl = []
base_cat = list(core.CAT)
for on, feats in {"ctx-fin-aca": CTX + FIN + ACA, "aca-fin-ctx": ACA + FIN + CTX, "fin-aca-ctx": FIN + ACA + CTX}.items():
    for bn, cs in [("one-hot binary", base_cat), ("0/1 binary", [c for c in base_cat if c not in BIN])]:
        core.CAT[:] = cs
        rv = Run(X, y, 42, features=feats)
        Rv = rv.R_te; Pv = pool(Rv, K); qv = rv.q("te", "V3")[Pv]; Ev = eff(qv)
        av, _, _ = solve_assign(Rv[Pv][:, None] * Ev, caps); gv = greedy(Rv[Pv], qv, caps)
        impl.append(dict(order=on, binary=bn, auc=roc_auc_score(yt, Rv), care=benefit(yt[Pv], Ev, av),
                         greedy=benefit(yt[Pv], Ev, gv), acc=rv.need_acc("te", "V3")["overall"]))
core.CAT[:] = base_cat
OUT["impl"] = impl

# ------------------------------------------------------------------ scalability (synthetic)
sc = []
for n in [1000, 5000, 10000]:
    rs = np.random.default_rng(n)
    Rn = rs.uniform(0.5, 1, n); qn = rs.dirichlet([1, 1, 1], n); cn = np.array([int(n * 0.6), int(n * 0.2), n - int(n * 0.6) - int(n * 0.2)])
    t1 = time.time(); an, devn, _ = solve_assign_sparse(Rn[:, None] * eff(qn), cn); sc.append(dict(n=n, sec=time.time() - t1, dev=float(devn)))
OUT["scal"] = sc
OUT["runtime_s"] = time.time() - t0
json.dump(OUT, open("results/results.json", "w"), indent=1, default=float)
print("ALL DONE", time.time() - t0)
