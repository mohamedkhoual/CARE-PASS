"""External replication of CARE-PASS on the Open University Learning Analytics Dataset (OULAD).
Decision point: day 75 of each module presentation; students who unregistered on or before day 75 are excluded.
Outcome: withdrawal after day 75 (final_result == 'Withdrawn')."""
import json, sys, time, numpy as np, pandas as pd
import core
from core import *
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

D = 75
P_ = sys.argv[1] if len(sys.argv) > 1 else "oulad/"


def build():
    si = pd.read_csv(P_ + "studentInfo.csv"); reg = pd.read_csv(P_ + "studentRegistration.csv")
    a = pd.read_csv(P_ + "assessments.csv"); sa = pd.read_csv(P_ + "studentAssessment.csv")
    vle = pd.read_csv(P_ + "studentVle.csv")
    key = ["code_module", "code_presentation", "id_student"]
    df = si.merge(reg, on=key)
    df = df[~(df.date_unregistration <= D)].reset_index(drop=True)
    y = (df.final_result == "Withdrawn").astype(int).to_numpy()
    # assessments due by D (non-exam)
    ad = a[(a.assessment_type != "Exam") & (a.date <= D)]
    due = ad.groupby(["code_module", "code_presentation"]).size().rename("n_due").reset_index()
    sub = sa.merge(ad, on="id_assessment")
    sub = sub[sub.date_submitted <= D]
    sub["late"] = (sub.date_submitted > sub.date).astype(int)
    sub["passed"] = (sub.score >= 40).astype(int)
    g = sub.groupby(key).agg(n_sub=("score", "size"), mean_score=("score", "mean"), n_late=("late", "sum"),
                             n_pass=("passed", "sum")).reset_index()
    df = df.merge(due, on=["code_module", "code_presentation"], how="left").merge(g, on=key, how="left")
    for c in ["n_sub", "n_late", "n_pass"]:
        df[c] = df[c].fillna(0)
    df["mean_score"] = df["mean_score"].fillna(0)
    df["Submission Rate"] = df.n_sub / df.n_due
    df["Pass Rate"] = df.n_pass / df.n_due
    df["Mean Score"] = df.mean_score
    df["Late Submissions"] = df.n_late
    df["Missed Assessments"] = df.n_due - df.n_sub
    # VLE engagement up to D
    v = vle[vle.date <= D]
    vg = v.groupby(key).agg(clicks=("sum_click", "sum"), days=("date", "nunique")).reset_index()
    vr = v[v.date > D - 14].groupby(key).agg(recent=("sum_click", "sum")).reset_index()
    df = df.merge(vg, on=key, how="left").merge(vr, on=key, how="left")
    df["VLE Clicks"] = np.log1p(df.clicks.fillna(0)); df["VLE Active Days"] = df.days.fillna(0)
    df["Recent Clicks"] = np.log1p(df.recent.fillna(0))
    imd_map = {f"{10*k}-{10*k+10}%": 10 * k + 5 for k in range(10)}; imd_map["10-20"] = 15
    df["IMD Deprivation"] = 100 - df.imd_band.map(imd_map).fillna(50)  # higher = more deprived
    df["IMD Missing"] = df.imd_band.isna().astype(int)
    df["Registration Lead"] = -df.date_registration.fillna(df.date_registration.median())
    X = pd.DataFrame({
        "Module": df.code_module.astype(str), "Region": df.region.astype(str),
        "Highest Education": df.highest_education.astype(str), "Age Band": df.age_band.astype(str),
        "Previous Attempts": df.num_of_prev_attempts.astype(float), "Studied Credits": df.studied_credits.astype(float),
        "Registration Lead": df["Registration Lead"].astype(float),
        "VLE Clicks": df["VLE Clicks"], "VLE Active Days": df["VLE Active Days"], "Recent Clicks": df["Recent Clicks"],
        "Submission Rate": df["Submission Rate"], "Pass Rate": df["Pass Rate"], "Mean Score": df["Mean Score"],
        "Late Submissions": df["Late Submissions"].astype(float), "Missed Assessments": df["Missed Assessments"].astype(float),
        "IMD Deprivation": df["IMD Deprivation"].astype(float), "IMD Missing": df["IMD Missing"].astype(float)})
    prot = df[["gender", "disability"]].copy()
    return X, y, prot, df


ACA_O = ["Submission Rate", "Pass Rate", "Mean Score", "Late Submissions", "Missed Assessments"]
FIN_O = ["IMD Deprivation", "IMD Missing"]
CTX_O = ["Module", "Region", "Highest Education", "Age Band", "Previous Attempts", "Studied Credits",
         "Registration Lead", "VLE Clicks", "VLE Active Days", "Recent Clicks"]
G_O = {"aca": ACA_O, "fin": FIN_O, "ctx": CTX_O}


def proxies_o(Xp):
    f = (Xp["IMD Deprivation"] >= 80).to_numpy() & (Xp["IMD Missing"] == 0).to_numpy()   # most deprived 20%
    lowp = (Xp["Pass Rate"] < 0.5).to_numpy()
    return f, lowp & ~f, lowp


def main():
    t0 = time.time()
    X, y, prot, df = build()
    core.CAT[:] = ["Module", "Region", "Highest Education", "Age Band"]
    out = dict(n=len(y), n_drop=int(y.sum()), rate=float(y.mean()))
    r = Run(X, y, 42, features=CTX_O + FIN_O + ACA_O, groups=G_O)
    te = r.te; yt = y[te]; R = r.R_te; Xt = X.iloc[te]
    fin, aca, low = proxies_o(Xt)
    out["pred"] = dict(auc=roc_auc_score(yt, R), prauc=average_precision_score(yt, R), brier=brier_score_loss(yt, R))
    out["mu"] = r.mu
    k = int(round(0.3 * len(R))); idx = np.argsort(-R, kind="stable")[:k]
    fva, ava, _ = proxies_o(X.iloc[r.va]); kv = int(round(0.3 * len(r.R_va))); iv = np.argsort(-r.R_va, kind="stable")[:kv]
    out["need"] = {}
    for v in ["V1", "V2", "V3", "V4"]:
        d = need_accuracy(r.q("te", v), fin, aca, idx); d["val"] = need_accuracy(r.q("va", v), fva, ava, iv)["overall"]
        out["need"][v] = {kk: float(x) for kk, x in d.items()}
    sel = max(out["need"], key=lambda v: out["need"][v]["val"]); out["selected"] = sel
    caps = r.caps(); K = caps.sum(); out["caps"] = caps.tolist()
    P = np.argsort(-R, kind="stable")[:K]
    q = r.q("te", "V3"); qP = q[P]; E = eff(qP)
    a, dev, _ = solve_assign_sparse(R[P][:, None] * E, caps)
    pol = {"CARE": a, "Greedy": greedy(R[P], qP, caps), "Expert": expert(R[P], fin[P], caps),
           "Random": random_policy(K, caps, np.random.default_rng(42))}
    pol["Oracle"] = solve_assign_sparse(yt[P][:, None] * E + 1e-9 * R[P][:, None] * E, caps)[0]
    out["main"] = {nm: dict(B=benefit(yt[P], E, al), align=alignment(al, fin[P], low[P])[0]) for nm, al in pol.items()}
    out["cov"] = float(yt[P].sum() / yt.sum()); out["dev"] = float(dev)
    # bootstrap (500, Stage 1 + policies recomputed)
    rb = np.random.default_rng(7); diffs = {kk: [] for kk in ["Greedy", "Expert", "Random"]}; wins = {kk: 0 for kk in diffs}
    for b in range(500):
        ii = rb.integers(0, len(te), len(te)); Pb = ii[np.argsort(-R[ii], kind="stable")[:K]]
        Eb = eff(q[Pb]); ab, _, _ = solve_assign_sparse(R[Pb][:, None] * Eb, caps); Bc = benefit(yt[Pb], Eb, ab)
        for nm, al in [("Greedy", greedy(R[Pb], q[Pb], caps)), ("Expert", expert(R[Pb], fin[Pb], caps)),
                       ("Random", random_policy(K, caps, np.random.default_rng(b)))]:
            Bk = benefit(yt[Pb], Eb, al); diffs[nm].append(Bc - Bk); wins[nm] += Bc > Bk
    out["boot"] = {kk: dict(lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)), win=int(wins[kk])) for kk, v in diffs.items()}
    # 500 parameter scenarios: re-optimized and fixed
    rng = np.random.default_rng(500); g_re, g_fx = [], []
    for s_ in range(500):
        pr = {ss: (rng.uniform(.1, .5), rng.uniform(0, .1)) for ss in S}; Es = eff(qP, pr)
        are, _, _ = solve_assign_sparse(R[P][:, None] * Es, caps); Bg = benefit(yt[P], Es, pol["Greedy"])
        g_re.append(benefit(yt[P], Es, are) / Bg - 1); g_fx.append(benefit(yt[P], Es, pol["CARE"]) / Bg - 1)
    out["scen"] = dict(re_win=int((np.array(g_re) > 0).sum()), re_mean=float(np.mean(g_re)), re_min=float(np.min(g_re)),
                       fx_win=int((np.array(g_fx) > 0).sum()), fx_mean=float(np.mean(g_fx)), fx_min=float(np.min(g_fx)))
    # repeated splits
    rep = []
    for sd in range(100, 105):
        rr = Run(X, y, sd, features=CTX_O + FIN_O + ACA_O, groups=G_O); Rr = rr.R_te; yr = y[rr.te]
        fr, _, lr = proxies_o(X.iloc[rr.te]); cr = rr.caps(); Pr = np.argsort(-Rr, kind="stable")[:cr.sum()]
        qr = rr.q("te", "V3")[Pr]; Er = eff(qr); ar, _, _ = solve_assign_sparse(Rr[Pr][:, None] * Er, cr)
        rep.append(dict(seed=sd, auc=roc_auc_score(yr, Rr), CARE=benefit(yr[Pr], Er, ar),
                        Greedy=benefit(yr[Pr], Er, greedy(Rr[Pr], qr, cr)), Expert=benefit(yr[Pr], Er, expert(Rr[Pr], fr[Pr], cr))))
    out["repeated"] = rep
    out["runtime"] = time.time() - t0
    json.dump(out, open("results/oulad.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
