"""ResistNet external-validation pipeline on eICU-CRD v2.0.

Mirrors resistnet_pipeline.py (MIMIC-IV) so the two runs are comparable.
Reads  C:\\physionet\\eicu-crd-2.0
Writes C:\\physionet\\resistnet_eicu\\results_eicu.json   (aggregate only - safe to share)
       C:\\physionet\\resistnet_eicu\\graph_local_do_not_share\\  (patient level - keep local)

Structural differences from the MIMIC-IV run, recorded in results_eicu.json["deviations"]:
  * eICU stores relative offsets in minutes, not timestamps. All times here are
    minutes from unit admission; hospital-relative time = offset - hospitaladmitoffset.
  * microLab has no result or report time, so the result-visible time rho and the
    report-delay analysis are not computable. Only the event time tau exists.
  * No EMAR equivalent. Exposure comes from medication (orders not cancelled) plus
    infusionDrug. The order-to-administration gap cannot be measured.
  * microLab is sparse: only a minority of unit stays have any culture at all.
  * Patient identity is uniquepid; a patient may appear in several hospitals.
"""

import gzip
import json
import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

IN_DIR = r"C:\physionet\eicu-crd-2.0"
OUT_DIR = r"C:\physionet\resistnet_eicu"
GRAPH_DIR = os.path.join(OUT_DIR, "graph_local_do_not_share")

SEED = 20260101
N_FOLDS = 5
N_BOOT = 1000
MIN_CELL = 10          # suppress any shared cell below this count
PRIOR_M = 10.0         # target-encoding shrinkage
INTERMEDIATE_NS = False   # False = intermediate results excluded, as in the MIMIC-IV primary configuration
LEARNER = "HistGradientBoostingClassifier"

# --------------------------------------------------------------------------
# drug vocabulary - same canonical names and classes as the MIMIC-IV run
# --------------------------------------------------------------------------

DRUG_RULES = [
    (r"amikacin", "amikacin", "aminoglycoside"),
    (r"gentamicin", "gentamicin", "aminoglycoside"),
    (r"tobramycin", "tobramycin", "aminoglycoside"),
    (r"streptomycin", "streptomycin", "aminoglycoside"),
    (r"amox\w*.*clav|augmentin", "amoxicillin-clavulanate", "beta-lactam-inhibitor"),
    (r"ampicillin.*sulbactam|unasyn", "ampicillin-sulbactam", "beta-lactam-inhibitor"),
    (r"piperacillin.*tazo|zosyn", "piperacillin-tazobactam", "beta-lactam-inhibitor"),
    (r"ceftazidime.*avibactam|avycaz", "ceftazidime-avibactam", "beta-lactam-inhibitor"),
    (r"ceftolozane", "ceftolozane-tazobactam", "beta-lactam-inhibitor"),
    (r"^amox|amoxicillin(?!.*clav)", "amoxicillin", "penicillin"),
    (r"ampicillin(?!.*sulb)", "ampicillin", "penicillin"),
    (r"penicillin", "penicillin", "penicillin"),
    (r"nafcillin", "nafcillin", "penicillin"),
    (r"oxacillin", "oxacillin", "penicillin"),
    (r"piperacillin(?!.*tazo)", "piperacillin", "penicillin"),
    (r"cefazolin|ancef|kefzol", "cefazolin", "cephalosporin-1"),
    (r"cephalexin|keflex", "cephalexin", "cephalosporin-1"),
    (r"cefuroxime", "cefuroxime", "cephalosporin-2"),
    (r"cefoxitin", "cefoxitin", "cephalosporin-2"),
    (r"cefotetan", "cefotetan", "cephalosporin-2"),
    (r"ceftriaxone|rocephin", "ceftriaxone", "cephalosporin-3"),
    (r"cefotaxime", "cefotaxime", "cephalosporin-3"),
    (r"ceftazidime(?!.*avi)|fortaz", "ceftazidime", "cephalosporin-3"),
    (r"cefpodoxime", "cefpodoxime", "cephalosporin-3"),
    (r"cefepime|maxipime", "cefepime", "cephalosporin-4"),
    (r"ceftaroline", "ceftaroline", "cephalosporin-5"),
    (r"meropenem|merrem", "meropenem", "carbapenem"),
    (r"imipenem|primaxin", "imipenem", "carbapenem"),
    (r"ertapenem|invanz", "ertapenem", "carbapenem"),
    (r"doripenem", "doripenem", "carbapenem"),
    (r"aztreonam", "aztreonam", "monobactam"),
    (r"ciprofloxacin|cipro\b", "ciprofloxacin", "fluoroquinolone"),
    (r"levofloxacin|levaquin", "levofloxacin", "fluoroquinolone"),
    (r"moxifloxacin|avelox", "moxifloxacin", "fluoroquinolone"),
    (r"ofloxacin", "ofloxacin", "fluoroquinolone"),
    (r"azithromycin|zithromax", "azithromycin", "macrolide"),
    (r"erythromycin", "erythromycin", "macrolide"),
    (r"clarithromycin", "clarithromycin", "macrolide"),
    (r"clindamycin|cleocin", "clindamycin", "lincosamide"),
    (r"vancomycin", "vancomycin", "glycopeptide"),
    (r"telavancin|dalbavancin|oritavancin", "lipoglycopeptide", "glycopeptide"),
    (r"daptomycin|cubicin", "daptomycin", "lipopeptide"),
    (r"linezolid|zyvox", "linezolid", "oxazolidinone"),
    (r"doxycycline", "doxycycline", "tetracycline"),
    (r"minocycline", "minocycline", "tetracycline"),
    (r"tetracycline", "tetracycline", "tetracycline"),
    (r"tigecycline|tygacil", "tigecycline", "glycylcycline"),
    (r"trimethoprim|sulfamethox|bactrim|septra|^tmp", "trimethoprim-sulfamethoxazole", "folate-inhibitor"),
    (r"nitrofurantoin|macrobid", "nitrofurantoin", "nitrofuran"),
    (r"metronidazole|flagyl", "metronidazole", "nitroimidazole"),
    (r"colistin|polymyxin", "polymyxin", "polymyxin"),
    (r"rifampin|rifampicin", "rifampin", "rifamycin"),
    (r"fosfomycin", "fosfomycin", "fosfomycin"),
    (r"chloramphenicol", "chloramphenicol", "phenicol"),
    (r"quinupristin", "quinupristin-dalfopristin", "streptogramin"),
]
DRUG_RE = [(re.compile(p, re.I), n, c) for p, n, c in DRUG_RULES]

TOPICAL = re.compile(
    r"\b(ophth|otic|ear|eye|cream|ointment|topical|lotion|irrigat|bladder|"
    r"inhal|nebuli[sz]|mouth\s*wash|lock\b|flush)\b", re.I)

CONS = re.compile(r"staphylococcus.*(coagulase negative|epidermidis|haemolyticus|"
                  r"hominis|capitis|warneri|lugdunensis|saprophyticus)", re.I)
COMMENSAL = re.compile(
    r"(coagulase negative staph|corynebacterium|bacillus(?! anthracis)|"
    r"propionibacterium|cutibacterium|micrococcus|viridans|lactobacillus|"
    r"diphtheroid|aerococcus|rothia)", re.I)
SCREEN = re.compile(r"(surveillance|screen|mrsa screen|vre screen|perirectal|nares)", re.I)
NO_GROWTH = re.compile(r"(no growth|no anaerobes|no mycobact|no fungus|^none$|"
                       r"not? (significant )?growth|cancell?ed|inadequate)", re.I)


def norm_org(x):
    if not isinstance(x, str):
        return None
    s = re.sub(r"\s+", " ", x.strip().lower())
    if not s or NO_GROWTH.search(s):
        return None
    s = re.sub(r"\b(sp+\.?|species|spp\.?)\b", "species", s)
    s = re.sub(r"[^a-z0-9 \-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def map_drug(x):
    if not isinstance(x, str):
        return None, None
    s = x.strip().lower()
    if not s or TOPICAL.search(s):
        return None, None
    for rx, name, cls in DRUG_RE:
        if rx.search(s):
            return name, cls
    return None, None


def norm_site(x):
    if not isinstance(x, str):
        return "other"
    s = x.strip().lower()
    for key, out in (("blood", "blood"), ("urine", "urine"), ("sputum", "respiratory"),
                     ("respir", "respiratory"), ("bronch", "respiratory"),
                     ("tracheal", "respiratory"), ("wound", "wound"),
                     ("tissue", "wound"), ("csf", "csf"), ("cerebro", "csf")):
        if key in s:
            return out
    return "other"


# --------------------------------------------------------------------------
# loaders
# --------------------------------------------------------------------------

def read_cols(name, cols):
    """Read a gzipped eICU csv, keeping only the columns that exist."""
    path = os.path.join(IN_DIR, name)
    if not os.path.exists(path):
        raise SystemExit("missing file: " + path)
    head = pd.read_csv(path, nrows=0, compression="gzip")
    keep = [c for c in cols if c in head.columns]
    missing = [c for c in cols if c not in head.columns]
    if missing:
        print("  %s: columns not present, ignored: %s" % (name, ", ".join(missing)))
    return pd.read_csv(path, usecols=keep, compression="gzip", low_memory=False)


def read_drug_table(name, cols, name_col="drugname", chunk=250000):
    """Stream a large table in chunks and keep only rows whose drug maps to an
    antibiotic, so the full table never sits in memory."""
    path = os.path.join(IN_DIR, name)
    if not os.path.exists(path):
        raise SystemExit("missing file: " + path)
    head = pd.read_csv(path, nrows=0, compression="gzip")
    keep = [c for c in cols if c in head.columns]
    cache = {}
    frames = []
    seen = 0
    for part in pd.read_csv(path, usecols=keep, compression="gzip",
                            chunksize=chunk, dtype={name_col: "object"}):
        seen += len(part)
        names = part[name_col]
        for v in names.dropna().unique():
            if v not in cache:
                cache[v] = map_drug(v)
        part["drug"] = names.map(lambda v: cache.get(v, (None, None))[0])
        part["drug_class"] = names.map(lambda v: cache.get(v, (None, None))[1])
        part = part[part["drug"].notna()]
        if len(part):
            frames.append(part)
        print("  %s: %d rows scanned" % (name, seen), end="\r")
    print()
    if not frames:
        return pd.DataFrame(columns=keep + ["drug", "drug_class"]), seen
    return pd.concat(frames, ignore_index=True), seen


def read_lab():
    frames = []
    for i in range(20):
        p = os.path.join(IN_DIR, "lab_%02d.csv.gz" % i)
        if os.path.exists(p):
            frames.append(pd.read_csv(
                p, usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"],
                compression="gzip", low_memory=False))
    if not frames:
        return pd.DataFrame(columns=["patientunitstayid", "labresultoffset", "labname", "labresult"])
    return pd.concat(frames, ignore_index=True)


def parse_age(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    if s.startswith(">"):
        return 90.0
    try:
        return float(s)
    except ValueError:
        return np.nan


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------

def build():
    log = {}
    print("loading patient")
    pat = read_cols("patient.csv.gz", [
        "patientunitstayid", "patienthealthsystemstayid", "uniquepid", "gender", "age",
        "ethnicity", "hospitalid", "unittype", "unitadmitsource", "unitvisitnumber",
        "hospitaladmitoffset", "unitdischargeoffset", "hospitaldischargeoffset",
        "hospitaldischargestatus", "apacheadmissiondx"])
    pat["age_num"] = pat["age"].map(parse_age)
    log["unit_stays"] = int(len(pat))
    log["patients"] = int(pat["uniquepid"].nunique())
    log["hospitals"] = int(pat["hospitalid"].nunique())

    print("loading microlab")
    mic = read_cols("microlab.csv.gz", [
        "patientunitstayid", "culturetakenoffset", "culturesite", "organism",
        "antibiotic", "sensitivitylevel"])
    log["microlab_rows_raw"] = int(len(mic))
    log["stays_with_any_microlab"] = int(mic["patientunitstayid"].nunique())

    mic = mic.merge(pat[["patientunitstayid", "uniquepid", "patienthealthsystemstayid",
                         "hospitaladmitoffset", "unittype", "age_num", "gender",
                         "hospitalid"]],
                    on="patientunitstayid", how="inner")
    mic["org"] = mic["organism"].map(norm_org)
    mic = mic[mic["org"].notna()]
    log["microlab_rows_with_organism"] = int(len(mic))

    mic["is_screen"] = mic["culturesite"].fillna("").str.contains(SCREEN)
    mic["site"] = mic["culturesite"].map(norm_site)
    mic[["drug", "drug_class"]] = mic["antibiotic"].apply(
        lambda v: pd.Series(map_drug(v)))
    mic = mic[mic["drug"].notna()]
    log["microlab_rows_with_mapped_drug"] = int(len(mic))

    sens = mic["sensitivitylevel"].fillna("").str.strip().str.lower()
    mic["interp"] = np.where(sens.str.startswith("resistant"), "R",
                     np.where(sens.str.startswith("sensitive"), "S",
                      np.where(sens.str.startswith("intermediate"), "I", None)))
    mic = mic[mic["interp"].notna()]
    log["microlab_rows_with_interpretation"] = int(len(mic))

    mic = mic.reset_index(drop=True)
    for k in ("microlab_rows_raw", "stays_with_any_microlab", "microlab_rows_with_organism",
              "microlab_rows_with_mapped_drug", "microlab_rows_with_interpretation"):
        print("  %-36s %d" % (k, log[k]))

    # hospital-relative minute of the culture
    mic["t_cult"] = mic["culturetakenoffset"] - mic["hospitaladmitoffset"]

    print("loading medication")
    med, n_med = read_drug_table("medication.csv.gz", [
        "patientunitstayid", "drugstartoffset", "drugstopoffset", "drugname",
        "drugordercancelled", "routeadmin"])
    log["medication_rows_scanned"] = int(n_med)
    med = med[med["drugordercancelled"].fillna("No").astype(str).str.strip().str.lower() == "no"]
    route = med["routeadmin"].fillna("").astype(str)
    med = med[~route.str.contains(TOPICAL)]
    med = med.merge(pat[["patientunitstayid", "uniquepid", "patienthealthsystemstayid", "hospitaladmitoffset"]],
                    on="patientunitstayid", how="inner")
    med["t_exp"] = med["drugstartoffset"] - med["hospitaladmitoffset"]
    log["exposure_rows_medication"] = int(len(med))

    print("loading infusiondrug")
    inf, n_inf = read_drug_table("infusiondrug.csv.gz",
                                 ["patientunitstayid", "infusionoffset", "drugname"])
    log["infusion_rows_scanned"] = int(n_inf)
    inf = inf.merge(pat[["patientunitstayid", "uniquepid", "patienthealthsystemstayid", "hospitaladmitoffset"]],
                    on="patientunitstayid", how="inner")
    inf["t_exp"] = inf["infusionoffset"] - inf["hospitaladmitoffset"]
    log["exposure_rows_infusion"] = int(len(inf))

    exp = pd.concat([
        med[["uniquepid", "patienthealthsystemstayid", "patientunitstayid", "drug", "drug_class", "t_exp"]],
        inf[["uniquepid", "patienthealthsystemstayid", "patientunitstayid", "drug", "drug_class", "t_exp"]],
    ], ignore_index=True).drop_duplicates()
    log["exposure_edges"] = int(len(exp))
    log["distinct_drugs_exposure"] = int(exp["drug"].nunique())

    return pat, mic, exp, log


def commensal_keep(mic):
    """NHSN-style rule: a commensal counts only with >=2 blood cultures on
    separate draws within the same hospital stay."""
    mic = mic.reset_index(drop=True)
    com0 = (mic["org"].str.contains(COMMENSAL) | mic["org"].str.contains(CONS)).fillna(False)
    draws = (mic[com0 & mic["site"].eq("blood")]
             .groupby(["patienthealthsystemstayid", "org"])["t_cult"]
             .nunique().rename("n_draws").reset_index())
    mic = mic.merge(draws, on=["patienthealthsystemstayid", "org"], how="left")
    mic = mic.reset_index(drop=True)
    mic["n_draws"] = mic["n_draws"].fillna(0)
    is_com = (mic["org"].str.contains(COMMENSAL) | mic["org"].str.contains(CONS)).fillna(False)
    blood = mic["site"].eq("blood")
    keep = (~is_com) | (blood & (mic["n_draws"] >= 2))
    return mic[keep].drop(columns=["n_draws"]).reset_index(drop=True), int((~keep).sum())


def first_isolate(mic):
    """CLSI M39 first-isolate rule at admission level: the earliest culture of
    each organism within each hospital stay. Offsets of different hospital stays
    are not on a common clock in eICU-CRD, so the rule is applied per stay."""
    key = ["patienthealthsystemstayid", "org"]
    mic = mic.sort_values(key + ["t_cult"])
    earliest = mic.groupby(key)["t_cult"].transform("min")
    keyed = mic[mic["t_cult"] == earliest]
    return keyed, int(len(mic) - len(keyed))


# --------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------

CLASSES = sorted({c for _, _, c in DRUG_RULES})


def exposure_features(inst, exp, windows=(2, 7, 30, 90)):
    """Prior antibiotic exposure strictly before the culture, by class and window."""
    e = exp[["patienthealthsystemstayid", "drug_class", "t_exp"]].copy()
    out = inst[["row_id", "patienthealthsystemstayid", "t_cult"]].merge(
        e, on="patienthealthsystemstayid", how="left")
    out["gap_d"] = (out["t_cult"] - out["t_exp"]) / (24.0 * 60.0)
    out = out[(out["gap_d"] > 0)]
    frames = []
    for w in windows:
        sub = out[out["gap_d"] <= w]
        piv = (sub.pivot_table(index="row_id", columns="drug_class",
                               values="t_exp", aggfunc="count")
               .reindex(columns=CLASSES, fill_value=0))
        piv.columns = ["exp_%s_%dd" % (c, w) for c in piv.columns]
        frames.append(piv)
    feat = pd.concat(frames, axis=1) if frames else pd.DataFrame(index=inst["row_id"])
    feat = feat.reindex(inst["row_id"]).fillna(0.0)
    feat["exp_any_90d"] = feat[[c for c in feat.columns if c.endswith("_90d")]].sum(axis=1)
    return feat.reset_index(drop=True)


def same_drug_exposure(inst, exp, window_days=90):
    e = exp[["patienthealthsystemstayid", "drug", "t_exp"]].copy()
    out = inst[["row_id", "patienthealthsystemstayid", "drug", "t_cult"]].merge(
        e, on=["patienthealthsystemstayid", "drug"], how="left")
    out["gap_d"] = (out["t_cult"] - out["t_exp"]) / (24.0 * 60.0)
    hit = out[(out["gap_d"] > 0) & (out["gap_d"] <= window_days)]
    n = hit.groupby("row_id").size().rename("exp_same_drug_90d")
    return inst[["row_id"]].merge(n, on="row_id", how="left").fillna(0.0)["exp_same_drug_90d"]


def prior_resistance(inst):
    """Did this hospital stay have a resistant result for this drug at a strictly
    earlier culture time?"""
    r = inst[inst["y"] == 1].groupby(["patienthealthsystemstayid", "drug"])["t_cult"].min()
    first_r = inst.set_index(["patienthealthsystemstayid", "drug"]).index.map(r).to_numpy(dtype=float)
    return pd.Series((first_r < inst["t_cult"].to_numpy(dtype=float)).astype(float), index=inst.index)


def out_of_fold_prior(inst, folds, key, m=PRIOR_M):
    """Patient-grouped target encoding - no leakage across folds."""
    col = np.full(len(inst), np.nan)
    gmean = inst["y"].mean()
    for tr, te in folds:
        sub = inst.iloc[tr]
        agg = sub.groupby(key)["y"].agg(["sum", "count"])
        enc = (agg["sum"] + m * gmean) / (agg["count"] + m)
        col[te] = inst.iloc[te].set_index(key).index.map(enc).to_numpy(dtype=float)
    return pd.Series(col, index=inst.index).fillna(gmean)


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------

def auroc(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(p).rank().to_numpy()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def auprc(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    order = np.argsort(-p)
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) > 0)
    tot = y.sum()
    if tot == 0:
        return np.nan
    rec = tp / tot
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def calib(y, p):
    from sklearn.linear_model import LogisticRegression
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    lo = np.log(p / (1 - p)).reshape(-1, 1)
    m = LogisticRegression(solver="lbfgs").fit(lo, np.asarray(y))
    return float(m.intercept_[0]), float(m.coef_[0][0])


def boot_ci(y, pa, pb, groups, n=N_BOOT, seed=SEED):
    """Patient-cluster bootstrap of the AUROC difference pa - pb."""
    rng = np.random.default_rng(seed)
    uniq = pd.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    diffs = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx[g] for g in pick])
        ya = y[sel]
        if ya.sum() == 0 or ya.sum() == len(ya):
            continue
        diffs.append(auroc(ya, pa[sel]) - auroc(ya, pb[sel]))
    if not diffs:
        return (np.nan, np.nan, np.nan)
    d = np.asarray(diffs)
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


MODELS = {
    "M1_marginal_prior": ["prior_org_drug"],
    "M2_demographics_site": ["age_num", "female", "site_blood", "site_urine",
                             "site_respiratory", "site_wound", "prior_org_drug"],
    "M3_exposure": None,          # demographics + all exposure windows
    "M4_exposure_plus_history": None,
    "M5_full": None,
}


def fit_predict(Xtr, ytr, Xte, kind="gbm"):
    if kind == "lr":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000, C=1.0))
        m.fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1]
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06,
        min_samples_leaf=max(200, len(ytr) // 400),
        l2_regularization=1.0, random_state=SEED)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(GRAPH_DIR, exist_ok=True)

    pat, mic, exp, log = build()

    mic, n_com = commensal_keep(mic)
    log["rows_dropped_commensal_rule"] = n_com

    non_screen = mic[~mic["is_screen"]]
    log["rows_screening_excluded"] = int(mic["is_screen"].sum())

    keyed, n_fi = first_isolate(non_screen)
    log["rows_dropped_first_isolate_rule"] = n_fi
    log["first_isolate_removed_pct"] = round(
        100.0 * n_fi / max(1, len(non_screen)), 1)

    inst = keyed.copy().reset_index(drop=True)
    inst["row_id"] = np.arange(len(inst))
    log["intermediate_results"] = int((inst["interp"] == "I").sum())
    log["resistant_pct_if_intermediate_counted_resistant"] = round(
        100.0 * inst["interp"].isin(["R", "I"]).mean(), 1)
    if INTERMEDIATE_NS:
        inst["y"] = inst["interp"].isin(["R", "I"]).astype(int)
    else:
        inst = inst[inst["interp"] != "I"].reset_index(drop=True)
        inst["row_id"] = np.arange(len(inst))
        inst["y"] = (inst["interp"] == "R").astype(int)
    inst["female"] = (inst["gender"].fillna("").str.strip().str.lower()
                      .eq("female")).astype(int)
    for s in ("blood", "urine", "respiratory", "wound"):
        inst["site_" + s] = inst["site"].eq(s).astype(int)

    log["instances"] = int(len(inst))
    for k in ("rows_dropped_commensal_rule", "rows_screening_excluded",
              "rows_dropped_first_isolate_rule", "instances"):
        print("  %-36s %d" % (k, log[k]))
    if len(inst) < 200 or inst["uniquepid"].nunique() < 50:
        with open(os.path.join(OUT_DIR, "results_eicu_attrition_only.json"), "w") as h:
            json.dump({"dataset": "eICU-CRD v2.0", "cohort": log}, h, indent=2)
        raise SystemExit("Too few instances to model (%d). The counts above show which "
                         "step removed the rows; send them back." % len(inst))
    log["index_cultures"] = int(inst.groupby(
        ["patienthealthsystemstayid", "t_cult"]).ngroups)
    log["instance_patients"] = int(inst["uniquepid"].nunique())
    log["instance_unit_stays"] = int(inst["patientunitstayid"].nunique())
    log["resistant_pct"] = round(100.0 * inst["y"].mean(), 1)
    log["distinct_organisms"] = int(inst["org"].nunique())
    log["distinct_drugs_tested"] = int(inst["drug"].nunique())

    print("building features")
    featx = exposure_features(inst, exp)
    inst = pd.concat([inst, featx], axis=1)
    inst["exp_same_drug_90d"] = same_drug_exposure(inst, exp)
    inst["prior_res_same_drug"] = prior_resistance(inst)

    # patient-grouped folds
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=N_FOLDS)
    folds = list(gkf.split(inst, inst["y"], groups=inst["uniquepid"]))

    inst["org_drug"] = inst["org"] + "|" + inst["drug"]
    inst["prior_org_drug"] = out_of_fold_prior(inst, folds, "org_drug")

    exp_cols = [c for c in inst.columns if c.startswith("exp_")]
    demo = ["age_num", "female", "site_blood", "site_urine",
            "site_respiratory", "site_wound"]
    MODELS["M3_exposure"] = demo + exp_cols + ["prior_org_drug"]
    MODELS["M4_exposure_plus_history"] = (demo + exp_cols +
                                          ["prior_res_same_drug", "prior_org_drug"])
    MODELS["M5_full"] = (demo + exp_cols +
                         ["prior_res_same_drug", "exp_same_drug_90d", "prior_org_drug"])

    results = {}
    preds = {}
    y = inst["y"].to_numpy()
    groups = inst["uniquepid"].to_numpy()

    for name, cols in MODELS.items():
        p = np.zeros(len(inst))
        X = inst[cols].to_numpy(dtype=float)
        for tr, te in folds:
            p[te] = fit_predict(X[tr], y[tr], X[te])
        preds[name] = p
        ic, sl = calib(y, p)
        results[name] = {
            "n_features": len(cols),
            "auroc": round(float(auroc(y, p)), 3),
            "auprc": round(float(auprc(y, p)), 3),
            "brier": round(brier(y, p), 4),
            "calibration_intercept": round(ic, 3),
            "calibration_slope": round(sl, 3),
        }
        print("  %-28s AUROC %.3f  AUPRC %.3f" % (name, results[name]["auroc"],
                                                  results[name]["auprc"]))

    PAIRS = [("M4_exposure_plus_history", "M2_demographics_site"),
             ("M3_exposure", "M2_demographics_site"),
             ("M5_full", "M4_exposure_plus_history")]
    comparisons = {}
    for a, b in PAIRS:
        m, lo, hi = boot_ci(y, preds[a], preds[b], groups)
        comparisons["%s_minus_%s" % (a, b)] = {
            "delta_auroc": round(m, 4),
            "ci95_low": round(lo, 4),
            "ci95_high": round(hi, 4),
        }
        print("  %s - %s = %+.4f (%.4f, %.4f)" % (a, b, m, lo, hi))

    # organism and drug tables, cells below MIN_CELL suppressed
    def safe_table(df, key):
        g = df.groupby(key)["y"].agg(["count", "mean"])
        g = g[g["count"] >= MIN_CELL]
        return {str(k): {"n": int(r["count"]), "resistant_pct": round(100 * r["mean"], 1)}
                for k, r in g.iterrows()}

    def pair_table(df):
        g = df.groupby(["org", "drug"])["y"].agg(["count", "sum"])
        g = g[g["count"] >= MIN_CELL].sort_values("count", ascending=False)
        return [{"organism": o, "drug": d, "n": int(r["count"]), "resistant_n": int(r["sum"]),
                 "resistant_pct": round(100.0 * r["sum"] / r["count"], 1)}
                for (o, d), r in g.iterrows()]

    out = {
        "dataset": "eICU-CRD v2.0",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED,
        "learner": LEARNER,
        "intermediate_counted_resistant": INTERMEDIATE_NS,
        "cohort": log,
        "models": results,
        "comparisons": comparisons,
        "top_organisms": dict(list(sorted(
            safe_table(inst, "org").items(),
            key=lambda kv: -kv[1]["n"])[:25])),
        "by_drug_class": safe_table(inst, "drug_class"),
        "by_organism_drug": pair_table(inst),
        "by_unit_type": safe_table(inst, "unittype"),
        "by_site": safe_table(inst, "site"),
        "min_cell_suppressed_below": MIN_CELL,
        "runtime_s": round(time.time() - t0, 1),
        "deviations": [
            "eICU-CRD stores relative offsets in minutes; all times are hospital-relative "
            "minutes (offset - hospitaladmitoffset), not wall-clock timestamps.",
            "microLab carries no result or report time, so the result-visible time rho and "
            "the report-delay analysis reported for MIMIC-IV are not computable here.",
            "No EMAR equivalent exists. Exposure edges come from medication rows with "
            "drugordercancelled = No, plus infusionDrug. The order-to-administration gap "
            "is therefore not measurable and the 8.2% never-administered figure has no "
            "eICU counterpart.",
            "Intermediate results are excluded, as in the MIMIC-IV primary configuration; "
            "the resistant share with intermediate counted as resistant is in the cohort block.",
            "First-isolate rule applied per organism per hospital stay "
            "(patienthealthsystemstayid), the admission-level rule of the MIMIC-IV primary "
            "configuration. Exposure and prior-result features use the same hospital stay "
            "only, because offsets of different stays share no common clock.",
            "All five models are gradient-boosting classifiers (HistGradientBoostingClassifier) "
            "evaluated out of fold with folds grouped on uniquepid.",
            "Commensal rule requires two separate blood draws within the same "
            "patienthealthsystemstayid.",
            "Patient identity is uniquepid; the same patient may appear at several "
            "hospitalid values, and folds are grouped on uniquepid.",
            "lab was pulled for 20 analytes only; no laboratory feature enters the models "
            "in this run.",
        ],
    }

    path = os.path.join(OUT_DIR, "results_eicu.json")
    with open(path, "w") as h:
        json.dump(out, h, indent=2)

    # patient-level artefacts stay local
    inst.to_parquet(os.path.join(GRAPH_DIR, "instances.parquet"), index=False)
    exp.to_parquet(os.path.join(GRAPH_DIR, "exposures.parquet"), index=False)

    print("\nwrote %s" % path)
    print("patient-level files in %s (do not share)" % GRAPH_DIR)
    print("instances %d  patients %d  resistant %.1f%%  in %.0f s" % (
        log["instances"], log["instance_patients"], log["resistant_pct"],
        time.time() - t0))


main()
