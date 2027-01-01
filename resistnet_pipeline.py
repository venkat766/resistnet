import argparse
import json
import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

EPOCH = pd.Timestamp("2000-01-01")
H1 = pd.Timedelta(hours=1)
SEED = 20261216
MIN_CELL = 10
CHUNK = 2_000_000

VITALS = {
    220045: "hr",
    220050: "sbp", 220179: "sbp",
    220052: "mbp", 220181: "mbp",
    220210: "rr", 224690: "rr",
    223761: "temp_f", 223762: "temp",
    220277: "spo2",
}
VITAL_RANGE = {"hr": (20, 250), "sbp": (40, 300), "mbp": (20, 250), "rr": (4, 70), "temp": (30, 43), "spo2": (50, 100)}
VITAL_NAMES = ["hr", "sbp", "mbp", "rr", "temp", "spo2"]

DRUG_RULES = [
    (r"piperacillin.{0,3}tazo|pip.{0,2}tazo|zosyn", "piperacillin-tazobactam", "penicillin_bli"),
    (r"ampicillin.{0,3}sulbactam|unasyn", "ampicillin-sulbactam", "penicillin_bli"),
    (r"amoxicillin.{0,3}clav|augmentin", "amoxicillin-clavulanate", "penicillin_bli"),
    (r"ticarcillin", "ticarcillin-clavulanate", "penicillin_bli"),
    (r"ceftazidime.{0,3}avibactam|avycaz", "ceftazidime-avibactam", "cephalosporin_bli"),
    (r"ceftolozane|zerbaxa", "ceftolozane-tazobactam", "cephalosporin_bli"),
    (r"trimethoprim.{0,3}sulfa|sulfameth|bactrim|septra|co-?trimoxazole|tmp.{0,2}smx", "trimethoprim-sulfamethoxazole", "folate_inhibitor"),
    (r"quinupristin|synercid", "quinupristin-dalfopristin", "streptogramin"),
    (r"imipenem|primaxin", "imipenem", "carbapenem"),
    (r"meropenem", "meropenem", "carbapenem"),
    (r"ertapenem", "ertapenem", "carbapenem"),
    (r"doripenem", "doripenem", "carbapenem"),
    (r"piperacillin", "piperacillin", "penicillin"),
    (r"ampicillin", "ampicillin", "penicillin"),
    (r"amoxicillin", "amoxicillin", "penicillin"),
    (r"oxacillin", "oxacillin", "antistaph_penicillin"),
    (r"nafcillin", "nafcillin", "antistaph_penicillin"),
    (r"dicloxacillin", "dicloxacillin", "antistaph_penicillin"),
    (r"penicillin", "penicillin", "penicillin"),
    (r"cefazolin", "cefazolin", "cephalosporin_1g"),
    (r"cephalexin|cefalexin", "cephalexin", "cephalosporin_1g"),
    (r"cefadroxil", "cefadroxil", "cephalosporin_1g"),
    (r"cefuroxime", "cefuroxime", "cephalosporin_2g"),
    (r"cefoxitin", "cefoxitin", "cephalosporin_2g"),
    (r"cefotetan", "cefotetan", "cephalosporin_2g"),
    (r"ceftriaxone", "ceftriaxone", "cephalosporin_3g"),
    (r"ceftazidime", "ceftazidime", "cephalosporin_3g"),
    (r"cefotaxime", "cefotaxime", "cephalosporin_3g"),
    (r"cefpodoxime", "cefpodoxime", "cephalosporin_3g"),
    (r"cefdinir", "cefdinir", "cephalosporin_3g"),
    (r"cefixime", "cefixime", "cephalosporin_3g"),
    (r"cefepime", "cefepime", "cephalosporin_4g"),
    (r"ceftaroline", "ceftaroline", "cephalosporin_5g"),
    (r"aztreonam", "aztreonam", "monobactam"),
    (r"ciprofloxacin", "ciprofloxacin", "fluoroquinolone"),
    (r"levofloxacin", "levofloxacin", "fluoroquinolone"),
    (r"moxifloxacin", "moxifloxacin", "fluoroquinolone"),
    (r"ofloxacin", "ofloxacin", "fluoroquinolone"),
    (r"norfloxacin", "norfloxacin", "fluoroquinolone"),
    (r"gentamicin", "gentamicin", "aminoglycoside"),
    (r"tobramycin", "tobramycin", "aminoglycoside"),
    (r"amikacin", "amikacin", "aminoglycoside"),
    (r"streptomycin", "streptomycin", "aminoglycoside"),
    (r"vancomycin", "vancomycin", "glycopeptide"),
    (r"telavancin", "telavancin", "glycopeptide"),
    (r"dalbavancin", "dalbavancin", "glycopeptide"),
    (r"oritavancin", "oritavancin", "glycopeptide"),
    (r"linezolid", "linezolid", "oxazolidinone"),
    (r"tedizolid", "tedizolid", "oxazolidinone"),
    (r"daptomycin", "daptomycin", "lipopeptide"),
    (r"erythromycin", "erythromycin", "macrolide"),
    (r"azithromycin", "azithromycin", "macrolide"),
    (r"clarithromycin", "clarithromycin", "macrolide"),
    (r"clindamycin", "clindamycin", "lincosamide"),
    (r"tigecycline", "tigecycline", "tetracycline"),
    (r"doxycycline", "doxycycline", "tetracycline"),
    (r"minocycline", "minocycline", "tetracycline"),
    (r"tetracycline", "tetracycline", "tetracycline"),
    (r"metronidazole", "metronidazole", "nitroimidazole"),
    (r"nitrofurantoin", "nitrofurantoin", "nitrofuran"),
    (r"rifampin|rifampicin", "rifampin", "rifamycin"),
    (r"colistin|colistimethate|polymyxin b", "colistin-polymyxin", "polymyxin"),
    (r"chloramphenicol", "chloramphenicol", "phenicol"),
    (r"fosfomycin", "fosfomycin", "phosphonic"),
]
DRUG_RULES = [(re.compile(p, re.I), d, c) for p, d, c in DRUG_RULES]
TOPICAL = re.compile(r"ophth|otic|ointment|\boint\b|cream|topical|\beye\b|\bear\b|\bgel\b|lotion|irrig|flush|\block\b|desensit|shampoo|vaginal|enema|bead", re.I)
GIVEN = re.compile(r"administered|applied|started|restarted", re.I)
NOT_GIVEN = re.compile(r"not\s+(given|applied|started|administered)|^not\b", re.I)

CONS = re.compile(r"COAG(ULASE)?[ ,-]*NEG|STAPH\w*[ .]+(EPIDERMIDIS|HOMINIS|HAEMOLYTICUS|CAPITIS|WARNERI|SIMULANS|COHNII|AURICULARIS|SCHLEIFERI|LUGDUNENSIS|SAPROPHYTICUS|CAPRAE|PETTENKOFERI|SACCHAROLYTICUS)")
COMMENSAL = re.compile(r"CORYNEBACTERIUM|DIPHTHEROID|\bBACILLUS|MICROCOCCUS|PROPIONIBACTERIUM|CUTIBACTERIUM|VIRIDANS|AEROCOCCUS|RHODOCOCCUS")
COMMENSAL_EXCEPT = re.compile(r"DIPHTHERIAE|ANTHRACIS")
CATCHALL = re.compile(r"^GRAM[ -](NEGATIVE|POSITIVE|VARIABLE)|^MIXED|^OTHER$|^UNKNOWN|NOT (FURTHER )?IDENTIFIED|^YEAST$|^BACTERIA|FLORA|^CANCELLED|^NO GROWTH|PRESUMPTIVELY NOT|^ANAEROBE|^MOLD|^FUNGUS|^ORGANISM|UNIDENTIFIED")
SCREEN = re.compile(r"SCREEN|R/O VANCOMYCIN|SURVEILLANCE|\bVRE\b|CRE SWAB", re.I)

CONFIGS = {
    "main": {},
    "S1_orders_as_exposure": {"exposure": "rx"},
    "S2_intermediate_nonsusceptible": {"intermediate_ns": True},
    "S3_all_isolates": {"first_isolate": "all"},
    "S4_first_isolate_365d": {"first_isolate": "365d"},
    "S5_commensal_plus_clinical": {"commensal": "nhsn_clinical"},
    "S6_all_cons_kept": {"commensal": "keep_cons"},
    "S7_all_cons_removed": {"commensal": "remove_cons"},
    "S8_icu_only_window": {"window": "icu"},
    "S9_fixed_72h_report": {"rho": "fixed72"},
    "S10_history_365d": {"window": "365d"},
}
DEFAULT_CFG = {"exposure": "emar", "intermediate_ns": False, "first_isolate": "admission", "commensal": "nhsn", "window": "admission", "rho": "storetime"}

LOG = []


def log(msg):
    line = "[{}] {}".format(time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    LOG.append(line)


def hrs(s):
    return (s - EPOCH) / H1


def to_dt(s):
    return pd.to_datetime(s, errors="coerce").astype("datetime64[ns]")


def fix_dt(df):
    for c in df.columns:
        if str(df[c].dtype).startswith("datetime64"):
            df[c] = df[c].astype("datetime64[ns]")
    return df


def map_drug(name):
    if not isinstance(name, str):
        return (None, None)
    for rx, drug, cls in DRUG_RULES:
        if rx.search(name):
            return (drug, cls)
    return (None, None)


def norm_org(name):
    s = re.sub(r"\s+", " ", str(name).upper().strip())
    if re.search(r"STAPH\w*[ .]+AUREUS", s):
        return "STAPHYLOCOCCUS AUREUS"
    if re.search(r"ESCHERICHIA COLI|^E\.? ?COLI", s):
        return "ESCHERICHIA COLI"
    if CONS.search(s):
        m = re.search(r"(EPIDERMIDIS|HOMINIS|HAEMOLYTICUS|CAPITIS|WARNERI|SIMULANS|COHNII|AURICULARIS|SCHLEIFERI|LUGDUNENSIS|SAPROPHYTICUS|CAPRAE|PETTENKOFERI|SACCHAROLYTICUS)", s)
        return "STAPHYLOCOCCUS " + m.group(1) if m else "STAPHYLOCOCCUS, COAGULASE NEGATIVE"
    return s


def path_of(data, module, table):
    return os.path.join(data, module, table + ".csv.gz")


def cached(cache_dir, name, builder):
    p = os.path.join(cache_dir, name + ".parquet")
    if os.path.exists(p):
        log("cache hit: " + name)
        return fix_dt(pd.read_parquet(p))
    df = builder()
    df.to_parquet(p, index=False)
    return fix_dt(df)


def assign_hadm(df, tcol, adm):
    df = df.copy()
    df["hadm_id"] = pd.to_numeric(df["hadm_id"], errors="coerce")
    have = df[df["hadm_id"].notna()]
    miss = df[df["hadm_id"].isna()].drop(columns=["hadm_id"])
    n_assigned = 0
    if len(miss):
        miss = miss.reset_index(drop=True)
        miss["_row"] = np.arange(len(miss))
        m = miss.merge(adm[["subject_id", "hadm_id", "a_h", "dischtime"]], on="subject_id", how="left")
        ok = m[(m[tcol] >= m["a_h"]) & (m[tcol] <= m["dischtime"])].drop_duplicates("_row")
        n_assigned = len(ok)
        miss = miss.merge(ok[["_row", "hadm_id"]], on="_row", how="left").drop(columns=["_row"])
        df = pd.concat([have, miss], ignore_index=True)
    return df, n_assigned


def load_core(data):
    adm = pd.read_csv(path_of(data, "hosp", "admissions"), usecols=["subject_id", "hadm_id", "admittime", "dischtime", "edregtime"])
    for c in ["admittime", "dischtime", "edregtime"]:
        adm[c] = to_dt(adm[c])
    adm["a_h"] = adm[["admittime", "edregtime"]].min(axis=1)
    pat = pd.read_csv(path_of(data, "hosp", "patients"), usecols=["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group"])
    icu = pd.read_csv(path_of(data, "icu", "icustays"), usecols=["subject_id", "hadm_id", "stay_id", "intime", "outtime", "los"])
    icu["intime"] = to_dt(icu["intime"])
    icu["outtime"] = to_dt(icu["outtime"])
    icu = icu.sort_values(["subject_id", "intime"]).reset_index(drop=True)
    icu["icu_seq"] = icu.groupby("subject_id").cumcount() + 1
    return adm, pat, icu


def load_micro(data, adm, counters):
    cols = ["subject_id", "hadm_id", "micro_specimen_id", "charttime", "spec_type_desc", "storetime", "org_name", "isolate_num", "ab_name", "interpretation"]
    mic = pd.read_csv(path_of(data, "hosp", "microbiologyevents"), usecols=cols, low_memory=False)
    mic["charttime"] = to_dt(mic["charttime"])
    mic["storetime"] = to_dt(mic["storetime"])
    counters["micro_rows_total"] = int(len(mic))
    counters["micro_specimens_total"] = int(mic["micro_specimen_id"].nunique())
    has_org = mic["org_name"].notna()
    counters["micro_specimens_no_organism_noninformative"] = int(mic["micro_specimen_id"].nunique() - mic.loc[has_org, "micro_specimen_id"].nunique())
    mic = mic[has_org]
    no_time = mic["charttime"].isna()
    counters["micro_organism_rows_no_collection_time_excluded"] = int(no_time.sum())
    counters["micro_specimens_no_collection_time_excluded"] = int(mic.loc[no_time, "micro_specimen_id"].nunique())
    mic = mic[~no_time]
    counters["micro_rows_missing_hadm"] = int(pd.to_numeric(mic["hadm_id"], errors="coerce").isna().sum())
    mic, n_assigned = assign_hadm(mic, "charttime", adm)
    counters["micro_rows_hadm_assigned_by_time"] = int(n_assigned)
    mic["spec"] = mic["spec_type_desc"].fillna("UNKNOWN").astype(str).str.upper().str.strip()
    names = pd.Series(mic["org_name"].astype(str).unique())
    omap = dict(zip(names, names.map(norm_org)))
    mic["species"] = mic["org_name"].astype(str).map(omap)
    sp = pd.Series(mic["species"].unique())
    is_cons = dict(zip(sp, sp.map(lambda s: bool(CONS.search(s)))))
    is_comm = dict(zip(sp, sp.map(lambda s: bool(CONS.search(s)) or (bool(COMMENSAL.search(s)) and not COMMENSAL_EXCEPT.search(s)))))
    is_catch = dict(zip(sp, sp.map(lambda s: bool(CATCHALL.search(s)))))
    mic["is_cons"] = mic["species"].map(is_cons)
    mic["is_commensal"] = mic["species"].map(is_comm)
    catch = mic["species"].map(is_catch)
    counters["micro_rows_catchall_organism_excluded"] = int(catch.sum())
    counters["micro_isolates_catchall_organism_excluded"] = int(mic.loc[catch, ["micro_specimen_id", "species"]].drop_duplicates().shape[0])
    mic = mic[~catch]
    mic["is_screen"] = mic["spec"].str.contains(SCREEN)
    mic["is_blood"] = mic["spec"].str.contains("BLOOD CULTURE")
    mic["is_tip"] = mic["spec"].str.contains("CATHETER TIP")
    mic["is_urine"] = mic["spec"].str.contains("URINE")
    mic["store_missing"] = mic["storetime"].isna()
    return mic.reset_index(drop=True)


def reduce_emar(data, subjects):
    ab_cache = {}
    keep, hadm_any = [], set()
    n = 0
    usecols = ["subject_id", "hadm_id", "charttime", "medication", "event_txt"]
    for ch in pd.read_csv(path_of(data, "hosp", "emar"), usecols=usecols, chunksize=CHUNK, low_memory=False):
        n += len(ch)
        h = pd.to_numeric(ch["hadm_id"], errors="coerce").dropna().unique()
        hadm_any.update(h.astype("int64").tolist())
        ch = ch[ch["subject_id"].isin(subjects) & ch["medication"].notna()]
        for name in ch["medication"].unique():
            if name not in ab_cache:
                ab_cache[name] = map_drug(name) + (bool(TOPICAL.search(str(name))),)
        ch = ch[ch["medication"].map(lambda x: ab_cache[x][0] is not None)]
        keep.append(ch)
        print("  emar rows read: {:,}".format(n), end="\r")
    df = pd.concat(keep, ignore_index=True)
    df["charttime"] = to_dt(df["charttime"])
    df["drug"] = df["medication"].map(lambda x: ab_cache[x][0])
    df["cls"] = df["medication"].map(lambda x: ab_cache[x][1])
    df["topical"] = df["medication"].map(lambda x: ab_cache[x][2])
    ev = df["event_txt"].fillna("").astype(str)
    df["given"] = ev.str.contains(GIVEN) & ~ev.str.contains(NOT_GIVEN)
    log("emar: {:,} rows read, {:,} antibiotic rows kept".format(n, len(df)))
    return df, pd.DataFrame({"hadm_id": sorted(hadm_any)})


def reduce_rx(data, subjects):
    ab_cache = {}
    keep = []
    n = 0
    usecols = ["subject_id", "hadm_id", "starttime", "stoptime", "drug", "route"]
    for ch in pd.read_csv(path_of(data, "hosp", "prescriptions"), usecols=usecols, chunksize=CHUNK, low_memory=False):
        n += len(ch)
        ch = ch[ch["subject_id"].isin(subjects) & ch["drug"].notna()]
        for name in ch["drug"].unique():
            if name not in ab_cache:
                ab_cache[name] = map_drug(name) + (bool(TOPICAL.search(str(name))),)
        ch = ch[ch["drug"].map(lambda x: ab_cache[x][0] is not None)]
        keep.append(ch)
        print("  prescriptions rows read: {:,}".format(n), end="\r")
    df = pd.concat(keep, ignore_index=True).rename(columns={"drug": "rx_name"})
    df["starttime"] = to_dt(df["starttime"])
    df["drug"] = df["rx_name"].map(lambda x: ab_cache[x][0])
    df["cls"] = df["rx_name"].map(lambda x: ab_cache[x][1])
    route = df["route"].fillna("").astype(str)
    df["topical"] = df["rx_name"].map(lambda x: ab_cache[x][2]) | route.str.contains(r"EYE|EAR|TOPICAL|\b(TP|OU|OD|OS|AU|AS|AD)\b|IRR|LOCK", case=False, regex=True)
    log("prescriptions: {:,} rows read, {:,} antibiotic rows kept".format(n, len(df)))
    return df


def load_d_items(data):
    p = path_of(data, "icu", "d_items")
    try:
        d = pd.read_csv(p, usecols=["itemid", "label", "linksto"])
        if len(d) > 100:
            return d
    except Exception as exc:
        log("d_items local copy not usable ({})".format(type(exc).__name__))
    try:
        from google.cloud import bigquery
        d = bigquery.Client().query("SELECT itemid, label, linksto FROM `physionet-data.mimiciv_3_1_icu.d_items`").result().to_dataframe()
        d.to_csv(p, index=False, compression="gzip")
        log("d_items fetched from BigQuery")
        return d
    except Exception as exc:
        log("d_items not available from BigQuery ({}); inputevents will be skipped".format(type(exc).__name__))
        return None


def reduce_inputevents(data, subjects, d_items):
    cols = ["subject_id", "hadm_id", "starttime", "itemid", "ordercategoryname", "statusdescription"]
    if d_items is None:
        return pd.DataFrame(columns=["subject_id", "hadm_id", "tau", "drug", "cls"])
    lab = dict(zip(d_items["itemid"], d_items["label"].astype(str)))
    keep = []
    n = 0
    for ch in pd.read_csv(path_of(data, "icu", "inputevents"), usecols=cols, chunksize=CHUNK, low_memory=False):
        n += len(ch)
        ch = ch[ch["subject_id"].isin(subjects)]
        ch = ch[ch["ordercategoryname"].fillna("").astype(str).str.contains("Antibiotic", case=False)]
        ch = ch[ch["statusdescription"].fillna("").astype(str) != "Rewritten"]
        keep.append(ch)
    df = pd.concat(keep, ignore_index=True)
    df["label"] = df["itemid"].map(lab)
    mapped = df["label"].map(map_drug)
    df["drug"] = mapped.map(lambda x: x[0])
    df["cls"] = mapped.map(lambda x: x[1])
    df["tau"] = to_dt(df["starttime"])
    log("inputevents: {:,} rows read, {:,} antibiotic rows, {:,} mapped".format(n, len(df), int(df["drug"].notna().sum())))
    return df[["subject_id", "hadm_id", "tau", "drug", "cls", "label"]]


def stream_vitals(data, cand, comm_days):
    cand = cand[["hadm_id", "cx", "tstar"]].drop_duplicates()
    cand_h = set(cand["hadm_id"].astype("int64"))
    comm_h = set(comm_days["hadm_id"].astype("int64")) if len(comm_days) else set()
    want = cand_h | comm_h
    acc, flags = [], []
    n = 0
    for ch in pd.read_csv(path_of(data, "icu", "chartevents"), usecols=["hadm_id", "charttime", "itemid", "valuenum"], chunksize=CHUNK, low_memory=False):
        n += len(ch)
        print("  chartevents rows read: {:,}".format(n), end="\r")
        ch = ch[ch["itemid"].isin(VITALS.keys()) & ch["valuenum"].notna()]
        ch = ch[pd.to_numeric(ch["hadm_id"], errors="coerce").isin(want)]
        if not len(ch):
            continue
        ch["hadm_id"] = ch["hadm_id"].astype("int64")
        ch["charttime"] = to_dt(ch["charttime"])
        ch["vital"] = ch["itemid"].map(VITALS)
        f = ch["vital"] == "temp_f"
        ch.loc[f, "valuenum"] = (ch.loc[f, "valuenum"] - 32.0) * 5.0 / 9.0
        ch.loc[f, "vital"] = "temp"
        lo = ch["vital"].map(lambda v: VITAL_RANGE[v][0])
        hi = ch["vital"].map(lambda v: VITAL_RANGE[v][1])
        ch = ch[(ch["valuenum"] >= lo) & (ch["valuenum"] <= hi)]
        if comm_h:
            fl = ch[ch["hadm_id"].isin(comm_h) & (((ch["vital"] == "temp") & (ch["valuenum"] > 38.0)) | ((ch["vital"] == "sbp") & (ch["valuenum"] < 90.0)))]
            if len(fl):
                flags.append(pd.DataFrame({"hadm_id": fl["hadm_id"].values, "day": fl["charttime"].dt.normalize().values}).drop_duplicates())
        m = ch[ch["hadm_id"].isin(cand_h)].merge(cand, on="hadm_id")
        m = m[(m["charttime"] < m["tstar"]) & (m["charttime"] >= m["tstar"] - pd.Timedelta(hours=24))]
        if len(m):
            acc.append(m.groupby(["cx", "vital"])["valuenum"].agg(["sum", "count"]).reset_index())
    log("chartevents: {:,} rows read".format(n))
    if acc:
        a = pd.concat(acc).groupby(["cx", "vital"])[["sum", "count"]].sum().reset_index()
        a["mean"] = a["sum"] / a["count"]
        vit = a.pivot(index="cx", columns="vital", values="mean").reset_index()
    else:
        vit = pd.DataFrame({"cx": []})
    for v in VITAL_NAMES:
        if v not in vit.columns:
            vit[v] = np.nan
    fl = pd.concat(flags).drop_duplicates() if flags else pd.DataFrame({"hadm_id": [], "day": []})
    return vit[["cx"] + VITAL_NAMES], fl


def commensal_keep(iso, cfg, clin_days):
    mode = cfg["commensal"]
    comm = iso["is_commensal"].values
    cons = iso["is_cons"].values
    blood = iso[iso["is_commensal"] & iso["is_blood"] & iso["hadm_id"].notna()][["hadm_id", "species", "cx", "tau"]].drop_duplicates()
    blood = blood.sort_values(["hadm_id", "species", "tau"])
    blood["day"] = blood["tau"].dt.normalize()
    pair = blood.merge(blood, on=["hadm_id", "species"], suffixes=("", "_b"))
    pair = pair[(pair["cx"] != pair["cx_b"]) & (pair["tau"] != pair["tau_b"]) & ((pair["day"] - pair["day_b"]).abs() <= pd.Timedelta(days=1))]
    qual = pair[["hadm_id", "species", "cx", "day"]].drop_duplicates()
    if mode == "nhsn_clinical":
        if len(clin_days) and len(qual):
            q = qual.merge(clin_days, on="hadm_id", suffixes=("", "_c"))
            q = q[(q["day_c"] - q["day"]).abs() <= pd.Timedelta(days=3)]
            qual = q[["hadm_id", "species", "cx"]].drop_duplicates()
        else:
            qual = qual.iloc[0:0]
    qual_cx = set(zip(qual["cx"], qual["species"]))
    qual_adm = set(zip(qual["hadm_id"], qual["species"]))
    key_cx = list(zip(iso["cx"], iso["species"]))
    key_adm = list(zip(iso["hadm_id"], iso["species"]))
    in_qual_cx = np.array([k in qual_cx for k in key_cx])
    in_qual_adm = np.array([k in qual_adm for k in key_adm])
    sapro_urine = (iso["species"].values == "STAPHYLOCOCCUS SAPROPHYTICUS") & iso["is_urine"].values
    is_blood = iso["is_blood"].values
    is_tip = iso["is_tip"].values
    keep = np.ones(len(iso), dtype=bool)
    rule = comm & ~sapro_urine
    keep[rule & is_blood] = in_qual_cx[rule & is_blood]
    keep[rule & is_tip] = in_qual_adm[rule & is_tip]
    other_site = rule & ~is_blood & ~is_tip
    keep[other_site & cons] = False
    if mode == "keep_cons":
        keep[cons] = True
    if mode == "remove_cons":
        keep[cons] = False
    return keep


def build(mic, adm, icu, emar_adm, cfg, clin_days, counters):
    severity = {"S": 0, "I": 1, "R": 2}
    m = mic.copy()
    m["cx"] = m["micro_specimen_id"]
    m["tau"] = m["charttime"]
    if cfg["rho"] == "fixed72":
        m["rho"] = m["tau"] + pd.Timedelta(hours=72)
    else:
        m["rho"] = m["storetime"].where(m["storetime"].notna(), m["tau"] + pd.Timedelta(hours=72))
    bad = m["rho"] < m["tau"]
    counters["result_rows_report_before_collection_excluded"] = int(bad.sum())
    m = m[~bad]
    iso = m.groupby(["cx", "species"], sort=False).agg(
        subject_id=("subject_id", "first"), hadm_id=("hadm_id", "first"), tau=("tau", "first"), rho=("rho", "min"),
        isolate_num=("isolate_num", "min"), spec=("spec", "first"), is_cons=("is_cons", "first"), is_commensal=("is_commensal", "first"),
        is_screen=("is_screen", "first"), is_blood=("is_blood", "first"), is_tip=("is_tip", "first"), is_urine=("is_urine", "first")).reset_index()
    keep = commensal_keep(iso, cfg, clin_days)
    counters["isolates_before_commensal_rule"] = int(len(iso))
    counters["cons_isolates_total"] = int(iso["is_cons"].sum())
    counters["cons_isolates_kept"] = int((iso["is_cons"] & keep).sum())
    counters["cons_isolates_removed"] = int((iso["is_cons"] & ~keep).sum())
    counters["other_commensal_isolates_kept"] = int((iso["is_commensal"] & ~iso["is_cons"] & keep).sum())
    counters["other_commensal_isolates_removed"] = int((iso["is_commensal"] & ~iso["is_cons"] & ~keep).sum())
    iso = iso[keep].reset_index(drop=True)

    r = m[m["ab_name"].notna() & m["interpretation"].isin(["S", "I", "R"])].copy()
    abn = pd.Series(r["ab_name"].astype(str).unique())
    amap = dict(zip(abn, abn.map(map_drug)))
    r["drug"] = r["ab_name"].astype(str).map(lambda x: amap[x][0])
    r["cls"] = r["ab_name"].astype(str).map(lambda x: amap[x][1])
    unm = r[r["drug"].isna()]
    counters["result_rows_unmapped_antibiotic"] = int(len(unm))
    unmapped_ab = unm["ab_name"].value_counts().reset_index()
    unmapped_ab.columns = ["name", "rows"]
    r = r[r["drug"].notna()]
    r["sev"] = r["interpretation"].map(severity)
    before = len(r)
    r = r.sort_values("sev", ascending=False).groupby(["cx", "species", "drug"], sort=False).agg(
        cls=("cls", "first"), interp=("interpretation", "first"), rho=("rho", "max"), store_missing=("store_missing", "max")).reset_index()
    counters["duplicate_result_rows_collapsed"] = int(before - len(r))
    r = r.merge(iso[["cx", "species", "subject_id", "hadm_id", "tau", "spec"]], on=["cx", "species"], how="inner")
    counters["result_edges_using_72h_fallback"] = int(r["store_missing"].sum())

    clin = iso[~iso["is_screen"]].sort_values(["subject_id", "species", "tau", "cx", "isolate_num"]).reset_index(drop=True)
    mode = cfg["first_isolate"]
    if mode == "all":
        clin["first"] = True
    elif mode == "admission":
        clin["first"] = ~clin.duplicated(["subject_id", "hadm_id", "species"]) & clin["hadm_id"].notna()
    else:
        t = hrs(clin["tau"]).values
        grp = (clin["subject_id"].astype(str) + "|" + clin["species"]).values
        first = np.zeros(len(clin), dtype=bool)
        last_t, last_g = -1e18, None
        for i in range(len(clin)):
            if grp[i] != last_g or t[i] - last_t >= 365 * 24:
                first[i] = True
                last_t, last_g = t[i], grp[i]
        clin["first"] = first
    counters["clinical_isolates_total"] = int(len(clin))
    counters["clinical_isolates_removed_by_first_isolate_rule"] = int((~clin["first"]).sum())

    stays = icu[icu["los"] >= 1.0][["hadm_id", "stay_id", "intime", "outtime", "icu_seq"]]
    c = clin[clin["first"] & clin["hadm_id"].notna()].merge(stays, on="hadm_id")
    c = c[(c["tau"] >= c["intime"]) & (c["tau"] <= c["outtime"])]
    c = c[c["hadm_id"].isin(emar_adm)]
    idx_iso = c[["cx", "species", "stay_id", "intime", "icu_seq"]].drop_duplicates(["cx", "species"])
    inst = r.merge(idx_iso, on=["cx", "species"], how="inner")
    if cfg["intermediate_ns"]:
        inst["y"] = (inst["interp"] != "S").astype(int)
    else:
        inst = inst[inst["interp"].isin(["S", "R"])].copy()
        inst["y"] = (inst["interp"] == "R").astype(int)
    inst = inst.merge(adm[["hadm_id", "a_h", "dischtime"]], on="hadm_id", how="left")
    inst["tstar"] = inst["tau"]
    if cfg["window"] == "icu":
        inst["wstart"] = inst["intime"]
    elif cfg["window"] == "365d":
        inst["wstart"] = inst["a_h"] - pd.Timedelta(days=365)
    else:
        inst["wstart"] = inst["a_h"]
    inst = inst.reset_index(drop=True)
    return iso, r, clin, inst, unmapped_ab


def build_exposures(emar, inp, rx, adm, cfg, counters):
    if cfg["exposure"] == "rx":
        d = rx[~rx["topical"] & rx["starttime"].notna()][["subject_id", "hadm_id", "starttime", "drug", "cls"]].rename(columns={"starttime": "tau"})
        d["source"] = "order"
        return d.reset_index(drop=True)
    e = emar[emar["given"] & ~emar["topical"] & emar["charttime"].notna()][["subject_id", "hadm_id", "charttime", "drug", "cls"]].rename(columns={"charttime": "tau"})
    e["source"] = "eMAR"
    counters["emar_antibiotic_rows"] = int(len(emar))
    counters["emar_antibiotic_rows_not_given_no_edge"] = int((~emar["given"]).sum())
    counters["emar_antibiotic_rows_topical_excluded"] = int((emar["given"] & emar["topical"]).sum())
    i = inp[inp["drug"].notna() & inp["tau"].notna()][["subject_id", "hadm_id", "tau", "drug", "cls"]].copy()
    counters["inputevents_antibiotic_rows"] = int(len(inp))
    counters["inputevents_antibiotic_rows_unmapped"] = int(inp["drug"].isna().sum()) if len(inp) else 0
    if len(i):
        i = i.sort_values("tau").reset_index(drop=True)
        i["_k"] = np.arange(len(i))
        es = e[["subject_id", "drug", "tau"]].sort_values("tau").rename(columns={"tau": "tau_e"})
        near = pd.merge_asof(i, es, left_on="tau", right_on="tau_e", by=["subject_id", "drug"], direction="nearest", tolerance=pd.Timedelta(hours=1))
        dup = near["tau_e"].notna().values
        counters["inputevents_rows_dropped_emar_within_1h"] = int(dup.sum())
        i = i[~dup].drop(columns=["_k"])
        i["source"] = "inputevents"
    else:
        counters["inputevents_rows_dropped_emar_within_1h"] = 0
        i["source"] = "inputevents"
    d = pd.concat([e, i], ignore_index=True)
    return d


def history_features(inst, expo, res, iso, counters=None):
    cult = inst[["cx", "subject_id", "tstar", "wstart"]].drop_duplicates("cx").sort_values("subject_id").reset_index(drop=True)
    e = expo[["subject_id", "drug", "cls", "tau"]]
    rr = res[["subject_id", "cx", "species", "drug", "cls", "tau", "rho", "interp"]].rename(columns={"cx": "hcx"})
    ii = iso[["subject_id", "cx", "species", "tau", "rho"]].rename(columns={"cx": "hcx"})
    per_cx, p_drug, p_cls, r_drug, r_cls, r_orgdrug, s_org = [], [], [], [], [], [], []
    hidden_results = 0
    vis_violations = 0
    step = 3000
    for a in range(0, len(cult), step):
        cc = cult.iloc[a:a + step]
        subs = set(cc["subject_id"])
        me = cc.merge(e[e["subject_id"].isin(subs)], on="subject_id")
        me = me[(me["tau"] >= me["wstart"]) & (me["tau"] < me["tstar"])]
        vis_violations += int((me["tau"] >= me["tstar"]).sum())
        g1 = me.groupby("cx").agg(n_doses=("tau", "size"), n_distinct_abx=("drug", "nunique")).reset_index()
        p_drug.append(me[["cx", "drug"]].drop_duplicates())
        p_cls.append(me[["cx", "cls"]].drop_duplicates())
        mr = cc.merge(rr[rr["subject_id"].isin(subs)], on="subject_id")
        mr = mr[(mr["hcx"] != mr["cx"]) & (mr["tau"] >= mr["wstart"]) & (mr["tau"] < mr["tstar"])]
        hidden_results += int((mr["rho"] >= mr["tstar"]).sum())
        mr = mr[mr["rho"] < mr["tstar"]]
        vis_violations += int((mr["rho"] >= mr["tstar"]).sum())
        rres = mr[mr["interp"] == "R"]
        g2 = mr.groupby("cx").agg(n_prior_results=("drug", "size")).reset_index()
        g3 = rres.groupby("cx").agg(n_prior_R=("drug", "size")).reset_index()
        r_drug.append(rres[["cx", "drug"]].drop_duplicates())
        r_cls.append(rres[["cx", "cls"]].drop_duplicates())
        r_orgdrug.append(rres[["cx", "species", "drug"]].drop_duplicates())
        mi = cc.merge(ii[ii["subject_id"].isin(subs)], on="subject_id")
        mi = mi[(mi["hcx"] != mi["cx"]) & (mi["tau"] >= mi["wstart"]) & (mi["tau"] < mi["tstar"]) & (mi["rho"] < mi["tstar"])]
        g4 = mi.groupby("cx").agg(n_prior_isolates=("species", "size")).reset_index()
        s_org.append(mi[["cx", "species"]].drop_duplicates())
        g = cc[["cx"]].merge(g1, on="cx", how="left").merge(g2, on="cx", how="left").merge(g3, on="cx", how="left").merge(g4, on="cx", how="left")
        per_cx.append(g)
    per_cx = pd.concat(per_cx, ignore_index=True).fillna(0)
    f = inst[["cx", "species", "drug", "cls"]].merge(per_cx, on="cx", how="left")

    def flag(frame, pairs, on, name):
        pp = pd.concat(pairs, ignore_index=True).drop_duplicates()
        pp[name] = 1
        out = frame.merge(pp, on=on, how="left")
        out[name] = out[name].fillna(0).astype(int)
        return out

    f = flag(f, p_drug, ["cx", "drug"], "exp_same_drug")
    f = flag(f, p_cls, ["cx", "cls"], "exp_same_class")
    f = flag(f, r_drug, ["cx", "drug"], "priorR_same_drug")
    f = flag(f, r_cls, ["cx", "cls"], "priorR_same_class")
    f = flag(f, r_orgdrug, ["cx", "species", "drug"], "priorR_same_org_drug")
    f = flag(f, s_org, ["cx", "species"], "prior_same_org")
    if counters is not None:
        counters["history_results_collected_before_tstar_but_stored_after"] = int(hidden_results)
        counters["visibility_violations"] = int(vis_violations)
        counters["index_cultures_with_any_prior_exposure"] = int((per_cx["n_doses"] > 0).sum())
        counters["index_cultures_with_any_visible_prior_result"] = int((per_cx["n_prior_results"] > 0).sum())
    assert len(f) == len(inst)
    return f.drop(columns=["cx", "species", "drug", "cls"]).reset_index(drop=True)


def window_gain(inst, expo, iso):
    cult = inst[["cx", "subject_id", "tstar", "a_h", "intime"]].drop_duplicates("cx")
    out = {"exposures_in_admission_window": 0, "exposures_before_icu_added_by_admission_window": 0, "isolates_in_admission_window": 0, "isolates_before_icu_added_by_admission_window": 0}
    e = expo[["subject_id", "tau"]]
    ii = iso[["subject_id", "cx", "tau"]].rename(columns={"cx": "hcx"})
    for a in range(0, len(cult), 3000):
        cc = cult.iloc[a:a + 3000]
        subs = set(cc["subject_id"])
        me = cc.merge(e[e["subject_id"].isin(subs)], on="subject_id")
        me = me[(me["tau"] >= me["a_h"]) & (me["tau"] < me["tstar"])]
        out["exposures_in_admission_window"] += int(len(me))
        out["exposures_before_icu_added_by_admission_window"] += int((me["tau"] < me["intime"]).sum())
        mi = cc.merge(ii[ii["subject_id"].isin(subs)], on="subject_id")
        mi = mi[(mi["hcx"] != mi["cx"]) & (mi["tau"] >= mi["a_h"]) & (mi["tau"] < mi["tstar"])]
        out["isolates_in_admission_window"] += int(len(mi))
        out["isolates_before_icu_added_by_admission_window"] += int((mi["tau"] < mi["intime"]).sum())
    return out


def base_features(inst, pat, vit, top_orgs, top_drugs):
    f = inst[["cx", "subject_id", "hadm_id", "species", "drug", "cls", "tstar", "a_h", "icu_seq", "spec", "y"]].merge(pat, on="subject_id", how="left")
    f["age"] = (f["anchor_age"] + (f["a_h"].dt.year - f["anchor_year"])).clip(18, 100)
    f["male"] = (f["gender"] == "M").astype(int)
    f["hours_since_adm"] = ((f["tstar"] - f["a_h"]) / H1).clip(0, 24 * 365)
    f["log_hours_since_adm"] = np.log1p(f["hours_since_adm"])
    f = f.merge(vit, on="cx", how="left")
    X = pd.DataFrame({"age": f["age"].values, "male": f["male"].values, "log_hours_since_adm": f["log_hours_since_adm"].values, "icu_seq": f["icu_seq"].clip(1, 10).values})
    for v in VITAL_NAMES:
        X["vit_" + v] = f[v].values
        X["vit_" + v + "_missing"] = f[v].isna().astype(int).values
    sp = f["spec"].astype(str)
    X["site_blood"] = sp.str.contains("BLOOD").astype(int).values
    X["site_urine"] = sp.str.contains("URINE").astype(int).values
    X["site_resp"] = sp.str.contains("SPUTUM|BRONCH|RESPIRAT|TRACHEAL|BAL").astype(int).values
    for o in top_orgs:
        X["org=" + o] = (f["species"] == o).astype(int).values
    for d in top_drugs:
        X["drug=" + d] = (f["drug"] == d).astype(int).values
    meta = f[["cx", "subject_id", "hadm_id", "species", "drug", "cls", "y", "anchor_year_group"]].reset_index(drop=True)
    return X, meta


def add_prior(meta, train_mask, m=10.0, k=5):
    is_tr = np.asarray(train_mask)
    rng = np.random.default_rng(SEED + 3)
    subs = rng.permutation(np.unique(meta["subject_id"].values[is_tr]))
    fold_of = {v: i % k for i, v in enumerate(subs)}
    fold = np.array(meta["subject_id"].map(fold_of).fillna(-1).astype(int).values)
    fold[~is_tr] = -1
    key = meta[["species", "drug"]].reset_index(drop=True)
    y = meta["y"].values
    out = np.zeros(len(meta))

    def encode(src, dst):
        tr = meta[src]
        glob = float(tr["y"].mean()) if len(tr) else 0.5
        drug_rate = tr.groupby("drug")["y"].mean()
        cell = tr.groupby(["species", "drug"])["y"].agg(["sum", "count"]).reset_index()
        f = key[dst].merge(cell, on=["species", "drug"], how="left")
        cs = f["sum"].fillna(0).values
        cn = f["count"].fillna(0).values
        dr = key.loc[dst, "drug"].map(drug_rate).fillna(glob).values
        return (cs + m * dr) / (cn + m)

    out[~is_tr] = encode(is_tr, ~is_tr)
    for i in range(k):
        dst = fold == i
        if dst.any():
            out[dst] = encode(is_tr & ~dst, dst)
    return out


def w_auc(order_y, starts, w_sorted):
    wp = w_sorted * order_y
    wn = w_sorted * (1 - order_y)
    gp = np.add.reduceat(wp, starts)
    gn = np.add.reduceat(wn, starts)
    below = np.cumsum(gn) - gn
    P, N = gp.sum(), gn.sum()
    if P == 0 or N == 0:
        return np.nan
    return float((gp * (below + 0.5 * gn)).sum() / (P * N))


def w_ap(order_y_desc, starts_desc, w_sorted_desc):
    wp = w_sorted_desc * order_y_desc
    gp = np.add.reduceat(wp, starts_desc)
    gw = np.add.reduceat(w_sorted_desc, starts_desc)
    tp = np.cumsum(gp)
    tot = np.cumsum(gw)
    P = gp.sum()
    if P == 0:
        return np.nan
    prec = np.divide(tp, tot, out=np.zeros_like(tp), where=tot > 0)
    return float((gp / P * prec).sum())


class Scorer:
    def __init__(self, y, p, thr):
        self.y = y.astype(float)
        self.p = p
        o = np.argsort(p, kind="mergesort")
        ps = p[o]
        self.o = o
        self.ys = self.y[o]
        self.starts = np.r_[0, np.flatnonzero(ps[1:] != ps[:-1]) + 1]
        od = o[::-1]
        pd_ = p[od]
        self.od = od
        self.ysd = self.y[od]
        self.starts_d = np.r_[0, np.flatnonzero(pd_[1:] != pd_[:-1]) + 1]
        self.pred = (p >= thr).astype(float)

    def all(self, w):
        y, pr = self.y, self.pred
        W = w.sum()
        tp = (w * y * pr).sum()
        fp = (w * (1 - y) * pr).sum()
        fn = (w * y * (1 - pr)).sum()
        tn = (w * (1 - y) * (1 - pr)).sum()
        prec = tp / (tp + fp) if tp + fp > 0 else np.nan
        rec = tp / (tp + fn) if tp + fn > 0 else np.nan
        spec = tn / (tn + fp) if tn + fp > 0 else np.nan
        f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec > 0 else np.nan
        return {"auroc": w_auc(self.ys, self.starts, w[self.o]), "auprc": w_ap(self.ysd, self.starts_d, w[self.od]),
                "brier": float((w * (self.p - y) ** 2).sum() / W), "accuracy": float((tp + tn) / W), "precision": float(prec),
                "recall": float(rec), "specificity": float(spec), "f1": float(f1)}


def best_f1_threshold(y, p):
    o = np.argsort(-p)
    ys = y[o]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    f1 = 2 * tp / (2 * tp + fp + (ys.sum() - tp))
    return float(p[o][int(np.argmax(f1))])


def fit_predict(kind, Xtr, ytr, Xcal, ycal, Xte, groups):
    if kind == "lr":
        sc = StandardScaler().fit(Xtr)
        model = LogisticRegression(max_iter=400, C=1.0, class_weight="balanced")
        model.fit(sc.transform(Xtr), ytr)
        raw = lambda X: model.decision_function(sc.transform(X))
    else:
        rng = np.random.default_rng(SEED + 7)
        ug = np.unique(groups)
        val_g = set(rng.permutation(ug)[: max(1, len(ug) // 7)].tolist())
        is_val = np.array([g in val_g for g in groups])
        params = dict(learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=max(200, len(ytr) // 400), l2_regularization=1.0, early_stopping=False, random_state=SEED)
        probe = HistGradientBoostingClassifier(max_iter=400, **params).fit(Xtr[~is_val], ytr[~is_val])
        yv = ytr[is_val].astype(float)
        best_n, best_loss = 1, np.inf
        for n_it, d in enumerate(probe.staged_decision_function(Xtr[is_val]), start=1):
            pv = np.clip(1.0 / (1.0 + np.exp(-np.ravel(d))), 1e-6, 1 - 1e-6)
            loss = -np.mean(yv * np.log(pv) + (1 - yv) * np.log(1 - pv))
            if loss < best_loss:
                best_n, best_loss = n_it, loss
        model = HistGradientBoostingClassifier(max_iter=best_n, **params).fit(Xtr, ytr)
        raw = lambda X: model.decision_function(X)
    cal = LogisticRegression(max_iter=200, C=1e6)
    cal.fit(raw(Xcal).reshape(-1, 1), ycal)
    pred = lambda X: cal.predict_proba(raw(X).reshape(-1, 1))[:, 1]
    return pred(Xtr), pred(Xte)


MODELS = [("M1_tabular_LR", "lr", "tab"), ("M2_tabular_LR_prior", "lr", "tabp"), ("M3_tabular_GBM_prior", "gbm", "tabp"),
          ("M4_graph_LR", "lr", "graph"), ("M5_graph_GBM", "gbm", "graph")]
PAIRS = [("M4_graph_LR", "M1_tabular_LR"), ("M4_graph_LR", "M2_tabular_LR_prior"), ("M5_graph_GBM", "M3_tabular_GBM_prior")]


def evaluate(Xb, H, meta, train_mask, test_mask, n_boot, models, label):
    rng = np.random.default_rng(SEED)
    subj = meta["subject_id"].values
    y = meta["y"].values.astype(int)
    tr_idx = np.flatnonzero(train_mask)
    te_idx = np.flatnonzero(test_mask)
    tr_subj = np.unique(subj[tr_idx])
    cal_subj = set(rng.permutation(tr_subj)[: max(1, len(tr_subj) // 5)].tolist())
    is_cal = np.array([s in cal_subj for s in subj[tr_idx]])
    fit_idx, cal_idx = tr_idx[~is_cal], tr_idx[is_cal]
    fit_mask = np.zeros(len(meta), dtype=bool)
    fit_mask[fit_idx] = True
    prior = add_prior(meta, fit_mask)
    Xb_f = Xb.values.astype(float)
    med = np.nanmedian(Xb_f[fit_idx], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    bad = ~np.isfinite(Xb_f)
    Xb_f[bad] = np.take(med, np.where(bad)[1])
    Hv = H.values.astype(float)
    sets = {"tab": Xb_f, "tabp": np.c_[Xb_f, prior], "graph": np.c_[Xb_f, prior, Hv]}
    out, scorers = {}, {}
    for name, kind, fs in models:
        X = sets[fs]
        t0 = time.time()
        p_fit, p_te = fit_predict(kind, X[fit_idx], y[fit_idx], X[cal_idx], y[cal_idx], X[te_idx], subj[fit_idx])
        thr = best_f1_threshold(y[fit_idx], p_fit)
        s = Scorer(y[te_idx], p_te, thr)
        scorers[name] = s
        out[name] = {"point": s.all(np.ones(len(te_idx))), "threshold": thr}
        log("  {} {}: AUROC {:.4f} AUPRC {:.4f} ({:.0f} s)".format(label, name, out[name]["point"]["auroc"], out[name]["point"]["auprc"], time.time() - t0))
    te_subj, inv = np.unique(subj[te_idx], return_inverse=True)
    nP = len(te_subj)
    boots = {name: {k: [] for k in ["auroc", "auprc", "brier", "accuracy", "precision", "recall", "specificity", "f1"]} for name in scorers}
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, nP, nP), minlength=nP).astype(float)
        w = counts[inv]
        for name, s in scorers.items():
            r = s.all(w)
            for k, v in r.items():
                boots[name][k].append(v)
    for name in scorers:
        out[name]["ci95"] = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in boots[name].items()} if n_boot else {}
    pairs = []
    for a, b in PAIRS:
        if a in scorers and b in scorers:
            d0 = out[a]["point"]["auroc"] - out[b]["point"]["auroc"]
            row = {"comparison": a + " minus " + b, "delta_auroc": float(d0)}
            if n_boot:
                d = np.array(boots[a]["auroc"]) - np.array(boots[b]["auroc"])
                p = 2 * min((d <= 0).mean(), (d >= 0).mean())
                row.update({"ci95_low": float(np.nanpercentile(d, 2.5)), "ci95_high": float(np.nanpercentile(d, 97.5)), "p_bootstrap": float(min(1.0, max(p, 1.0 / n_boot)))})
            pairs.append(row)
    if n_boot and pairs:
        order = np.argsort([r["p_bootstrap"] for r in pairs])
        mm, run = len(pairs), 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (mm - rank) * pairs[i]["p_bootstrap"]))
            pairs[i]["p_holm"] = float(run)
    info = {"n_train_instances": int(len(tr_idx)), "n_test_instances": int(len(te_idx)), "n_train_patients": int(len(tr_subj)), "n_test_patients": int(nP),
            "prevalence_train": float(y[tr_idx].mean()), "prevalence_test": float(y[te_idx].mean()), "n_bootstrap": int(n_boot)}
    return {"info": info, "models": out, "pairwise": pairs}


def patient_split(meta, frac=0.3):
    rng = np.random.default_rng(SEED)
    s = np.unique(meta["subject_id"].values)
    test = set(rng.permutation(s)[: int(len(s) * frac)].tolist())
    te = meta["subject_id"].map(lambda x: x in test).values
    return ~te, te


def cross_validate(Xb, H, meta, models):
    rng = np.random.default_rng(SEED + 1)
    s = rng.permutation(np.unique(meta["subject_id"].values))
    fold_of = {v: i % 5 for i, v in enumerate(s)}
    fold = meta["subject_id"].map(fold_of).values
    res = {name: [] for name, _, _ in models}
    for k in range(5):
        r = evaluate(Xb, H, meta, fold != k, fold == k, 0, models, "cv fold {}".format(k + 1))
        for name in res:
            res[name].append(r["models"][name]["point"]["auroc"])
    return {name: {"auroc_mean": float(np.mean(v)), "auroc_sd": float(np.std(v, ddof=1)), "folds": [float(x) for x in v]} for name, v in res.items()}


def attrition(icu, emar_adm, mic, inst):
    rows = []

    def add(step, df):
        rows.append({"step": step, "icu_stays": int(df["stay_id"].nunique()), "admissions": int(df["hadm_id"].nunique()), "patients": int(df["subject_id"].nunique())})

    add("0 all ICU stays", icu)
    s1 = icu[icu["los"] >= 1.0]
    add("1 ICU stay of at least 24 h", s1)
    s2 = s1[s1["hadm_id"].isin(emar_adm)]
    add("2 admission has eMAR records", s2)
    c = mic[~mic["is_screen"]][["hadm_id", "micro_specimen_id", "charttime"]].drop_duplicates().merge(s2[["hadm_id", "stay_id", "intime", "outtime"]], on="hadm_id")
    c = c[(c["charttime"] >= c["intime"]) & (c["charttime"] <= c["outtime"])]
    s3 = s2[s2["stay_id"].isin(set(c["stay_id"]))]
    add("3 non-screening culture with an organism collected in the ICU stay", s3)
    s4 = s3[s3["stay_id"].isin(set(inst["stay_id"]))]
    add("4 at least one index culture (first isolate with S or R result)", s4)
    return pd.DataFrame(rows)


def report_delay(mic):
    d = mic[mic["storetime"].notna()][["micro_specimen_id", "spec", "charttime", "storetime"]].copy()
    d["delay_h"] = (d["storetime"] - d["charttime"]) / H1
    d = d.groupby("micro_specimen_id").agg(spec=("spec", "first"), delay_h=("delay_h", "max")).reset_index()
    d = d[d["delay_h"] >= 0]

    def summ(g, name):
        x = g["delay_h"].values
        return {"specimen_type": name, "n_specimens": int(len(x)), "median_h": float(np.median(x)), "q25_h": float(np.percentile(x, 25)), "q75_h": float(np.percentile(x, 75)),
                "p90_h": float(np.percentile(x, 90)), "pct_stored_within_48h": float((x <= 48).mean() * 100), "pct_stored_within_72h": float((x <= 72).mean() * 100),
                "pct_stored_after_72h": float((x > 72).mean() * 100)}

    rows = [summ(d, "ALL POSITIVE SPECIMENS")]
    top = d["spec"].value_counts()
    for name in top[top >= 100].index[:15]:
        rows.append(summ(d[d["spec"] == name], name))
    return pd.DataFrame(rows)


def write_graph(graph_dir, inst, iso, res, expo, adm, pat, cohort_adm, counters):
    os.makedirs(graph_dir, exist_ok=True)
    A = adm[adm["hadm_id"].isin(cohort_adm)][["subject_id", "hadm_id", "a_h", "dischtime"]]
    win = A[["hadm_id", "a_h", "dischtime"]]
    e = expo[expo["hadm_id"].isin(cohort_adm)].merge(win, on="hadm_id")
    inside = (e["tau"] >= e["a_h"]) & (e["tau"] <= e["dischtime"])
    counters["exposure_events_outside_admission_window_excluded"] = int((~inside).sum())
    e = e[inside]
    e["tau_h"] = (e["tau"] - e["a_h"]) / H1
    i = iso[iso["hadm_id"].isin(cohort_adm)].merge(win, on="hadm_id")
    inside = (i["tau"] >= i["a_h"]) & (i["tau"] <= i["dischtime"])
    counters["cultures_outside_admission_window_excluded"] = int((~inside).sum())
    i = i[inside]
    i["tau_h"] = (i["tau"] - i["a_h"]) / H1
    i["rho_h"] = (i["rho"] - i["a_h"]) / H1
    r = res[res["hadm_id"].isin(cohort_adm)].merge(win, on="hadm_id")
    r = r[(r["tau"] >= r["a_h"]) & (r["tau"] <= r["dischtime"])]
    r["tau_h"] = (r["tau"] - r["a_h"]) / H1
    r["rho_h"] = (r["rho"] - r["a_h"]) / H1
    P = A[["subject_id"]].drop_duplicates().merge(pat, on="subject_id", how="left")
    O = i[["species", "is_cons", "is_commensal"]].drop_duplicates("species")
    D = pd.concat([e[["drug", "cls"]], r[["drug", "cls"]]]).drop_duplicates("drug")
    P.to_parquet(os.path.join(graph_dir, "nodes_patient.parquet"), index=False)
    O.to_parquet(os.path.join(graph_dir, "nodes_organism.parquet"), index=False)
    D.to_parquet(os.path.join(graph_dir, "nodes_drug.parquet"), index=False)
    e[["subject_id", "hadm_id", "drug", "tau_h", "source"]].to_parquet(os.path.join(graph_dir, "edges_exposed_to.parquet"), index=False)
    i[["subject_id", "hadm_id", "cx", "species", "tau_h", "rho_h", "is_screen"]].to_parquet(os.path.join(graph_dir, "edges_infected_by.parquet"), index=False)
    rc = ["subject_id", "hadm_id", "cx", "species", "drug", "tau_h", "rho_h"]
    r[r["interp"] == "R"][rc].to_parquet(os.path.join(graph_dir, "edges_resistant_to.parquet"), index=False)
    r[r["interp"] == "S"][rc].to_parquet(os.path.join(graph_dir, "edges_susceptible_to.parquet"), index=False)
    r[r["interp"] == "I"][rc].to_parquet(os.path.join(graph_dir, "results_intermediate.parquet"), index=False)
    ins = inst[["subject_id", "hadm_id", "stay_id", "cx", "species", "drug", "cls", "interp", "y", "a_h", "tstar"]].copy()
    ins["tstar_h"] = (ins["tstar"] - ins["a_h"]) / H1
    ins.drop(columns=["a_h", "tstar"]).to_parquet(os.path.join(graph_dir, "instances.parquet"), index=False)
    nR, nS = int((r["interp"] == "R").sum()), int((r["interp"] == "S").sum())
    stats = [
        ("patient_nodes", len(P)), ("organism_nodes", len(O)), ("drug_nodes", len(D)), ("admissions_in_graph", len(A)),
        ("EXPOSED_TO_edges", len(e)), ("EXPOSED_TO_edges_from_eMAR", int((e["source"] == "eMAR").sum())),
        ("EXPOSED_TO_edges_from_inputevents", int((e["source"] == "inputevents").sum())), ("EXPOSED_TO_edges_from_orders", int((e["source"] == "order").sum())),
        ("INFECTED_BY_edges", len(i)), ("INFECTED_BY_edges_from_screens", int(i["is_screen"].sum())), ("RESISTANT_TO_edges", nR), ("SUSCEPTIBLE_TO_edges", nS),
        ("intermediate_results_not_in_graph_edges", int((r["interp"] == "I").sum())), ("prediction_instances", len(inst)), ("index_cultures", int(inst["cx"].nunique())),
        ("patients_with_instances", int(inst["subject_id"].nunique())), ("instance_resistant_fraction", float(inst["y"].mean()) if len(inst) else float("nan")),
        ("mean_exposure_edges_per_patient", float(len(e) / max(1, len(P)))), ("mean_culture_edges_per_patient", float(len(i) / max(1, len(P)))),
        ("distinct_organism_drug_pairs_with_results", int(r[["species", "drug"]].drop_duplicates().shape[0])),
        ("organism_drug_bipartite_density", float(r[["species", "drug"]].drop_duplicates().shape[0] / max(1, len(O) * len(D)))),
    ]
    val = [
        ("schema_edges_with_missing_endpoint", int(e["drug"].isna().sum() + e["subject_id"].isna().sum() + i["species"].isna().sum() + r["drug"].isna().sum() + r["species"].isna().sum())),
        ("temporal_exposure_edges_outside_admission", int(((e["tau_h"] < 0) | (e["tau"] > e["dischtime"])).sum())),
        ("temporal_culture_edges_outside_admission", int(((i["tau_h"] < 0) | (i["tau"] > i["dischtime"])).sum())),
        ("temporal_result_edges_report_before_collection", int((r["rho_h"] < r["tau_h"]).sum())),
        ("visibility_violations_in_features", int(counters.get("visibility_violations", 0))),
    ]
    gs = pd.DataFrame(stats, columns=["statistic", "value"])
    gs["value"] = gs["value"].map(lambda v: int(v) if float(v).is_integer() else round(float(v), 4))
    return gs, pd.DataFrame(val, columns=["check", "violations"])


def order_gap(rx, emar, cohort_adm):
    o = rx[rx["hadm_id"].isin(cohort_adm) & ~rx["topical"]][["hadm_id", "drug"]]
    g = emar[emar["given"] & emar["hadm_id"].isin(cohort_adm)][["hadm_id", "drug"]].drop_duplicates()
    g["given_any"] = 1
    m = o.merge(g, on=["hadm_id", "drug"], how="left")
    pairs = m.drop_duplicates(["hadm_id", "drug"])
    return {"antibiotic_orders_in_cohort": int(len(m)), "antibiotic_orders_with_no_eMAR_administration_of_that_drug_in_admission": int(m["given_any"].isna().sum()),
            "admission_drug_pairs_ordered": int(len(pairs)), "admission_drug_pairs_ordered_never_administered": int(pairs["given_any"].isna().sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"C:\physionet\mimiciv-3.1")
    ap.add_argument("--out", default=r"C:\physionet\resistnet_results")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--boot-sens", type=int, default=1000)
    ap.add_argument("--skip-sensitivity", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join(a.out, "cache")
    os.makedirs(cache, exist_ok=True)
    t_start = time.time()
    counters = {}

    log("loading admissions, patients, icustays")
    adm, pat, icu = load_core(a.data)
    subjects = set(icu.loc[icu["los"] >= 1.0, "subject_id"])
    log("loading microbiologyevents")
    mic = load_micro(a.data, adm, counters)

    log("reducing emar (large file)")
    emar_cache = os.path.join(cache, "emar_abx.parquet")
    if os.path.exists(emar_cache) and os.path.exists(os.path.join(cache, "emar_hadm.parquet")):
        emar = fix_dt(pd.read_parquet(emar_cache))
        emar_h = pd.read_parquet(os.path.join(cache, "emar_hadm.parquet"))
        log("cache hit: emar")
    else:
        emar, emar_h = reduce_emar(a.data, subjects)
        emar.to_parquet(emar_cache, index=False)
        emar_h.to_parquet(os.path.join(cache, "emar_hadm.parquet"), index=False)
    emar_adm = set(emar_h["hadm_id"].astype("int64"))
    emar, n1 = assign_hadm(emar, "charttime", adm)
    log("reducing prescriptions")
    rx = cached(cache, "rx_abx", lambda: reduce_rx(a.data, subjects))
    rx, n2 = assign_hadm(rx, "starttime", adm)
    log("reducing inputevents")
    d_items = load_d_items(a.data)
    counters["inputevents_used"] = int(d_items is not None)
    inp = cached(cache, "inputevents_abx", lambda: reduce_inputevents(a.data, subjects, d_items))
    inp, n3 = assign_hadm(inp, "tau", adm)

    cfg0 = dict(DEFAULT_CFG)
    c_tmp = {}
    cfg_super = dict(cfg0, commensal="keep_cons", first_isolate="all", intermediate_ns=True)
    _, _, _, inst_super, _ = build(mic, adm, icu, emar_adm, cfg_super, pd.DataFrame({"hadm_id": [], "day": []}), c_tmp)
    cand = inst_super[["hadm_id", "cx", "tstar"]].drop_duplicates()
    cb = mic[mic["is_commensal"] & mic["is_blood"] & mic["hadm_id"].notna()][["hadm_id"]].drop_duplicates()
    log("streaming chartevents for vitals (large file); {:,} candidate index cultures".format(cand["cx"].nunique()))
    vp, fp = os.path.join(cache, "vitals_24h.parquet"), os.path.join(cache, "clinical_flag_days.parquet")
    if os.path.exists(vp) and os.path.exists(fp):
        vit, clin_days = pd.read_parquet(vp), fix_dt(pd.read_parquet(fp))
        log("cache hit: vitals")
    else:
        vit, clin_days = stream_vitals(a.data, cand, cb)
        vit.to_parquet(vp, index=False)
        clin_days.to_parquet(fp, index=False)
    clin_days["day"] = to_dt(clin_days["day"])

    log("building main analysis")
    iso, res, clin, inst, unmapped_ab = build(mic, adm, icu, emar_adm, cfg0, clin_days, counters)
    expo = build_exposures(emar, inp, rx, adm, cfg0, counters)
    if not len(inst):
        log("no instances were produced; check the input files")
        sys.exit(1)
    cohort_adm = set(icu.loc[(icu["los"] >= 1.0) & icu["hadm_id"].isin(emar_adm), "hadm_id"])
    H = history_features(inst, expo, res, iso, counters)
    counters.update(window_gain(inst, expo, iso))
    counters.update(order_gap(rx, emar, cohort_adm))
    counters["emar_rows_hadm_assigned_by_time"] = int(n1)

    att = attrition(icu, emar_adm, mic, inst)
    delay = report_delay(mic)
    graph_stats, validation = write_graph(os.path.join(a.out, "graph_local_do_not_share"), inst, iso, res, expo, adm, pat, cohort_adm, counters)
    log("graph written: {:,} instances from {:,} index cultures, {:,} patients".format(len(inst), inst["cx"].nunique(), inst["subject_id"].nunique()))

    top_orgs = inst["species"].value_counts()
    top_orgs = list(top_orgs[top_orgs >= 50].index[:30])
    top_drugs = inst["drug"].value_counts()
    top_drugs = list(top_drugs[top_drugs >= 50].index)
    Xb, meta = base_features(inst, pat, vit, top_orgs, top_drugs)
    Xb["n_doses_log"] = np.log1p(H["n_doses"].values)
    Xb["n_distinct_abx"] = H["n_distinct_abx"].values
    Hg = H[["exp_same_drug", "exp_same_class", "priorR_same_drug", "priorR_same_class", "priorR_same_org_drug", "prior_same_org"]].copy()
    Hg["n_prior_R_log"] = np.log1p(H["n_prior_R"].values)
    Hg["n_prior_isolates_log"] = np.log1p(H["n_prior_isolates"].values)

    log("proxy task: patient-level 70/30 split, {:,} bootstrap resamples".format(a.boot))
    tr, te = patient_split(meta)
    perf_main = evaluate(Xb, Hg, meta, tr, te, a.boot, MODELS, "main")
    log("proxy task: temporal split by anchor year group")
    grp = meta["anchor_year_group"].astype(str).str.slice(0, 4)
    yr = pd.to_numeric(grp, errors="coerce").fillna(0)
    ttr, tte = (yr <= 2014).values, (yr >= 2017).values
    perf_temporal = evaluate(Xb, Hg, meta, ttr, tte, min(a.boot, 2000), MODELS, "temporal") if ttr.sum() > 200 and tte.sum() > 200 and meta.loc[ttr, "y"].nunique() == 2 and meta.loc[tte, "y"].nunique() == 2 else {"skipped": "not enough instances in one of the anchor year groups"}
    log("proxy task: grouped five-fold cross-validation")
    cv = cross_validate(Xb, Hg, meta, MODELS)

    sens = []
    sens_models = [mm for mm in MODELS if mm[0] in ("M1_tabular_LR", "M2_tabular_LR_prior", "M4_graph_LR")]
    row0 = {"analysis": "main", "instances": int(len(inst)), "index_cultures": int(inst["cx"].nunique()), "patients": int(inst["subject_id"].nunique()), "resistant_fraction": float(inst["y"].mean())}
    for mname in ("M1_tabular_LR", "M2_tabular_LR_prior", "M4_graph_LR"):
        row0[mname + "_auroc"] = perf_main["models"][mname]["point"]["auroc"]
    for pr in perf_main["pairwise"]:
        if pr["comparison"] == "M4_graph_LR minus M2_tabular_LR_prior":
            row0.update({"delta_M4_minus_M2": pr["delta_auroc"], "delta_ci95_low": pr.get("ci95_low"), "delta_ci95_high": pr.get("ci95_high")})
    sens.append(row0)
    if not a.skip_sensitivity:
        for name, over in CONFIGS.items():
            if name == "main":
                continue
            log("sensitivity analysis " + name)
            cfg = dict(DEFAULT_CFG, **over)
            cs = {}
            try:
                iso_s, res_s, _, inst_s, _ = build(mic, adm, icu, emar_adm, cfg, clin_days, cs)
                expo_s = build_exposures(emar, inp, rx, adm, cfg, cs)
                if len(inst_s) < 500 or inst_s["y"].nunique() < 2:
                    sens.append({"analysis": name, "instances": int(len(inst_s)), "note": "too few instances to model"})
                    continue
                H_s = history_features(inst_s, expo_s, res_s, iso_s, cs)
                Xs, meta_s = base_features(inst_s, pat, vit, top_orgs, top_drugs)
                Xs["n_doses_log"] = np.log1p(H_s["n_doses"].values)
                Xs["n_distinct_abx"] = H_s["n_distinct_abx"].values
                Hs = H_s[["exp_same_drug", "exp_same_class", "priorR_same_drug", "priorR_same_class", "priorR_same_org_drug", "prior_same_org"]].copy()
                Hs["n_prior_R_log"] = np.log1p(H_s["n_prior_R"].values)
                Hs["n_prior_isolates_log"] = np.log1p(H_s["n_prior_isolates"].values)
                trs, tes = patient_split(meta_s)
                p = evaluate(Xs, Hs, meta_s, trs, tes, a.boot_sens, sens_models, name)
                row = {"analysis": name, "instances": int(len(inst_s)), "index_cultures": int(inst_s["cx"].nunique()), "patients": int(inst_s["subject_id"].nunique()), "resistant_fraction": float(inst_s["y"].mean())}
                for mname in ("M1_tabular_LR", "M2_tabular_LR_prior", "M4_graph_LR"):
                    row[mname + "_auroc"] = p["models"][mname]["point"]["auroc"]
                    if p["models"][mname].get("ci95"):
                        row[mname + "_auroc_ci95_low"], row[mname + "_auroc_ci95_high"] = p["models"][mname]["ci95"]["auroc"]
                for pr in p["pairwise"]:
                    if pr["comparison"] == "M4_graph_LR minus M2_tabular_LR_prior":
                        row.update({"delta_M4_minus_M2": pr["delta_auroc"], "delta_ci95_low": pr.get("ci95_low"), "delta_ci95_high": pr.get("ci95_high")})
                for k in ("cons_isolates_kept", "cons_isolates_removed", "clinical_isolates_removed_by_first_isolate_rule", "history_results_collected_before_tstar_but_stored_after", "index_cultures_with_any_prior_exposure", "index_cultures_with_any_visible_prior_result"):
                    if k in cs:
                        row[k] = cs[k]
                sens.append(row)
            except Exception as exc:
                log("  {} failed: {}".format(name, exc))
                sens.append({"analysis": name, "note": "failed: {}".format(exc)})

    cell = inst.groupby(["species", "drug"])["y"].agg(["size", "sum"]).reset_index().rename(columns={"size": "n", "sum": "n_resistant"})
    cell = cell[(cell["n"] >= MIN_CELL)].copy()
    cell["pct_resistant"] = (cell["n_resistant"] / cell["n"] * 100).round(1)
    cell = cell.sort_values("n", ascending=False).head(150)
    org_counts = inst.drop_duplicates(["cx", "species"])["species"].value_counts().reset_index()
    org_counts.columns = ["organism", "index_isolates"]
    org_counts = org_counts[org_counts["index_isolates"] >= MIN_CELL]
    drug_counts = inst["drug"].value_counts().reset_index()
    drug_counts.columns = ["drug", "instances"]
    drug_counts = drug_counts[drug_counts["instances"] >= MIN_CELL]
    exp_counts = expo[expo["hadm_id"].isin(cohort_adm)].groupby(["drug", "source"]).size().reset_index(name="exposure_events")
    exp_counts = exp_counts[exp_counts["exposure_events"] >= MIN_CELL]
    unm_med = unmapped_ab[unmapped_ab["rows"] >= MIN_CELL]

    att.to_csv(os.path.join(a.out, "cohort_attrition.csv"), index=False)
    pd.DataFrame(sorted(counters.items()), columns=["counter", "value"]).to_csv(os.path.join(a.out, "rule_effects.csv"), index=False)
    delay.to_csv(os.path.join(a.out, "report_delay_by_specimen.csv"), index=False)
    graph_stats.to_csv(os.path.join(a.out, "graph_statistics.csv"), index=False)
    validation.to_csv(os.path.join(a.out, "validation_checks.csv"), index=False)
    cell.to_csv(os.path.join(a.out, "organism_drug_resistance.csv"), index=False)
    org_counts.to_csv(os.path.join(a.out, "vocabulary_organisms.csv"), index=False)
    drug_counts.to_csv(os.path.join(a.out, "vocabulary_drugs.csv"), index=False)
    pd.DataFrame(sens).to_csv(os.path.join(a.out, "sensitivity_analyses.csv"), index=False)
    prow = []
    for split, perf in (("patient_split", perf_main), ("temporal_split", perf_temporal)):
        if "models" not in perf:
            continue
        for mname, v in perf["models"].items():
            for k, val in v["point"].items():
                ci = v.get("ci95", {}).get(k, [None, None])
                prow.append({"split": split, "model": mname, "metric": k, "value": val, "ci95_low": ci[0], "ci95_high": ci[1]})
    pd.DataFrame(prow).to_csv(os.path.join(a.out, "proxy_task_performance.csv"), index=False)

    summary = {
        "site": "MIMIC-IV v3.1", "created": time.strftime("%Y-%m-%d %H:%M:%S"), "runtime_minutes": round((time.time() - t_start) / 60, 1),
        "config_main": cfg0, "min_cell_size_for_shared_tables": MIN_CELL,
        "notes": [
            "Exposure is read from emar (medication, event_txt). emar_detail was not used.",
            "chartevents was limited to vital-sign items at download; vitals are 24 h means before the index culture.",
            "MIMIC-IV dates are shifted per patient, so the organism-drug prior is restricted to training patients (patient-grouped five-fold target encoding inside the training set) and not by calendar time across patients. The report-time rule is applied within each patient's own history.",
            "Commensal rule: CoNS and listed commensals from blood need two separately collected blood specimens on the same or consecutive days; catheter tips need a qualifying blood isolate in the admission; CoNS from other sites are excluded; other commensals from non-blood sites are kept.",
            "First-isolate ordering is computed over non-screening isolates.",
        ],
        "cohort_attrition": att.to_dict("records"), "rule_effects": counters, "report_delay_by_specimen": delay.to_dict("records"),
        "graph_statistics": graph_stats.to_dict("records"), "validation_checks": validation.to_dict("records"),
        "proxy_task_patient_split": perf_main, "proxy_task_temporal_split": perf_temporal, "proxy_task_cv5": cv,
        "sensitivity_analyses": sens, "organism_drug_resistance_top": cell.to_dict("records"),
        "vocabulary_organisms": org_counts.to_dict("records"), "vocabulary_drugs": drug_counts.to_dict("records"),
        "exposure_events_by_drug_and_source": exp_counts.to_dict("records"), "unmapped_result_antibiotic_names": unm_med.to_dict("records"),
        "feature_names_tabular": list(Xb.columns), "feature_names_graph": ["org_drug_prior"] + list(Hg.columns),
    }

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, pd.Timestamp):
            return str(o)
        return o

    with open(os.path.join(a.out, "results_for_paper.json"), "w", encoding="utf-8") as fh:
        json.dump(clean(summary), fh, indent=1)
    with open(os.path.join(a.out, "run_log.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG))
    log("finished in {:.1f} min".format((time.time() - t_start) / 60))
    log("send this one file: " + os.path.join(a.out, "results_for_paper.json"))


if __name__ == "__main__":
    main()
