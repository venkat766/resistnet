import gzip, os, sys, time
from google.cloud import bigquery

BILLING_PROJECT = "physionet-data-517900"
OUT_DIR = r"C:\physionet\eicu-crd-2.0"
SOURCE = "physionet-data.eicu_crd.{table}"

LAB_NAMES = ("WBC x 1000", "-bands", "-polys", "-lymphs", "creatinine", "BUN",
             "bicarbonate", "lactate", "albumin", "total bilirubin",
             "platelets x 1000", "Hgb", "glucose", "sodium", "potassium",
             "chloride", "pH", "paO2", "paCO2", "FiO2")

TABLES = [
    ("patient", "patient", None),
    ("microlab", "microlab", None),
    ("admissiondx", "admissiondx", None),
    ("apachepatientresult", "apachepatientresult", None),
    ("infusiondrug", "infusiondrug", None),
]
for i, name in enumerate(LAB_NAMES):
    TABLES.append(("lab_%02d" % i, "lab", "labname = '%s'" % name))


def storage_client():
    try:
        from google.cloud import bigquery_storage
        return bigquery_storage.BigQueryReadClient()
    except Exception as exc:
        print("  storage API unavailable (%s), using REST" % type(exc).__name__)
        return None


def pull(client, bqs, out_name, table, where):
    os.makedirs(OUT_DIR, exist_ok=True)
    final = os.path.join(OUT_DIR, out_name + ".csv.gz")
    marker = final + ".done"
    if os.path.exists(marker):
        print("%s: already complete, skipped" % out_name)
        return
    sql = "SELECT * FROM `%s`" % SOURCE.format(table=table)
    if where:
        sql += " WHERE " + where
    print("%s: running query" % out_name)
    rows = client.query(sql).result(page_size=20000, timeout=7200)
    total = rows.total_rows
    part = final + ".part"
    written = 0
    started = time.time()
    with gzip.open(part, "wt", newline="", encoding="utf-8", compresslevel=4) as h:
        first = True
        for frame in rows.to_dataframe_iterable(bqstorage_client=bqs):
            frame.to_csv(h, index=False, header=first)
            first = False
            written += len(frame)
            print("  %d / %d rows" % (written, total), end="\r")
    if written != total:
        raise RuntimeError("%s: wrote %d rows, expected %d" % (out_name, written, total))
    os.replace(part, final)
    open(marker, "w").write(str(written))
    print("%s: %d rows in %.0f s -> %s" % (out_name, written, time.time() - started, final))


def main():
    client = bigquery.Client(project=BILLING_PROJECT)
    bqs = storage_client()
    failed = []
    for out_name, table, where in TABLES:
        done = False
        for attempt in (1, 2, 3):
            try:
                pull(client, bqs, out_name, table, where)
                done = True
                break
            except Exception as exc:
                print("\n%s: attempt %d failed: %s" % (out_name, attempt, exc))
                time.sleep(15)
        if not done:
            failed.append(out_name)
    if failed:
        print("Not complete: %s. Rerun to retry only these." % ", ".join(failed))
        sys.exit(1)
    print("All tables complete in " + OUT_DIR)


main()

