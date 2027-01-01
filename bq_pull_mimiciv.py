import gzip
import os
import sys
import time

from google.cloud import bigquery

BILLING_PROJECT = "physionet-data-517900"
OUT_DIR = r"C:\physionet\mimiciv-3.1"
SOURCE = "physionet-data.mimiciv_3_1_{module}.{table}"

VITAL_ITEMIDS = (
    220045,
    220050, 220051, 220052,
    220179, 220180, 220181,
    220210, 224690,
    223761, 223762,
    220277,
)

TABLES = [
    ("hosp", "admissions", None),
    ("hosp", "patients", None),
    ("icu", "icustays", None),
    ("hosp", "microbiologyevents", None),
    ("icu", "inputevents", None),
    ("hosp", "prescriptions", None),
    ("hosp", "emar", None),
    ("icu", "chartevents", "itemid IN ({})".format(",".join(str(i) for i in VITAL_ITEMIDS))),
]


def storage_client():
    try:
        from google.cloud import bigquery_storage
        return bigquery_storage.BigQueryReadClient()
    except Exception as exc:
        print("  storage API not available ({}), using the slower REST download".format(type(exc).__name__))
        return None


def pull(client, bqs, module, table, where):
    folder = os.path.join(OUT_DIR, module)
    os.makedirs(folder, exist_ok=True)
    final = os.path.join(folder, table + ".csv.gz")
    marker = final + ".done"
    if os.path.exists(marker):
        print("{}/{}: already complete, skipped".format(module, table))
        return
    sql = "SELECT * FROM `{}`".format(SOURCE.format(module=module, table=table))
    if where:
        sql += " WHERE " + where
    print("{}/{}: running query".format(module, table))
    rows = client.query(sql).result(page_size=50000)
    total = rows.total_rows
    part = final + ".part"
    written = 0
    started = time.time()
    with gzip.open(part, "wt", newline="", encoding="utf-8", compresslevel=4) as handle:
        first = True
        for frame in rows.to_dataframe_iterable(bqstorage_client=bqs):
            frame.to_csv(handle, index=False, header=first)
            first = False
            written += len(frame)
            print("  {:,} / {:,} rows".format(written, total), end="\r")
    if written != total:
        raise RuntimeError("{}/{}: wrote {} rows, expected {}".format(module, table, written, total))
    os.replace(part, final)
    with open(marker, "w") as handle:
        handle.write(str(written))
    print("{}/{}: {:,} rows in {:.0f} s -> {}".format(module, table, written, time.time() - started, final))


def main():
    client = bigquery.Client(project=BILLING_PROJECT)
    bqs = storage_client()
    failed = []
    for module, table, where in TABLES:
        try:
            pull(client, bqs, module, table, where)
        except Exception as exc:
            if bqs is not None:
                print("\n  storage API failed ({}), retrying with REST".format(exc))
                bqs = None
                try:
                    pull(client, bqs, module, table, where)
                    continue
                except Exception as exc2:
                    exc = exc2
            print("\n{}/{}: FAILED: {}".format(module, table, exc))
            failed.append(table)
    if failed:
        print("Not complete: {}. Run the script again to retry only these.".format(", ".join(failed)))
        sys.exit(1)
    print("All tables complete in " + OUT_DIR)


if __name__ == "__main__":
    main()
