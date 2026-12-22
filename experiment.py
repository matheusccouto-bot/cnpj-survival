"""Scaling pilot: TabPFN-4 over REST versus honest baselines.

Cohort: head offices opened 2010-2019, sociedades and cooperativas only.
Label: baixada (situacao 08) within five years of opening. Inapta counts
as not closed, which is stated rather than hidden. Train cohorts open
2010-2017, the fixed test set opens 2018-2019, so no company, and no
economic year, appears on both sides.
"""

import json
import sys
import time
from typing import Any

import duckdb
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from prepare import DATA, connect
from prior_rest import Prior

FEATURES = ["name", "natureza", "cnae", "uf", "municipio", "open_year", "open_month"]
TEST_ROWS = 10_000
BUDGET_STOP = 600_000  # tokens for one run; beyond this, ask first


def base_query() -> str:
    return f"""
      SELECT name, natureza, cnae, uf, municipio,
             CAST(substr(data_inicio, 1, 4) AS INTEGER) AS open_year,
             CAST(substr(data_inicio, 5, 2) AS INTEGER) AS open_month,
             CAST(situacao = '08'
                  AND strptime(data_situacao, '%Y%m%d')
                      <= strptime(data_inicio, '%Y%m%d') + INTERVAL 5 YEAR
                  AS INTEGER) AS y,
             cnpj_basico
      FROM read_parquet('{DATA}/cohort_emp*.parquet')
      WHERE situacao IN ('02', '03', '04', '08')
        AND try_strptime(data_inicio, '%Y%m%d') IS NOT NULL
        AND try_strptime(data_situacao, '%Y%m%d') IS NOT NULL
        AND length(trim(name)) > 2
    """  # noqa: S608


def write_split(con: duckdb.DuckDBPyConnection, name: str, where: str,
                limit: int, cols: list[str]) -> int:
    con.execute(f"""
        COPY (SELECT {", ".join(cols)}, y FROM ({base_query()})
              WHERE {where} ORDER BY hash(cnpj_basico) LIMIT {limit})
        TO '{DATA / f"{name}.parquet"}' (FORMAT PARQUET)
    """)  # noqa: S608
    row = con.execute(f"SELECT count(*) FROM '{DATA / f'{name}.parquet'}'").fetchone()
    return int(row[0]) if row else 0


def split_xy(con: duckdb.DuckDBPyConnection, name: str, cols: list[str]) -> None:
    con.execute(f"""COPY (SELECT {", ".join(cols)} FROM '{DATA / f"{name}.parquet"}')
                    TO '{DATA / f"{name}_x.parquet"}' (FORMAT PARQUET)""")  # noqa: S608
    con.execute(f"""COPY (SELECT y FROM '{DATA / f"{name}.parquet"}')
                    TO '{DATA / f"{name}_y.parquet"}' (FORMAT PARQUET)""")  # noqa: S608


def labels(con: duckdb.DuckDBPyConnection, name: str) -> np.ndarray:
    rows = con.execute(f"SELECT y FROM '{DATA / f'{name}.parquet'}'").fetchall()
    return np.array([r[0] for r in rows])


def scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"auc": round(float(roc_auc_score(y, p)), 4),
            "log_loss": round(float(log_loss(y, p)), 4)}


def baselines(con: duckdb.DuckDBPyConnection, train: str) -> dict[str, Any]:
    # Smoothed closure rate per CNAE division x UF, computed in DuckDB.
    rows = con.execute(f"""
        WITH rates AS (
          SELECT substr(cnae,1,2) AS d, uf,
                 (sum(y) + 10 * (SELECT avg(y) FROM '{DATA / f"{train}.parquet"}')) / (count(*) + 10) AS p
          FROM '{DATA / f"{train}.parquet"}' GROUP BY d, uf),
        overall AS (SELECT avg(y) AS p FROM '{DATA / f"{train}.parquet"}')
        SELECT coalesce(r.p, o.p) FROM '{DATA / "test.parquet"}' t
        LEFT JOIN rates r ON substr(t.cnae,1,2) = r.d AND t.uf = r.uf
        CROSS JOIN overall o
    """).fetchall()  # noqa: S608
    y_test = labels(con, "test")
    out: dict[str, Any] = {"rate_cnae_uf": scores(y_test, np.array([r[0] for r in rows]))}

    tr = con.execute(
        f"SELECT name, y FROM '{DATA / f'{train}.parquet'}'").fetchall()
    te = con.execute(f"SELECT name FROM '{DATA / 'test.parquet'}'").fetchall()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                          max_features=20_000, sublinear_tf=True, min_df=3)
    x_tr = vec.fit_transform([r[0] for r in tr])
    clf = LogisticRegression(C=1.0, max_iter=200, solver="liblinear")
    clf.fit(x_tr, np.array([r[1] for r in tr]))
    out["tfidf_name_logreg"] = scores(
        y_test, clf.predict_proba(vec.transform([r[0] for r in te]))[:, 1])
    return out


def tabpfn(prior: Prior, con: duckdb.DuckDBPyConnection, train: str,
           cols: list[str], tag: str) -> dict[str, Any]:
    split_xy(con, train, cols)
    # Test X in the same column shape, without the label.
    con.execute(f"""COPY (SELECT {", ".join(cols)} FROM '{DATA / "test.parquet"}')
                    TO '{DATA / f"test_{tag}_x.parquet"}' (FORMAT PARQUET)""")  # noqa: S608
    n_train = int(con.execute(
        f"SELECT count(*) FROM '{DATA / f'{train}.parquet'}'").fetchone()[0])
    cost = prior.estimate(n_train, TEST_ROWS, len(cols), n_estimators=4)
    print(f"{tag} n={n_train} estimated_tokens={cost}", flush=True)
    if cost > BUDGET_STOP:
        return {"skipped_estimated_tokens": cost}
    before = prior.usage()["monthly_tokens_used"]
    started = time.time()
    result = prior.fit_predict(
        DATA / f"{train}_x.parquet", DATA / f"{train}_y.parquet",
        DATA / f"test_{tag}_x.parquet",
        categorical=[i for i, c in enumerate(cols)
                     if c in ("natureza", "cnae", "uf", "municipio")],
        n_estimators=4, text="name" in cols)
    after = prior.usage()["monthly_tokens_used"]
    probs = np.array(result["prediction"], dtype=float)
    classes = result.get("metadata", {}).get("classes") or [0, 1]
    p = probs[:, list(classes).index(1)] if probs.ndim == 2 else probs
    return {**scores(labels(con, "test"), p),
            "estimated_tokens": cost, "actual_tokens": after - before,
            "seconds": round(time.time() - started, 1),
            "classes": classes, "metadata": result.get("metadata")}


def main() -> None:
    con = connect()
    prior = Prior()
    print("usage_before", prior.usage(), flush=True)
    counts = con.execute(f"""
        SELECT open_year, count(*), round(avg(y),4) FROM ({base_query()})
        GROUP BY open_year ORDER BY open_year""").fetchall()  # noqa: S608
    print("cohort_by_year", counts, flush=True)
    write_split(con, "test", "open_year IN (2018, 2019)", TEST_ROWS, FEATURES)

    results: dict[str, Any] = {}
    for n in [int(a) for a in sys.argv[1:]]:
        train = f"train{n}"
        got = write_split(con, train, "open_year BETWEEN 2010 AND 2017", n, FEATURES)
        print(f"=== n={got}", flush=True)
        results[str(n)] = {
            "rows": got,
            "baselines": baselines(con, train),
            "tabpfn_with_name": tabpfn(prior, con, train, FEATURES, f"n{n}name"),
            "tabpfn_without_name": tabpfn(
                prior, con, train, FEATURES[1:], f"n{n}noname"),
        }
        print(json.dumps(results[str(n)], default=str), flush=True)
        (DATA.parent / "results.json").write_text(
            json.dumps(results, indent=2, default=str) + "\n")
    print("usage_after", prior.usage(), flush=True)


if __name__ == "__main__":
    main()
