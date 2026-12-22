"""Build the cohort table from Receita Federal zips, one partition at a time.

DuckDB does the heavy work with a hard memory limit and spill to disk.
Only the reduced Parquet survives; raw zips and CSVs are deleted per partition.
"""

import subprocess
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).parent
DATA = ROOT / "data"

# Sociedades and cooperativas only. Empresario individual (2135, which
# includes MEIs), EIRELI and unipessoal stay out: their legal name is or
# often contains a person's name.
BUSINESS_NATURES = (
    "2046", "2054", "2062", "2070", "2089", "2097", "2143",
    "2232", "2240", "2259", "2267", "2348",
)

ESTAB_COLS = {
    "cnpj_basico": "VARCHAR", "ordem": "VARCHAR", "dv": "VARCHAR",
    "matriz": "VARCHAR", "nome_fantasia": "VARCHAR", "situacao": "VARCHAR",
    "data_situacao": "VARCHAR", "motivo": "VARCHAR", "cidade_ext": "VARCHAR",
    "pais": "VARCHAR", "data_inicio": "VARCHAR", "cnae": "VARCHAR",
    "cnae_sec": "VARCHAR", "tipo_logr": "VARCHAR", "logradouro": "VARCHAR",
    "numero": "VARCHAR", "complemento": "VARCHAR", "bairro": "VARCHAR",
    "cep": "VARCHAR", "uf": "VARCHAR", "municipio": "VARCHAR",
    "ddd1": "VARCHAR", "tel1": "VARCHAR", "ddd2": "VARCHAR", "tel2": "VARCHAR",
    "ddd_fax": "VARCHAR", "fax": "VARCHAR", "email": "VARCHAR",
    "sit_especial": "VARCHAR", "data_sit_especial": "VARCHAR",
}
EMP_COLS = {
    "cnpj_basico": "VARCHAR", "razao_social": "VARCHAR", "natureza": "VARCHAR",
    "qualificacao": "VARCHAR", "capital": "VARCHAR", "porte": "VARCHAR",
    "ente": "VARCHAR",
}


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET memory_limit='700MB'")
    con.execute("SET threads=2")
    con.execute(f"SET temp_directory='{ROOT / 'duck_tmp'}'")
    con.execute("SET preserve_insertion_order=false")
    return con


def read_csv(path: Path, cols: dict[str, str]) -> str:
    spec = ", ".join(f"'{k}': '{v}'" for k, v in cols.items())
    return (
        f"read_csv('{path}', header=false, delim=';', quote='\"', "
        f"columns={{{spec}}}, ignore_errors=true)"
    )


def unzip_one(zip_path: Path) -> Path:
    out = zip_path.with_suffix(".csv")
    with out.open("wb") as fh:
        unzip = subprocess.Popen(["unzip", "-p", str(zip_path)], stdout=subprocess.PIPE)  # noqa: S603
        subprocess.run(["iconv", "-f", "WINDOWS-1252", "-t", "UTF-8//IGNORE"],  # noqa: S603
                       stdin=unzip.stdout, stdout=fh, check=True)
        unzip.wait()
    return out


def establishments(part: str) -> None:
    con = connect()
    csv = unzip_one(DATA / f"Estabelecimentos{part}.zip")
    con.execute(f"""
        COPY (
          SELECT cnpj_basico, situacao, data_situacao, data_inicio, cnae,
                 uf, municipio
          FROM {read_csv(csv, ESTAB_COLS)}
          WHERE matriz = '1'
            AND data_inicio BETWEEN '20100101' AND '20201231'
            AND uf IS NOT NULL AND cnae IS NOT NULL
        ) TO '{DATA / f"estab{part}.parquet"}' (FORMAT PARQUET)
    """)  # noqa: S608
    csv.unlink()
    (DATA / f"Estabelecimentos{part}.zip").unlink()
    n = con.execute(f"SELECT count(*) FROM '{DATA / f'estab{part}.parquet'}'").fetchone()
    print("estab", part, n[0] if n else 0, flush=True)


def companies(part: str) -> None:
    # Partitions of the two files do not line up by CNPJ, so every
    # Empresas partition joins against the establishments we kept.
    con = connect()
    csv = unzip_one(DATA / f"Empresas{part}.zip")
    natures = ", ".join(f"'{n}'" for n in BUSINESS_NATURES)
    con.execute(f"""
        COPY (
          SELECT e.cnpj_basico, e.razao_social AS name, e.natureza,
                 s.situacao, s.data_situacao, s.data_inicio, s.cnae, s.uf,
                 s.municipio
          FROM {read_csv(csv, EMP_COLS)} e
          JOIN read_parquet('{DATA}/estab*.parquet') s USING (cnpj_basico)
          WHERE e.natureza IN ({natures}) AND e.razao_social IS NOT NULL
        ) TO '{DATA / f"cohort_emp{part}.parquet"}' (FORMAT PARQUET)
    """)  # noqa: S608
    csv.unlink()
    (DATA / f"Empresas{part}.zip").unlink()
    n = con.execute(
        f"SELECT count(*) FROM '{DATA / f'cohort_emp{part}.parquet'}'").fetchone()
    print("emp", part, n[0] if n else 0, flush=True)


if __name__ == "__main__":
    kind, *parts = sys.argv[1:]
    for part in parts:
        (establishments if kind == "estab" else companies)(part)
