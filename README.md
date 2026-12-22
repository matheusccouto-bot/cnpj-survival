# Will "Prime Tech Solutions" still exist in five years?

Pilot for door 1 of Prior Labs' Advent of TabPFN-4. Each company appears
once, so there is no identity for the model to memorise. The question is
how much of a company's fate was already in the name its owner chose.

## Design

- Source: Receita Federal open CNPJ data, December 2026 snapshot, from the
  official WebDAV share. Establishments partitions 1 and 2 joined against
  every Empresas partition, because the two files are not partitioned by
  the same CNPJ ranges. That makes this a pilot slice, not a random sample
  of Brazil, and the full entry should say so or use every partition.
- Cohort: head offices opened 2010-2019, sociedades and cooperativas only.
  Empresario individual (which includes MEIs), EIRELI and unipessoal stay
  out, since their legal name is or often contains a person's name.
- Label: baixada (situacao 08) within five years of opening. Inapta counts
  as not closed. Every cohort year has had its full five years.
- Features known at opening: legal name as free text, natureza juridica,
  CNAE, UF, municipio, opening year and month. Capital social and porte
  stay out, because the file is a current snapshot and a survivor's
  grown-up capital leaks the answer.
- Train cohorts open 2010-2017. The fixed 10,000-row test set opens
  2018-2019, so no company and no economic year appears on both sides.
  Training samples are nested by hash of the CNPJ.

DuckDB does the heavy work with a 700 MB memory limit and spill to disk.
The REST API receives Parquet uploaded straight from disk, with
`text_handling: "advanced"` requested explicitly and categorical columns
declared by index. No DataFrame holds the table at any point.

## Results (10,000-row test set, closure rate about 13%)

| Train rows | CNAE x UF rate | TF-IDF name only | TabPFN, no name | TabPFN, with name |
|---|---|---|---|---|
| 10,000 | AUC .5269 | .5471 | .5716 | .5665 |
| 100,000 | .5078 | .5888 | .5948 | .6231 |
| 217,879 | .5158 | .5921 | .5949 | .6192 |

Log loss for TabPFN with the name: .3842, .3772, .3801.

The name is real signal, not lookup: at 100k rows it adds about .028 AUC
over the structured columns, and a name-only TF-IDF logistic regression
reaches .589 on its own. But the TabPFN curve flattens between 100k and
218k, slightly worse at the larger size, while TF-IDF still inches up.
That is the honest risk for door 1: the interesting gain may already be
over before the millions the door wants to show off.

## Cost

Monthly usage went from 82,732 to 427,194 of 5,000,000 tokens. Text runs
cost more than the estimate (100k: 29,939 estimated, 43,496 actual),
because text processing is charged on top. A 1M-row run estimates about
2.0M tokens before text, roughly 40% of the monthly budget, so it needs
an explicit decision or a limit increase first.

## Reproduce

Input data is public: Receita Federal CNPJ open data, December 2026
snapshot, at https://dados.gov.br/dados/conjuntos-dados/cadastro-nacional-da-pessoa-juridica---cnpj
Download `Estabelecimentos1.zip`, `Estabelecimentos2.zip` and every
`Empresas*.zip` partition into `data/`, then:

```bash
uv sync
uv run python prepare.py estab 1 2
uv run python prepare.py emp 0 1 2 3 4 5 6 7 8 9
TABPFN_TOKEN=... uv run python experiment.py 10000 100000 217879
```

`experiment.py` calls the Prior Labs API and spends TabPFN tokens; the
pilot reported above cost about 344k tokens in total. Results land in
`results.json` and `results_summary.json`.

## License

Apache License 2.0. See `LICENSE`. Input data remains Receita Federal
open data under its own terms.
