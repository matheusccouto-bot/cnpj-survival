"""TabPFN-4 over the REST API, uploading Parquet straight from disk.

The SDK wants a DataFrame, which puts the table in memory. Here DuckDB
writes the Parquet and httpx streams the file to the signed URL, so the
same code path works at 10k rows and at millions.
"""

import os
import time
from pathlib import Path
from typing import Any

import httpx

BASE = "https://api.priorlabs.ai"


class Prior:
    def __init__(self) -> None:
        self.client = httpx.Client(
            base_url=BASE,
            timeout=httpx.Timeout(3600.0, connect=30.0),
            headers={"Authorization": f"Bearer {os.environ['TABPFN_TOKEN']}"},
            follow_redirects=True,
        )
        # Signed URLs are their own credential; the bearer must not reach GCS.
        self.storage = httpx.Client(timeout=httpx.Timeout(3600.0, connect=30.0))

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        r = self.client.post(path, json=payload)
        if r.status_code >= 400:
            msg = f"{path} -> {r.status_code}: {r.text[:500]}"
            raise RuntimeError(msg)
        return r.json()

    def usage(self) -> dict[str, Any]:
        return self.post("/get_api_usage/", {})

    def estimate(self, train_rows: int, test_rows: int, cols: int,
                 n_estimators: int = 4) -> int:
        r = self.post("/tabpfn/estimate_cost", {
            "train_rows": train_rows, "test_rows": test_rows,
            "raw_columns": cols, "model_version": "v4",
            "operation": "predict", "n_estimators": n_estimators,
        })
        return int(r["estimated_cost"])

    def _put(self, path: Path, info: dict[str, Any]) -> None:
        urls = info["signed_urls"]
        if len(urls) != 1:
            msg = f"expected one signed URL, got {len(urls)}"
            raise RuntimeError(msg)
        with path.open("rb") as fh:
            r = self.storage.put(urls[0], content=fh,
                                 headers=info["required_headers"])
        if r.status_code != 200:
            msg = f"upload {path.name} -> {r.status_code}: {r.text[:300]}"
            raise RuntimeError(msg)

    @staticmethod
    def _info(path: Path) -> dict[str, Any]:
        return {"format": "parquet", "size_bytes": path.stat().st_size}

    def fit_predict(self, x_train: Path, y_train: Path, x_test: Path, *,
                    categorical: list[int], n_estimators: int = 4,
                    text: bool = True) -> dict[str, Any]:
        prep = self.post("/tabpfn/prepare_train_set_upload", {
            "x_train_info": self._info(x_train),
            "y_train_info": self._info(y_train),
            "description": "cnpj-survival pilot",
        })
        self._put(x_train, prep["x_train_info"])
        self._put(y_train, prep["y_train_info"])

        task = {
            "task": "classification",
            "tabpfn_config": {
                "model_path": "v4_default",
                "n_estimators": n_estimators,
                "categorical_features_indices": categorical,
                "random_state": 42,
            },
        }
        fit = self.post("/tabpfn/fit", {
            "train_set_upload_id": prep["train_set_upload_id"],
            "task_config": task,
            "tabpfn_systems": ["preprocessing", "text"] if text else ["preprocessing"],
            "text_handling": "advanced",
        })
        fitted = fit["fitted_train_set_id"]
        while fit.get("status") != "completed":
            time.sleep(5)
            fit = self.post("/tabpfn/get_fit_status",
                            {"fitted_train_set_id": fitted})
            if fit.get("status") == "failed":
                msg = f"fit failed: {fit}"
                raise RuntimeError(msg)

        prep_test = self.post("/tabpfn/prepare_test_set_upload", {
            "fitted_train_set_id": fitted,
            "x_test_info": self._info(x_test),
        })
        self._put(x_test, prep_test["x_test_info"])
        pred_task = {**task, "predict_params": {"output_type": "probas"}}
        result = self.post("/tabpfn/predict", {
            "fitted_train_set_id": fitted,
            "test_set_upload_id": prep_test["test_set_upload_id"],
            "task_config": pred_task,
        })
        # Large predictions may come back pending or as a download URL.
        while "prediction" not in result or result.get("prediction") is None:
            if result.get("status") == "failed":
                msg = f"predict failed: {result}"
                raise RuntimeError(msg)
            time.sleep(5)
            result = self.post("/tabpfn/get_predict_result", {
                "fitted_test_set_id": result["fitted_test_set_id"],
            })
        return result
