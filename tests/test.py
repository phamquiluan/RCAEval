"""Tests."""
import os
import shutil
from os import path
import subprocess
import pytest

from typing import Callable
import numpy as np
import pandas as pd
import pytest
import tempfile


def test_rq2_script():
    command = ["python", "main.py", "--method", "baro", "--dataset", "online-boutique", "--test"]
    result = subprocess.run(command, capture_output=True, text=True)

    # Check if the script ran successfully
    assert result.returncode == 0, f"Script failed with return code {result.returncode}\nOutput: {result.stdout}\nError: {result.stderr}"


class _Response:
    """A stand-in for the response of requests.get(..., stream=True)."""

    def __init__(self, status_code, body, headers=None):
        self.status_code, self.body, self.text = status_code, body, body.decode()
        self.headers = {"content-length": str(len(body)), **(headers or {})}

    def iter_content(self, block_size):
        yield self.body

    def close(self):
        pass


def _serve(monkeypatch, responses):
    """Make download_data get these responses in turn. Returns the list of waits between tries."""
    import RCAEval.utility as utility

    waits = []
    monkeypatch.setattr(utility.requests, "get", lambda url, **kwargs: responses.pop(0))
    monkeypatch.setattr(utility.time, "sleep", waits.append)
    return waits


def test_a_rate_limited_download_is_tried_again(monkeypatch, tmp_path):
    from RCAEval.utility import download_data

    refused = _Response(429, b"<html>Too Many Requests</html>", {"Retry-After": "59", "content-type": "text/html"})
    waits = _serve(monkeypatch, [refused, _Response(503, b"busy"), _Response(200, b"PK-the-archive")])
    download_data("https://example.org/data.zip", str(tmp_path / "data.zip"))
    assert (tmp_path / "data.zip").read_bytes() == b"PK-the-archive"
    assert waits == [60, 20]  # what the server asked for, then the default for a second try


@pytest.mark.parametrize("status, tries", [(429, 5), (200, 5), (404, 1)])
def test_a_failed_download_does_not_save_the_error_page(monkeypatch, tmp_path, status, tries):
    # saved under the archive's name, the page made the caller stop with "File is not a zip file"
    import requests
    from RCAEval.utility import download_data

    pages = [_Response(status, b"<html>Sorry, not now</html>", {"content-type": "text/html"}) for _ in range(5)]
    waits = _serve(monkeypatch, pages)
    with pytest.raises(requests.HTTPError, match="Sorry, not now"):
        download_data("https://example.org/data.zip", str(tmp_path / "data.zip"))
    assert len(waits) == tries - 1 and not (tmp_path / "data.zip").exists()


def test_multi_source():
    import pandas as pd
    from RCAEval.e2e import mmbaro, mmcirca
    from RCAEval.utility import download_multi_source_sample

    download_multi_source_sample()

    data_dir = path.join("data", "multi-source-data")
    data = {
        "metric": pd.read_csv(path.join(data_dir, "metrics.csv")),
        "logts": pd.read_csv(path.join(data_dir, "logts.csv")),
        "tracets_err": pd.read_csv(path.join(data_dir, "tracets_err.csv")),
        "tracets_lat": pd.read_csv(path.join(data_dir, "tracets_lat.csv")),
    }
    with open(path.join(data_dir, "inject_time.txt")) as f:
        inject_time = int(f.read().strip())

    for func in (mmbaro, mmcirca):
        ranks = func(data, inject_time, dataset="re2-ob")["ranks"]
        assert len(ranks) > 0, f"{func.__name__} returned no ranks"
        print(f"{func.__name__} top 5 root causes:", ranks[:5])


def test_basic():
    # You can put the code here to a file named test.py
    from RCAEval.e2e.baro import baro
    from RCAEval.utility import download_data, read_data

    # download a sample data to data.csv
    download_data()

    # read data from data.csv
    data = read_data("data.csv")
    anomaly_detected_timestamp = 1692569339

    # perform root cause analysis
    root_causes = baro(data, anomaly_detected_timestamp)["ranks"]

    # print the top 5 root causes
    print("Top 5 root causes:", root_causes[:5])