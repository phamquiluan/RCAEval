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


def test_rcd():
    command = ["python", "main.py", "--method", "rcd", "--dataset", "online-boutique", "--test"]
    result = subprocess.run(command, capture_output=True, text=True)

    # Check if the script ran successfully
    assert result.returncode == 0, f"Script failed with return code {result.returncode}\nOutput: {result.stdout}\nError: {result.stderr}"


def test_ht():
    command = ["python", "main.py", "--method", "ht", "--dataset", "online-boutique", "--test"]
    result = subprocess.run(command, capture_output=True, text=True)

    # Check if the script ran successfully
    assert result.returncode == 0, f"Script failed with return code {result.returncode}\nOutput: {result.stdout}\nError: {result.stderr}"


def test_ht_leaves_enough_stack_for_openblas():
    # PyRCA starts a JVM, which used to cut the main thread's stack so far that
    # a threaded matrix inverse segfaulted. Whether test_ht hit it depended on
    # the machine; a 300x300 inverse on 4 threads hits it every time.
    code = """
import numpy as np, pandas as pd
from RCAEval.e2e import ht
rng = np.random.RandomState(0)
data = pd.DataFrame(rng.rand(40, 3), columns=["a_cpu", "b_cpu", "c_cpu"])
data["time"] = range(40)
ht(data, inject_time=20)
np.linalg.inv(rng.rand(300, 300) + 300 * np.eye(300))
"""
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "4"}
    result = subprocess.run(["python", "-c", code], capture_output=True, text=True, env=env)
    assert result.returncode == 0, f"return code {result.returncode}\nError: {result.stderr}"


def test_e_diagnosis():
    command = ["python", "main.py", "--method", "e_diagnosis", "--dataset", "online-boutique", "--test"]
    result = subprocess.run(command, capture_output=True, text=True)

    # Check if the script ran successfully
    assert result.returncode == 0, f"Script failed with return code {result.returncode}\nOutput: {result.stdout}\nError: {result.stderr}"
