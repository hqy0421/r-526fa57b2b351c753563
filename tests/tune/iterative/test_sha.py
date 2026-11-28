import math
from typing import Any, Dict, Iterable

from fugue import FugueWorkflow

from tune import optimize_by_hyperband, optimize_by_sha
from tune._utils import from_base64
from tune.concepts.dataset import TuneDatasetBuilder
from tune.concepts.flow import TrialReport
from tune.concepts.space import Grid, Space
from tune.constants import TUNE_REPORT, TUNE_REPORT_METRIC, TUNE_REPORT_VALID
from tune.iterative.objective import IterativeObjectiveFunc


class F(IterativeObjectiveFunc):
    def __init__(self):
        super().__init__()
        self._it = 0
        self._all = [
            [9, 3, 1, 1],
            [8, 6, 5, 5],
            [8, 5, 4, 3],
            [7, 4, 3, 4],
        ]

    def save_checkpoint(self, fs):
        with fs.open("x", "w") as f:
            f.write(str(self._it))

    def load_checkpoint(self, fs):
        with fs.open("x", "r") as f:
            self._it = int(f.read())

    def run_single_iteration(self):
        trial = self.current_trial
        metric = self._all[trial.params.simple_value["a"]][self._it]
        self._it += 1
        return TrialReport(trial, metric=metric)

    def copy(self):
        return F()


def test_sha(tmpdir):
    def assert_metric(df: Iterable[Dict[str, Any]], metric: float, ct: int) -> None:
        n = 0
        for row in df:
            assert row[TUNE_REPORT_METRIC] == metric
            n += 1
        assert n == ct

    space = Space(a=Grid(0, 1, 2, 3))
    dag = FugueWorkflow()
    dataset = TuneDatasetBuilder(space, str(tmpdir)).build(dag)
    obj = F()
    res = optimize_by_sha(
        obj,
        dataset,
        plan=[[1.0, 3], [1.0, 2], [1.0, 1], [1.0, 1]],
        checkpoint_path=str(tmpdir),
    )
    res.result().output(assert_metric, dict(metric=4.0, ct=1))

    res = optimize_by_sha(
        obj,
        dataset,
        plan=[[2.0, 2], [1.0, 1], [1.0, 1]],
        checkpoint_path=str(tmpdir),
    )
    res.result().output(assert_metric, dict(metric=1.0, ct=1))
    dag.run()


def test_sha_with_invalid(tmpdir):
    def assert_valid(df: Iterable[Dict[str, Any]], ct: int) -> None:
        n = 0
        for row in df:
            # failed records are not exported as candidates
            assert row[TUNE_REPORT_VALID]
            assert math.isfinite(row[TUNE_REPORT_METRIC])
            report = from_base64(row[TUNE_REPORT])
            assert 1 != report.trial.params.simple_value["a"]
            n += 1
        assert n == ct

    def assert_best(df: Iterable[Dict[str, Any]]) -> None:
        rows = list(df)
        assert 1 == len(rows)
        assert 1.0 == rows[0][TUNE_REPORT_METRIC]

    space = Space(a=Grid(0, 1, 2, 3))
    dag = FugueWorkflow()
    dataset = TuneDatasetBuilder(space, str(tmpdir)).build(dag, shuffle=False)
    res = optimize_by_sha(
        FNan(),
        dataset,
        plan=[[1.0, 3], [1.0, 1]],
        checkpoint_path=str(tmpdir),
    )
    # the trial diverging at the first rung can't occupy a slot of
    # the next rung, the remaining trials are compared as planned
    res.result().output(assert_valid, dict(ct=3))
    res.result(1).output(assert_best)
    dag.run()


class FNan(IterativeObjectiveFunc):
    """The trial with ``a == 1`` diverges (NaN) at the first rung"""

    def __init__(self):
        super().__init__()
        self._it = 0
        self._all = [
            [9, 1],
            [float("nan"), 8],
            [8, 5],
            [7, 4],
        ]

    def save_checkpoint(self, fs):
        with fs.open("x", "w") as f:
            f.write(str(self._it))

    def load_checkpoint(self, fs):
        with fs.open("x", "r") as f:
            self._it = int(f.read())

    def run_single_iteration(self):
        trial = self.current_trial
        metric = self._all[trial.params.simple_value["a"]][self._it]
        self._it += 1
        return TrialReport(trial, metric=metric)

    def copy(self):
        return FNan()


def test_hyperband(tmpdir):
    def assert_metric(df: Iterable[Dict[str, Any]], metric: float, ct: int) -> None:
        n = 0
        for row in df:
            if metric > 0:
                assert row[TUNE_REPORT_METRIC] == metric
            n += 1
        assert n == ct

    space = Space(a=Grid(0, 1, 2, 3))
    dag = FugueWorkflow()
    dataset = TuneDatasetBuilder(space, str(tmpdir)).build(dag)
    obj = F()
    res = optimize_by_hyperband(
        obj,
        dataset,
        plans=[
            [[1.0, 3], [1.0, 2], [1.0, 1], [1.0, 1]],
            [[2.0, 2], [1.0, 1], [1.0, 1]],
        ],
        checkpoint_path=str(tmpdir),
    )
    res.result().output(assert_metric, dict(metric=0.0, ct=2))
    res.result(1).output(assert_metric, dict(metric=1.0, ct=1))
    dag.run()
