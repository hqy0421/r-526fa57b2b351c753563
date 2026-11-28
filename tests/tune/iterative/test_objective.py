from fsspec.implementations.dirfs import DirFileSystem

from tune.concepts.flow import Monitor, Trial, TrialDecision, TrialJudge, TrialReport
from tune.iterative.objective import (
    IterativeObjectiveFunc,
    validate_iterative_objective,
)


class F(IterativeObjectiveFunc):
    def __init__(self):
        self.v = -10
        super().__init__()

    def copy(self) -> "F":
        return F()

    def initialize(self) -> None:
        self.v = 0

    def finalize(self) -> None:
        self.v = -10

    def load_checkpoint(self, fs: DirFileSystem) -> None:
        with fs.open("x", "r") as f:
            self.v = int(f.read())

    def save_checkpoint(self, fs: DirFileSystem) -> None:
        with fs.open("x", "w") as f:
            f.write(str(self.v))

    def run_single_iteration(self) -> TrialReport:
        self.v += 1
        return TrialReport(self.current_trial, self.v, metadata={"d": 4})

    def generate_sort_metric(self, value: float) -> float:
        return -value


class J(TrialJudge):
    def __init__(self, schedule):
        super().__init__()
        self.schedule = schedule

    def can_accept(self, trial: Trial) -> bool:
        return True

    def get_budget(self, trial: Trial, rung: int) -> float:
        return float(self.schedule[rung]) if rung < len(self.schedule) else 0.0

    def judge(self, report: TrialReport) -> TrialDecision:
        self.report = report
        return TrialDecision(
            report,
            budget=0,  # stop at each rung
            should_checkpoint=True,
            metadata={"x": 1},
        )


class M(Monitor):
    def __init__(self):
        self._reports = []

    def on_report(self, report: TrialReport) -> None:
        return self._reports.append(report)


class NaNF(IterativeObjectiveFunc):
    """Generates a NaN metric on the second iteration of every rung"""

    def __init__(self):
        super().__init__()
        self.n_iterations = 0

    def copy(self) -> "NaNF":
        return NaNF()

    def run_single_iteration(self) -> TrialReport:
        self.n_iterations += 1
        metric = float("nan") if self.n_iterations == 2 else 1.0
        return TrialReport(self.current_trial, metric=metric)


class ZeroCostF(IterativeObjectiveFunc):
    """Generates reports with the given costs cyclically"""

    def __init__(self, costs, no_progress_patience=1):
        super().__init__(no_progress_patience=no_progress_patience)
        self._costs = costs
        self.n_iterations = 0

    def copy(self) -> "ZeroCostF":
        return ZeroCostF(self._costs)

    def run_single_iteration(self) -> TrialReport:
        cost = self._costs[self.n_iterations % len(self._costs)]
        self.n_iterations += 1
        return TrialReport(self.current_trial, metric=1.0, cost=cost)


def test_objective_func(tmpdir):
    fs = DirFileSystem(str(tmpdir))
    j = J([3, 3, 2])
    f = F().copy()
    t = Trial("abc", {"a": 1})
    f.run(t, judge=j, checkpoint_basedir_fs=fs)
    assert -10 == f.v
    f.run(t, judge=j, checkpoint_basedir_fs=fs)
    assert -10 == f.v
    assert 6.0 == j.report.metric
    assert -6.0 == j.report.sort_metric
    f.run(t, judge=j, checkpoint_basedir_fs=fs)
    assert -10 == f.v
    assert 8.0 == j.report.metric
    assert -8.0 == j.report.sort_metric


def test_validator():
    m = M()
    for cont in [True, False]:
        validate_iterative_objective(
            F(),
            Trial("abc", {"a": 1}),
            [3, 3, 2],
            lambda reports: [-3.0, -6.0, -8.0] == [x.sort_metric for x in reports],
            continuous=cont,
            monitor=m,
        )
    assert 6 == len(m._reports)


def test_run_single_rung_invalid(tmpdir):
    # an invalid observation ends the rung immediately instead of
    # consuming the entire budget
    fs = DirFileSystem(str(tmpdir))
    j = J([10, 10])
    f = NaNF()
    f.run(Trial("abc", {"a": 1}), judge=j, checkpoint_basedir_fs=fs)
    assert 2 == f.n_iterations
    assert 2.0 == j.report.cost
    assert not j.report.is_valid


def test_run_single_rung_no_progress(tmpdir):
    fs = DirFileSystem(str(tmpdir))
    j = J([10])

    # normal case: iterations accumulate cost until the budget is met
    f = ZeroCostF([1.0])
    f.run(Trial("a", {"a": 1}), judge=j, checkpoint_basedir_fs=fs)
    assert 10 == f.n_iterations
    assert 10.0 == j.report.cost

    # reports consuming no valid resource end the rung after
    # `no_progress_patience` consecutive iterations (default 1)
    f = ZeroCostF([0.0])
    f.run(Trial("b", {"a": 1}), judge=j, checkpoint_basedir_fs=fs)
    assert 1 == f.n_iterations
    assert 0.0 == j.report.cost

    # the patience is configurable
    f = ZeroCostF([0.0], no_progress_patience=5)
    f.run(Trial("c", {"a": 1}), judge=j, checkpoint_basedir_fs=fs)
    assert 5 == f.n_iterations

    # the counter resets when an iteration makes progress
    f = ZeroCostF([0.0, 1.0, 0.0, 0.0], no_progress_patience=2)
    f.run(Trial("d", {"a": 1}), judge=j, checkpoint_basedir_fs=fs)
    assert 4 == f.n_iterations
    assert 1.0 == j.report.cost
