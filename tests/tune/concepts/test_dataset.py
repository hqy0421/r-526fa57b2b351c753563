import json

from fugue import (
    ArrayDataFrame,
    DataFrame,
    FugueWorkflow,
    NativeExecutionEngine,
    WorkflowDataFrames,
)
import cloudpickle

import fugue
from tune._utils.serialization import from_base64

from tune.constants import (
    TUNE_DATASET_DF_PREFIX,
    TUNE_DATASET_PARAMS_PREFIX,
    TUNE_DATASET_TRIALS,
    TUNE_REPORT_ADD_SCHEMA,
    TUNE_REPORT_ID,
    TUNE_REPORT_METRIC,
    TUNE_REPORT_VALID,
    TUNE_TEMP_PATH,
)
from tune.concepts.dataset import (
    StudyResult,
    TuneDatasetBuilder,
    _to_trail_row,
    TuneDataset,
)
from tune.concepts.space import Grid, Rand
from tune.concepts.space.spaces import Space
from tune.concepts.flow import Trial, TrialReport


def test_builder(tmpdir):
    space = Space(a=1, b=2, c=Grid(2, 3))
    builder = TuneDatasetBuilder(space, str(tmpdir))

    def assert_count(df: DataFrame, n: int, schema=None) -> None:
        assert len(df.as_array()) == n
        if schema is not None:
            assert df.schema == schema

    # test to_space
    with FugueWorkflow() as dag:
        df = builder.build(dag).data
        df.show()
    dag.run()

    df1 = ArrayDataFrame([[0, 1], [1, 1], [0, 2]], "a:int,b:int")

    # test single df
    with FugueWorkflow() as dag:
        builder.add_dfs(WorkflowDataFrames(x=dag.df(df1)))
        dataset = builder.build(dag)
        assert ["x"] == dataset.dfs
        assert [] == dataset.keys
        df = dataset.data
        df.show()
        df.output(
            assert_count,
            params=dict(n=2, schema=f"__tune_df__x:str,{TUNE_DATASET_TRIALS}:str"),
        )
    dag.run()

    space = Space(b=Rand(0, 1), a=1, c=Grid(2, 3), d=Grid("a", "b"))
    df2 = ArrayDataFrame([[0, 1], [1, 1], [3, 2]], "a:int,bb:int")
    df3 = ArrayDataFrame([[10, 1], [11, 1], [10, 2]], "a:int,c:int")
    builder = TuneDatasetBuilder(space)
    engine = NativeExecutionEngine(conf={TUNE_TEMP_PATH: str(tmpdir)})

    # test multiple dfs, batch_size and config
    with FugueWorkflow() as dag:
        dfs = WorkflowDataFrames(
            a=dag.df(df1).partition_by("a"), b=dag.df(df2).partition_by("a")
        )
        dataset = (
            builder.add_dfs(dfs, "inner").add_df("c", dag.df(df3), "cross").build(dag)
        )
        assert ["a"] == dataset.keys
        assert ["a", "b", "c"] == dataset.dfs
        df = dataset.data
        df.show()
        df.output(
            assert_count,
            params=dict(
                n=8,
                schema="a:int,__tune_df__a:str,__tune_df__b:str,"
                f"__tune_df__c:str,{TUNE_DATASET_TRIALS}:str",
            ),
        )

        df = builder.build(dag, batch_size=3).data
        df.show()
        df.output(
            assert_count,
            params=dict(
                n=4,
                schema="a:int,__tune_df__a:str,__tune_df__b:str,"
                f"__tune_df__c:str,{TUNE_DATASET_TRIALS}:str",
            ),
        )
    dag.run(engine)


def test_dataset(tmpdir):
    space = Space(a=Grid(0, 1, 2, 3, 4), b=Grid(5, 6, 7, 8, 9))
    builder = TuneDatasetBuilder(space, str(tmpdir))

    dag = FugueWorkflow()
    dataset = builder.build(dag)
    ds = dataset.split([4, 1], 0)
    assert 2 == len(ds)
    ds[0].data.yield_dataframe_as("a")
    ds[1].data.yield_dataframe_as("b")
    res = dag.run()
    assert 25 == len(res["a"].as_array()) + len(res["b"].as_array())
    assert len(res["b"].as_array()) < 10


def test_study_result_invalid(tmpdir):
    def make_row(tid, metric):
        report = TrialReport(Trial(tid, {"a": 1}), metric=metric)
        return report.fill_dict({"x": 1})

    schema = "x:int," + TUNE_REPORT_ADD_SCHEMA

    def to_df(dag, rows):
        return dag.df(
            ArrayDataFrame(
                [[row[k] for k in fugue.Schema(schema).names] for row in rows], schema
            )
        )

    dag = FugueWorkflow()
    dataset = TuneDatasetBuilder(Space(a=Grid(0, 1)), str(tmpdir)).build(dag)
    res = StudyResult(
        dataset=dataset,
        result=to_df(
            dag,
            [
                make_row("t1", 0.5),
                make_row("t2", float("nan")),
                make_row("t3", 0.3),
            ],
        ),
    )
    other = StudyResult(
        dataset=dataset,
        result=to_df(dag, [make_row("t1", 0.4), make_row("t4", float("inf"))]),
    )
    res.union_with(other)

    def assert_valid(df: DataFrame) -> None:
        rows = df.as_dicts()
        # invalid observations are not exported as candidates
        assert 2 == len(rows)
        assert all(row[TUNE_REPORT_VALID] for row in rows)
        assert {"t1": 0.4, "t3": 0.3} == {
            row[TUNE_REPORT_ID]: row[TUNE_REPORT_METRIC] for row in rows
        }

    def assert_invalid(df: DataFrame) -> None:
        rows = df.as_dicts()
        # invalid observations are kept separately for troubleshooting
        assert 2 == len(rows)
        assert not any(row[TUNE_REPORT_VALID] for row in rows)
        assert {"t2", "t4"} == {row[TUNE_REPORT_ID] for row in rows}

    def assert_next(df: DataFrame) -> None:
        # failed records are not exported to the next tuning step
        assert 2 == df.count()
        assert ["x"] == df.schema.names

    res.result().output(assert_valid)
    res.invalid_result.output(assert_invalid)
    res.next_tune_dataset().data.output(assert_next)
    dag.run()


def test_to_trial_row():
    data1 = {
        "b": 2,
        "a": 1,
        TUNE_DATASET_DF_PREFIX + "x": "x",
        TUNE_DATASET_PARAMS_PREFIX: cloudpickle.dumps(
            [{"b": 10, "a": 11}, {"a": 11, "b": 10}, {"b": 100, "a": 110}],
        ),
    }
    res1 = _to_trail_row(data1, {"m": 1})
    trials1 = from_base64(res1[TUNE_DATASET_TRIALS])
    assert 3 == len(trials1)  # order matters in params
    data2 = {
        "a": 1,
        "b": 2,
        TUNE_DATASET_DF_PREFIX + "y": "x",
        TUNE_DATASET_PARAMS_PREFIX: cloudpickle.dumps(
            [{"b": 10, "a": 11}, {"b": 100, "a": 110}],
        ),
    }
    res2 = _to_trail_row(data2, {"m": 1})
    assert TUNE_DATASET_PARAMS_PREFIX not in res2
    trials2 = from_base64(res2[TUNE_DATASET_TRIALS])
    assert 2 == len(trials2)
    assert any(trials2[0].trial_id == x.trial_id for x in trials1)
    assert any(trials2[1].trial_id == x.trial_id for x in trials1)

    data3 = {
        "a": 10,
        "b": 2,
        TUNE_DATASET_DF_PREFIX + "y": "x",
        TUNE_DATASET_PARAMS_PREFIX: cloudpickle.dumps(
            [{"b": 10, "a": 11}, {"b": 100, "a": 110}],
        ),
    }
    res3 = _to_trail_row(data3, {"m": 1})
    trials3 = from_base64(res3[TUNE_DATASET_TRIALS])
    assert 2 == len(trials2)
    assert not any(trials3[0].trial_id == x.trial_id for x in trials1)
    assert not any(trials3[1].trial_id == x.trial_id for x in trials1)
