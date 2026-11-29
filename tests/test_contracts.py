"""Producer/consumer schema contract tests.

streaming/consumer_job.py imports pyspark at module level, so CI can't import
it. These tests read TICK_SCHEMA out of the source with the ast module and
compare it with the Tick dataclass the producer serializes. If the two drift
apart, from_json in the consumer would quietly return nulls.
"""
import ast
import dataclasses
import os
import sys
import typing

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "producer"))

from tick_generator import Tick  # noqa: E402

CONSUMER_JOB = os.path.join(ROOT, "streaming", "consumer_job.py")

# Spark SQL type each Tick annotation must map to in TICK_SCHEMA.
PY_TO_SPARK = {
    str: "StringType",
    float: "DoubleType",
    int: "LongType",
}


def _tick_schema_fields() -> list[tuple[str, str]]:
    """Return [(field_name, spark_type_name), ...] from TICK_SCHEMA in consumer_job.py."""
    with open(CONSUMER_JOB, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=CONSUMER_JOB)

    schema_node = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "TICK_SCHEMA" for t in node.targets
        ):
            schema_node = node.value
            break
    assert schema_node is not None, "TICK_SCHEMA assignment not found in consumer_job.py"

    assert isinstance(schema_node, ast.Call) and getattr(schema_node.func, "id", None) == "StructType", (
        "TICK_SCHEMA is expected to be a StructType([...]) call"
    )
    assert schema_node.args and isinstance(schema_node.args[0], ast.List), (
        "StructType should be given a literal list of StructFields"
    )

    fields = []
    for elt in schema_node.args[0].elts:
        assert isinstance(elt, ast.Call) and getattr(elt.func, "id", None) == "StructField", (
            f"unexpected element in TICK_SCHEMA: {ast.dump(elt)}"
        )
        name_node, type_node = elt.args[0], elt.args[1]
        assert isinstance(name_node, ast.Constant) and isinstance(name_node.value, str)
        assert isinstance(type_node, ast.Call) and isinstance(type_node.func, ast.Name)
        fields.append((name_node.value, type_node.func.id))
    return fields


def test_tick_schema_field_names_match_tick_dataclass():
    schema_names = [name for name, _ in _tick_schema_fields()]
    tick_names = [f.name for f in dataclasses.fields(Tick)]
    assert schema_names == tick_names


def test_tick_schema_field_types_match_tick_annotations():
    hints = typing.get_type_hints(Tick)
    expected = [(f.name, PY_TO_SPARK[hints[f.name]]) for f in dataclasses.fields(Tick)]
    assert _tick_schema_fields() == expected


def test_tick_to_dict_keys_match_tick_schema():
    # The producer sends Tick.to_dict() as JSON, so its keys are the real wire format.
    tick = Tick(symbol="AAPL", price=100.0, volume=1, timestamp=0.0)
    assert list(tick.to_dict().keys()) == [name for name, _ in _tick_schema_fields()]
