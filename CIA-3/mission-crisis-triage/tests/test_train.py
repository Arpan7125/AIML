import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import train  # noqa: E402

NONE = dict.fromkeys(train.CRITICAL + train.HIGH, 0)


@pytest.fixture(scope="module")
def messages():
    return train.load_messages()


@pytest.mark.parametrize("labels, expected", [
    ({"related": 1, "medical_help": 1}, "Critical"),
    ({"related": 1, "water": 1}, "High"),
    ({"related": 1, "water": 1, "fire": 1}, "Critical"),
    ({"related": 1}, "Low"),
    ({"related": 0, "medical_help": 1}, "Low"),
])
def test_priority_rule(labels, expected):
    assert train.assign_priority({**NONE, **labels}) == expected


def test_clean_text():
    assert train.clean_text("  HELP!! 3 people at https://a.b/c, near www.x.y  ") == "help people at near"


def test_numeric_features():
    assert train.numeric_features("Help! 12 trapped!") == [2, 5.5, 2, 2, 2]
    assert train.numeric_features("!!!") == [0, 0.0, 3, 0, 0]


def test_data_matches_the_notebook(messages):
    assert messages["priority"].value_counts().to_dict() == {"Low": 11234, "High": 8888, "Critical": 5862}
    assert messages["message"].is_unique


def test_no_message_is_in_both_training_and_test_data(messages):
    training, test, _, _ = train.split(messages)
    assert (len(training), len(test)) == (18188, 3898)
    assert not set(training["message"]) & set(test["message"])
