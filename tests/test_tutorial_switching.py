"""Values the Load Tutorial button and the column mapper hand to strict dropdowns.

Gradio rejects a dropdown value that is not among its choices, so each update
these handlers return must keep its value inside its own choices.
"""
from __future__ import annotations

import pytest

from ui.callbacks import data as data_cb

MODALITIES = ["image", "tabular", "text", "audio", "timeseries", "video"]


def _assert_valid(update, *, multiselect=False):
    values = update["value"] if multiselect else [update["value"]]
    for value in values:
        assert value in update["choices"], f"{value!r} not in {update['choices']!r}"


@pytest.fixture
def stub_tutorials(tmp_path, monkeypatch):
    """Point every tutorial at a small prepared folder, so nothing downloads."""
    for mod, attr in {
        "image": "_BUILTIN_IMAGE_TUTORIAL_PATH",
        "tabular": "_BUILTIN_TABULAR_TUTORIAL_PATH",
        "text": "_BUILTIN_TEXT_TUTORIAL_PATH",
        "audio": "_BUILTIN_AUDIO_TUTORIAL_PATH",
        "timeseries": "_BUILTIN_TIMESERIES_TUTORIAL_PATH",
        "video": "_BUILTIN_VIDEO_TUTORIAL_PATH",
    }.items():
        dest = tmp_path / mod
        dest.mkdir()
        (dest / "placeholder.txt").write_text("x")
        monkeypatch.setattr(data_cb, attr, dest)
    (tmp_path / "tabular" / "iris.csv").write_text(
        "sepal_length,sepal_width,petal_length,petal_width,species\n"
        "5.1,3.5,1.4,0.2,setosa\n6.2,2.9,4.3,1.3,versicolor\n7.7,3.0,6.1,2.3,virginica\n"
    )
    (tmp_path / "timeseries" / "timeseries.csv").write_text(
        "t1,t2,t3,label\n0.1,0.2,0.3,up\n0.2,0.1,0.0,down\n0.3,0.4,0.5,up\n"
    )
    return tmp_path


@pytest.mark.parametrize("mod", MODALITIES)
def test_tutorial_model_and_task_are_in_their_choices(stub_tutorials, mod):
    out = data_cb.load_builtin_walkthrough(mod)
    assert out[6] == mod
    mode = out[11]
    model_update, task_update = out[0], out[1]
    _assert_valid(model_update)
    _assert_valid(task_update)
    # The modality/training_mode cascade that follows recomputes the same
    # choices; matching them keeps that cascade from changing the pick.
    assert model_update["choices"] == data_cb.update_model_choices(mod, mode)["choices"]
    assert task_update["choices"] == data_cb.update_task_choices(mod)["choices"]


@pytest.mark.parametrize("mod", MODALITIES)
def test_tutorial_feature_columns_are_in_their_choices(stub_tutorials, mod):
    out = data_cb.load_builtin_walkthrough(mod)
    _assert_valid(out[4], multiselect=True)


def test_iris_after_timeseries_drops_stale_feature_columns(stub_tutorials):
    iris = str(stub_tutorials / "tabular" / "iris.csv")
    label, _text, features, _time = data_cb._column_choice_updates(
        iris, "tabular", "label", "text", ["t1", "t2", "t3"], "")
    _assert_valid(features, multiselect=True)
    assert features["value"], "stale columns should give way to suggested ones"
    assert label["value"] in label["choices"]


@pytest.mark.parametrize("mod", ["image", "audio", "video"])
def test_unstructured_modality_clears_feature_columns(mod):
    _l, _t, features, _time = data_cb._column_choice_updates("", mod, "label", "text", ["t1"], "")
    assert features["choices"] == [] and features["value"] == []


def test_unreadable_path_clears_feature_columns(tmp_path):
    _l, _t, features, _time = data_cb._column_choice_updates(
        str(tmp_path / "missing.csv"), "tabular", "label", "text", ["t1"], "")
    assert features["choices"] == [] and features["value"] == []
