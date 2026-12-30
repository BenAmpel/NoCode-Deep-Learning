"""What the Data tab offers after a table is loaded or a path is pasted."""
from __future__ import annotations

import gradio as gr
import pytest

from data_pipeline.io_utils import clean_path_text
from pipeline.config import RunConfig
from ui.callbacks import data as data_cb
from ui.helpers import suggest_bundle_name


def _features(path, mod, label):
    return data_cb._column_choice_updates(str(path), mod, label, "text", [], "")[2]


def _csv(tmp_path, header, row):
    path = tmp_path / "table.csv"
    path.write_text(header + "\n" + "".join(row.format(i=i, odd=i % 2, third=i % 3) + "\n" for i in range(60)))
    return path


@pytest.mark.parametrize("mod", ["tabular", "timeseries"])
def test_first_column_can_be_a_feature(tmp_path, mod):
    features = _features(_csv(tmp_path, "age,income,label", "{third},{odd},{odd}"), mod, "label")
    assert features["choices"] == ["age", "income"]
    assert features["value"] == ["age", "income"]


def test_id_in_the_first_column_is_offered_but_not_selected(tmp_path):
    features = _features(_csv(tmp_path, "row_id,age,label", "R{i:04d},{third},{odd}"), "tabular", "label")
    assert features["choices"] == ["row_id", "age"]
    assert features["value"] == ["age"]


def test_text_column_is_not_a_feature_for_text_data(tmp_path):
    features = _features(_csv(tmp_path, "text,label", "some words here {i},{odd}"), "text", "label")
    assert "text" not in features["choices"]


@pytest.mark.parametrize("pasted, path", [
    ('"C:\\Users\\a b\\train.csv"', "C:\\Users\\a b\\train.csv"),
    ("'/Users/a b/train.csv'", "/Users/a b/train.csv"),
    ("  /data/train.csv ", "/data/train.csv"),
    ("/data/the students'", "/data/the students'"),
    ('"', '"'), ("", ""), (None, ""),
])
def test_clean_path_text(pasted, path):
    assert clean_path_text(pasted) == path


def test_pasted_quotes_are_rewritten_and_a_plain_path_is_left_alone():
    assert data_cb._unquote_data_path('"/data/train.csv"') == "/data/train.csv"
    for plain in ("/data/train.csv", "/data/train.csv ", "", None):
        assert data_cb._unquote_data_path(plain) == gr.skip()


def test_suggested_name_follows_the_data_and_a_typed_name_stays():
    first = suggest_bundle_name("", "image", "MobileNetV3-Small", "classification", "my_model")
    assert first == "image_mobilenetv3_small_classification"
    assert suggest_bundle_name("/d/train.csv", "tabular", "MLP", "classification", first) == "train_mlp_classification"
    assert suggest_bundle_name("/d/train.csv", "tabular", "MLP", "classification", "team 4 final") == "team 4 final"


def test_batch_folder_accepts_quotes(tmp_path):
    from ui.callbacks import infer

    _, status = infer._batch_predict_folder("unused", f'"{tmp_path}"', "image")
    assert "No image files found" in status  # the folder itself was found
