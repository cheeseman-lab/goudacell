import numpy as np
import pytest

from goudacell.config import SecondaryObjectParams, SegmentationConfig


def test_flat_config_unchanged():
    p = SecondaryObjectParams(second_obj_detection=True, second_obj_channel_index=2)
    out = p.to_phenotype_config()
    assert out == p.to_dict()
    assert "threshold_k" not in out and "second_obj_mode" not in out


def test_named_count_and_mad():
    p = SecondaryObjectParams(
        second_obj_detection=True,
        second_obj_channel_index=2,
        second_obj_name="granule",
        threshold_method="cell_median_mad",
        threshold_k=5,
        second_obj_mode="count",
    )
    out = p.to_phenotype_config()
    spec = out["second_objs"]["granule"]
    assert out["second_obj_detection"] is True and "second_obj_detection" not in spec
    assert spec["threshold_k"] == 5 and spec["second_obj_mode"] == "count"
    assert spec["foci_radius"] == 3 and spec["foci_threshold"] == 10


@pytest.mark.parametrize("name", ["Granule", "cell_body", "nucleus", "second_obj_x", "a__b", "1x"])
def test_bad_names(name):
    with pytest.raises(ValueError):
        SecondaryObjectParams(second_obj_name=name)


def test_yaml_roundtrip(tmp_path):
    so = SecondaryObjectParams(
        second_obj_detection=True,
        second_obj_channel_index=1,
        second_obj_name="granule",
        threshold_method="cell_median_mad",
    )
    cfg = SegmentationConfig(input_dir="in", output_dir="out", mode="dual", secondary_objects=so)
    from goudacell.config import DualSegmentationParams

    cfg.dual = DualSegmentationParams()
    cfg.to_yaml(tmp_path / "c.yaml")
    back = SegmentationConfig.from_yaml(tmp_path / "c.yaml").secondary_objects
    assert back.second_obj_name == "granule" and back.threshold_method == "cell_median_mad"


def _spots_image():
    from skimage.draw import disk

    rng = np.random.default_rng(0)
    img = rng.normal(100, 5, (3, 200, 200)).astype(np.uint16)
    cells, nuclei = np.zeros((200, 200), np.int32), np.zeros((200, 200), np.int32)
    for i, (r, c) in enumerate([(50, 50), (50, 150), (150, 100)], 1):
        cells[disk((r, c), 40, shape=cells.shape)] = i
        nuclei[disk((r, c), 15, shape=cells.shape)] = i
        for dr, dc in [(-20, 0), (20, 5), (0, 22)]:
            img[2][disk((r + dr, c + dc), 3, shape=cells.shape)] += 400
    return img, nuclei, cells


def test_count_mode_as_brieflow():
    from goudacell.config import FeatureExtractionParams
    from goudacell.features import extract_second_obj_features, second_obj_channel_names
    from goudacell.segment import segment_second_objects

    img, nuclei, cells = _spots_image()
    p = SecondaryObjectParams(
        second_obj_detection=True, second_obj_channel_index=2, second_obj_mode="count"
    )
    fe = FeatureExtractionParams(enabled=True, channel_names=["DAPI", "COXIV", "FOCI"])
    names = second_obj_channel_names(fe, img)
    masks, table, _ = segment_second_objects(img, nuclei, cells, p, False, channel_names=names)
    summary = table["cell_summary"]
    assert list(summary["second_obj_count"]) == [3, 3, 3]
    assert "second_obj_FOCI_mean" in summary and "second_obj_ch2_mean" not in summary
    per_spot = extract_second_obj_features(fe, img, masks, table, mode="count")
    assert per_spot is table["second_obj_cell_mapping"] and len(per_spot) == 9
    assert second_obj_channel_names(None, img) == ["ch0", "ch1", "ch2"]


def test_cell_median_mad_runs():
    from goudacell.segment import segment_second_objects

    img, nuclei, cells = _spots_image()
    p = SecondaryObjectParams(
        second_obj_detection=True,
        second_obj_channel_index=2,
        threshold_method="cell_median_mad",
        second_obj_min_size=5,
    )
    masks, table, _ = segment_second_objects(img, nuclei, cells, p, False)
    assert masks.max() == 9 and table["cell_summary"]["has_second_obj"].all()
