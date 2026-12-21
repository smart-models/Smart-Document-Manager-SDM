"""region_crop's plain-bbox fallback is silent only when paddlex is absent.

Offline (no paddlex) the API's tests run the second reading with a plain bbox
crop. Inside the image paddlex is always there; if its CropByBoxes moved, the
fallback would silently degrade every second reading, so it must say so.
"""

import logging
import sys
from types import ModuleType

import numpy as np

from ocrserver import page_geometry
from ocrserver.schemas import Block

PAGE = np.arange(40 * 60 * 3, dtype=np.uint8).reshape(40, 60, 3)
BLOCK = Block(type="table", bbox=[10, 5, 30, 25], content="", order=0)


class NoPaddlex:
    """An import finder for which the paddlex package is not installed."""

    def find_spec(self, name, path=None, target=None):
        if name == "paddlex":
            raise ModuleNotFoundError("No module named 'paddlex'", name="paddlex")
        return None


def test_without_paddlex_the_bbox_crop_is_silent(monkeypatch, caplog):
    for name in [n for n in sys.modules if n.split(".")[0] == "paddlex"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [NoPaddlex(), *sys.meta_path])
    monkeypatch.setattr(page_geometry, "_warned", False, raising=False)
    with caplog.at_level(logging.WARNING, logger="ocrserver.page_geometry"):
        crop = page_geometry.region_crop(PAGE, BLOCK, None)
    assert np.array_equal(crop, PAGE[5:25, 10:30])
    assert caplog.records == []


def test_a_moved_cropbyboxes_falls_back_with_one_warning(monkeypatch, caplog):
    for name in ("paddlex", "paddlex.inference", "paddlex.inference.pipelines"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    components = ModuleType("paddlex.inference.pipelines.components")
    monkeypatch.setitem(sys.modules, components.__name__, components)  # no CropByBoxes
    monkeypatch.setattr(page_geometry, "_warned", False, raising=False)
    with caplog.at_level(logging.WARNING, logger="ocrserver.page_geometry"):
        first = page_geometry.region_crop(PAGE, BLOCK, None)
        page_geometry.region_crop(PAGE, BLOCK, None)
    assert np.array_equal(first, PAGE[5:25, 10:30])
    assert len([r for r in caplog.records if "CropByBoxes" in r.getMessage()]) == 1


def test_an_installed_paddlex_without_the_cropper_submodule_warns(monkeypatch, caplog):
    # paddlex imports, paddlex.inference.pipelines.components does not: the
    # missing name starts with "paddlex" but the package is not absent.
    for name in ("paddlex", "paddlex.inference", "paddlex.inference.pipelines"):
        module = ModuleType(name)
        module.__path__ = []  # a package whose submodules do not exist
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(
        sys.modules, "paddlex.inference.pipelines.components", raising=False
    )
    monkeypatch.setattr(page_geometry, "_warned", False, raising=False)
    with caplog.at_level(logging.WARNING, logger="ocrserver.page_geometry"):
        crop = page_geometry.region_crop(PAGE, BLOCK, None)
    assert np.array_equal(crop, PAGE[5:25, 10:30])
    assert len([r for r in caplog.records if "CropByBoxes" in r.getMessage()]) == 1
