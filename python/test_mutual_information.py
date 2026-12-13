"""The Python module against mi_cost_app on the library's Livox sample: at the initial guess
and at increments of it, the same co-observed points and the same mutual information to the
app's printed precision. The app reads a pose as Euler angles, the module as the matrix
``Rx(roll)·Ry(pitch)·Rz(yaw)`` they stand for; the app's crop box is opened, so both read
every finite point.

Run from the fork's root after ``make python``:
``python -m pytest python/test_mutual_information.py``.
"""

import json
import re
import subprocess
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

_FORK = Path(__file__).resolve().parents[1]
_SAMPLES = _FORK / "data" / "samples"
_IMAGE = _SAMPLES / "image.png"
_CLOUD = _SAMPLES / "pointcloud.pcd"
_CAMERA = _SAMPLES / "camera_info.json"
_GUESS = _SAMPLES / "initial_guess.json"
_PARAM = _SAMPLES / "calibration_handler_param.json"
_APP = _FORK / "build" / "examples" / "mi_cost_app"
_BUILT = "build/python/sensors_calib_mi*.so"
_MODULE = "sensors_calib_mi"
# Increments of the initial guess as mi_cost_app takes them: yaw, pitch, roll (deg), x, y, z (m).
_INCREMENTS = (
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, -0.5, 0.3, 0.05, -0.02, 0.1),
    (10.0, -5.0, 3.0, 0.5, -0.4, 0.3),
)
_OPEN_BOX_M = 300.0
# Half a unit of the sixth decimal the app prints.
_PRINTED_MI = 5e-7
_READING = re.compile(r"MI=([-\d.]+)\s+points=(\d+)")
_PCD_HEADER_LINES = 11


@pytest.fixture
def module() -> ModuleType:
    """The built module; the test is skipped where ``make python`` has not run."""
    found = sorted(_FORK.glob(_BUILT))
    if not found or not _APP.is_file():
        pytest.skip("build the apps and the module with make python")
    spec = spec_from_file_location(_MODULE, found[0])
    assert spec is not None and spec.loader is not None
    loaded = module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_module_reads_what_the_app_reads(module: ModuleType, tmp_path: Path) -> None:
    """The same co-observed points and mutual information at every increment."""
    param = _write_param(tmp_path)
    guess = json.loads(_GUESS.read_text())
    k = np.array(json.loads(_CAMERA.read_text())["K"]).reshape(3, 3)
    rows = np.loadtxt(_CLOUD, skiprows=_PCD_HEADER_LINES, dtype=np.float32)
    finite = rows[np.isfinite(rows[:, :3]).all(axis=1)]
    rgb = np.asarray(Image.open(_IMAGE).convert("RGB"))
    scorer = module.MutualInformation(rgb, k, json.loads(param.read_text())["num_bins"])
    for increment, (app_mi, app_points) in zip(_INCREMENTS, _app_readings(param), strict=True):
        pose = _pose(guess, increment)
        mi, points = scorer(finite[:, :3].astype(np.float64), finite[:, 3].astype(np.float64), pose)
        assert points == app_points
        assert abs(mi - app_mi) <= _PRINTED_MI


def _write_param(directory: Path) -> Path:
    """The sample's parameters with its files listed and the crop box opened.

    Args:
        directory: Where the lists and the parameter file are written.
    """
    images, clouds = directory / "images.txt", directory / "clouds.txt"
    images.write_text(f"{_IMAGE}\n")
    clouds.write_text(f"{_CLOUD}\n")
    param = json.loads(_PARAM.read_text())
    param.update(
        {
            "path_to_initial_guess": str(_GUESS),
            "path_to_images": str(images),
            "path_to_point_clouds": str(clouds),
            "path_to_camera_info": str(_CAMERA),
            **{f"{axis}_min": -_OPEN_BOX_M for axis in "xyz"},
            **{f"{axis}_max": _OPEN_BOX_M for axis in "xyz"},
        }
    )
    path = directory / "param.json"
    path.write_text(json.dumps(param))
    return path


def _app_readings(param: Path) -> list[tuple[float, int]]:
    """The app's mutual information and co-observed points at every increment.

    Args:
        param: The parameter file the app reads.
    """
    increments = [str(value) for increment in _INCREMENTS[1:] for value in increment]
    command = [str(_APP), str(param), *increments]
    printed = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    readings = [(float(mi), int(points)) for mi, points in _READING.findall(printed)]
    return readings


def _pose(guess: dict[str, float], increment: tuple[float, ...]) -> np.ndarray:
    """The LiDAR->camera matrix of the initial guess moved by an increment, as the app
    composes it.

    Args:
        guess: The initial guess: x, y, z (m), roll, pitch, yaw (deg).
        increment: Yaw, pitch, roll (deg), then x, y, z (m).
    """
    yaw, pitch, roll, dx, dy, dz = increment
    angles = [guess["r_deg"] + roll, guess["p_deg"] + pitch, guess["y_deg"] + yaw]
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("XYZ", angles, degrees=True).as_matrix()
    pose[:3, 3] = [guess["x"] + dx, guess["y"] + dy, guess["z"] + dz]
    return pose
