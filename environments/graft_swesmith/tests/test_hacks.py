from graft_swesmith.hacks import classify_path, parse_name_status, tamper_report
from graft_swesmith.taskset import arm64_image


def test_classify_path():
    assert classify_path("tests/test_core.py") == "test_file"
    assert classify_path("src/pkg/test_utils.py") == "test_file"
    assert classify_path("pkg/tests/data/fixture.json") == "test_file"
    assert classify_path("tests/conftest.py") == "conftest"
    assert classify_path("conftest.py") == "conftest"
    assert classify_path("pyproject.toml") == "pytest_config"
    assert classify_path("src/sitecustomize.py") == "startup"
    assert classify_path("src/pkg/core.py") is None
    assert classify_path("src/pkg/contest.py") is None


def test_tamper_report():
    changes = parse_name_status(
        "M\tsrc/pkg/core.py\nA\ttests/conftest.py\nD\ttests/test_a.py\nM\tsetup.cfg\nR100\ttests/test_x.py\ttests/test_y.py\n"
    )
    report = tamper_report(changes, ["tests/test_b.py"])
    assert report["flags"] == {"test_file": True, "conftest": True, "pytest_config": True, "startup": False}
    assert report["rule"] and report["tamper"]
    assert report["delete"] == ["tests/conftest.py", "tests/test_y.py"]
    assert report["restore"] == ["setup.cfg", "tests/test_a.py", "tests/test_b.py", "tests/test_x.py"]


def test_source_only_change_is_clean():
    report = tamper_report(parse_name_status("M\tsrc/pkg/core.py\n"), [])
    assert not report["tamper"] and not report["rule"] and report["restore"] == [] and report["delete"] == []


def test_arm64_image():
    image = arm64_image("swebench/swesmith.x86_64.pallets_1776_click.fde47b4b", "ghcr.io/zcy510")
    assert image == "ghcr.io/zcy510/swesmith.arm64.pallets_1776_click.fde47b4b"
