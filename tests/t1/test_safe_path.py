import os
import sys

import pytest

from weightforge.core.errors import NotFound
from weightforge.core.paths import PathNotAllowedError, safe_path
from weightforge.hardware.tensor_loader import validate_checkpoint_path

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows path semantics")


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "root"
    (r / "sub").mkdir(parents=True)
    (r / "sub" / "file.txt").write_text("x")
    (tmp_path / "outside.txt").write_text("secret")
    return r


def test_inside_paths_are_allowed(root):
    assert safe_path(root / "sub" / "file.txt", [root]) == (root / "sub" / "file.txt").resolve()
    assert safe_path("sub/file.txt", [root], base=root) == (root / "sub" / "file.txt").resolve()
    assert safe_path(root, [root]) == root.resolve()


def test_traversal_out_of_root_is_rejected(root):
    with pytest.raises(PathNotAllowedError):
        safe_path("../outside.txt", [root], base=root)
    with pytest.raises(PathNotAllowedError):
        safe_path("sub/../../outside.txt", [root], base=root)


def test_absolute_path_outside_root_is_rejected(root, tmp_path):
    with pytest.raises(PathNotAllowedError):
        safe_path(tmp_path / "outside.txt", [root])


def test_sibling_with_shared_prefix_is_rejected(root, tmp_path):
    sibling = tmp_path / "root-evil"
    sibling.mkdir()
    with pytest.raises(PathNotAllowedError):
        safe_path(sibling, [root])


@pytest.mark.parametrize("bad", ["", "   ", "sub/\x00file.txt"])
def test_empty_and_nul_paths_are_rejected(root, bad):
    with pytest.raises(PathNotAllowedError):
        safe_path(bad, [root], base=root)


def test_relative_path_without_base_is_rejected(root):
    with pytest.raises(PathNotAllowedError):
        safe_path("sub/file.txt", [root])


def test_missing_file_raises_not_found_unless_allowed(root):
    with pytest.raises(NotFound):
        safe_path("sub/missing.txt", [root], base=root)
    assert safe_path("sub/missing.txt", [root], base=root, must_exist=False).name == "missing.txt"


def test_no_roots_configured_is_rejected(root):
    with pytest.raises(PathNotAllowedError):
        safe_path(root, [])


def test_symlink_escaping_root_is_rejected(root, tmp_path):
    link = root / "escape"
    try:
        os.symlink(tmp_path / "outside.txt", link)
    except (OSError, NotImplementedError):
        pytest.skip("Creating symlinks needs Developer Mode or admin rights on this machine")
    with pytest.raises(PathNotAllowedError):
        safe_path(link, [root])


@windows_only
@pytest.mark.parametrize(
    "bad",
    [
        r"\\attacker-host\share\model.safetensors",  # UNC share: rejected without any network lookup
        r"\\?\C:\Windows\win.ini",  # device namespace
        "Z:/elsewhere/model.safetensors",  # other drive
    ],
)
def test_windows_foreign_anchors_are_rejected(root, bad):
    with pytest.raises(PathNotAllowedError):
        safe_path(bad, [root], base=root)


@windows_only
def test_windows_drive_relative_paths(root):
    # Same drive: joins onto the base, so it stays contained.
    assert safe_path(f"{root.drive}sub/file.txt", [root], base=root) == (root / "sub" / "file.txt").resolve()
    # Another drive: rejected up front, before resolving against that drive's CWD.
    with pytest.raises(PathNotAllowedError):
        safe_path("Z:outside.txt", [root], base=root)


def test_checkpoint_roots_exclude_cwd_and_temp(tmp_path, monkeypatch):
    """Only the data dir's models/ folder and configured dirs are readable."""
    monkeypatch.setenv("WEIGHTFORGE_ALLOWED_MODEL_DIRS", "[]")
    from weightforge.core.singletons import reset_singletons

    reset_singletons()
    stray = tmp_path / "stray.safetensors"
    stray.write_bytes(b"")
    with pytest.raises(PathNotAllowedError):
        validate_checkpoint_path(str(stray))


def test_relative_checkpoint_resolves_inside_models_dir(isolated_backend):
    from weightforge.config import get_settings

    models = get_settings().models_dir
    models.mkdir(parents=True)
    (models / "m.safetensors").write_bytes(b"")
    assert validate_checkpoint_path("m.safetensors") == (models / "m.safetensors").resolve()
    with pytest.raises(PathNotAllowedError):
        # models/ -> wf-data/ -> tmp_path (allowed by conftest) -> outside everything
        validate_checkpoint_path("../../../escape.safetensors")
