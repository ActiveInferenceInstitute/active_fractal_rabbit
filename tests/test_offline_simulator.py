"""A cached pin still needs a verified origin, full revision and a new build."""

from dataclasses import replace
import subprocess
import pytest
from active_fractal_rabbit.config import load_config
from active_fractal_rabbit.fractalrabbit import (
    FractalRabbitRunner,
    FractalRabbitUnavailable,
)


def runner(tmp_path):
    cfg = load_config("configs/fractalrabbit_external.yaml").fractalrabbit
    return FractalRabbitRunner(replace(cfg, cache_dir=tmp_path / "store"))


def test_offline_missing_pin_never_initializes_or_clones(tmp_path):
    r = runner(tmp_path)
    with pytest.raises(FractalRabbitUnavailable, match="Offline source missing") as e:
        r._resolve_source(offline=True)
    assert r.config.upstream_repo in str(e.value) and r.config.upstream_commit in str(
        e.value
    )
    assert not r.config.cache_dir.exists()
    with pytest.raises(FractalRabbitUnavailable, match="unambiguous revision"):
        FractalRabbitRunner(
            replace(r.config, upstream_commit="../source")
        )._resolve_source(offline=True)


def test_cached_resolution_does_not_need_a_remote_connection(tmp_path):
    r = runner(tmp_path)
    p = r.source_dir
    p.mkdir(parents=True)

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=p, text=True).strip()

    git("init", "-q")
    git("remote", "add", "origin", r.config.upstream_repo)
    git("config", "protocol.https.allow", "never")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--allow-empty",
        "-qm",
        "Local object",
    )
    rev = git("rev-parse", "HEAD")
    with pytest.raises(FractalRabbitUnavailable, match="Missing commit"):
        r._resolve_source(offline=True)
    # Verify the exact ID and the origin without any network connection.
    r = FractalRabbitRunner(replace(r.config, upstream_commit=rev))
    git("clone", "--local", str(p), str(r.source_dir))
    p = r.source_dir
    git("remote", "set-url", "origin", r.config.upstream_repo)
    git("config", "protocol.https.allow", "never")
    assert r._resolve_source(offline=True) == rev
    (p / "unexpected").write_text("changed")
    with pytest.raises(FractalRabbitUnavailable, match="dirty"):
        r._resolve_source(offline=True)


def test_ambiguous_offline_mode_fails_before_lookup(tmp_path, monkeypatch):
    monkeypatch.setenv("AFR_OFFLINE", "maybe")
    with pytest.raises(FractalRabbitUnavailable, match="AFR_OFFLINE"):
        runner(tmp_path).prepare()
