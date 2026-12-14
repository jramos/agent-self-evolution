"""A malformed golden dataset stops the skill CLI with a located error."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from rich.console import Console

import evolution.skills.evolve_skill as evolve_skill_mod
from tests.skills.test_evolve_skill_cl_aware_gate import (
    _BASELINE_RAW,
    _healthy_report,
    _patch_stack,
    _run_evolve,
)


@pytest.fixture
def skill_dir(tmp_path: Path) -> Path:
    skills_root = tmp_path / "skills"
    skill_path = skills_root / "demo-skill"
    skill_path.mkdir(parents=True)
    (skill_path / "SKILL.md").write_text(_BASELINE_RAW)
    return skills_root


class TestMalformedGoldenDataset:
    def test_exits_1_with_file_and_line(
        self,
        skill_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ):
        monkeypatch.chdir(tmp_path)
        golden = tmp_path / "golden.jsonl"
        golden.write_text('{"input":"q","expected":"a"}\n{"input":"q"}\n')
        out = Console(file=io.StringIO(), width=10_000)
        monkeypatch.setattr(evolve_skill_mod, "console", out)

        with _patch_stack(sat_report=_healthy_report(), fake_cache=MagicMock()):
            with pytest.raises(SystemExit) as exc:
                _run_evolve(
                    skill_dir=skill_dir,
                    extra_kwargs={"eval_source": "golden", "dataset_path": str(golden)},
                )

        assert exc.value.code == 1
        assert f"{golden}:2:" in out.file.getvalue()
        assert f"{golden}:2:" in caplog.text
