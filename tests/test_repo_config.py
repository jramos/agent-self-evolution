"""Repository configuration whose breakage no other test or CI step would notice."""

import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def _normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.split("[", 1)[0]).lower()


def _uv_ignore_rules() -> dict[str, list[dict]]:
    config = yaml.safe_load((REPO_ROOT / ".github" / "dependabot.yml").read_text())
    entries = [u for u in config["updates"] if u["package-ecosystem"] == "uv"]
    assert len(entries) == 1
    rules: dict[str, list[dict]] = {}
    for rule in entries[0].get("ignore", []):
        rules.setdefault(_normalise(rule["dependency-name"]), []).append(rule)
    return rules


def _pyproject_dspy_requirements() -> list[str]:
    text = (REPO_ROOT / "pyproject.toml").read_text()
    return re.findall(r'["\']\s*(dspy\s*(?:\[[^\]]*\])?\s*[<>=!~][^"\']*)["\']', text)


def _ceiling(requirement: str) -> str | None:
    match = re.search(r"<\s*([0-9][0-9.]*)", requirement)
    return match.group(1) if match else None


class TestDependabotKeepsDspyAndGepaManual:
    def test_dspy_has_exactly_one_rule(self):
        assert len(_uv_ignore_rules().get("dspy", [])) == 1

    def test_dspy_rule_ignores_every_version_from_the_pin_ceiling(self):
        (rule,) = _uv_ignore_rules()["dspy"]
        assert rule.get("versions") == [">=3.3.dev0"]
        assert "update-types" not in rule  # update-types would not apply to security updates

    def test_dspy_rule_floor_matches_every_pyproject_dspy_ceiling(self):
        (rule,) = _uv_ignore_rules()["dspy"]
        requirements = _pyproject_dspy_requirements()
        assert len(requirements) >= 2
        assert any("[" in r for r in requirements)  # the dspy[optuna] extra is inventoried
        for requirement in requirements:
            assert rule["versions"] == [f">={_ceiling(requirement)}.dev0"], requirement

    def test_gepa_rule_ignores_every_version(self):
        rules = _uv_ignore_rules().get("gepa", [])
        assert len(rules) == 1
        assert "versions" not in rules[0] and "update-types" not in rules[0]


class TestCiIsolatesHome:
    def test_pytest_step_runs_under_a_runner_temp_home(self):
        wf = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "tests.yml").read_text())
        (step,) = [s for s in wf["jobs"]["test"]["steps"] if s.get("name") == "Run pytest"]
        assert 'mkdir -p "$RUNNER_TEMP/home"' in step["run"]
        assert 'env HOME="$RUNNER_TEMP/home" pytest tests/ -q' in step["run"]


class TestCiRunsUnderAHostileConsole:
    def test_pytest_step_exports_a_narrow_coloured_terminal(self):
        wf = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "tests.yml").read_text())
        (step,) = [s for s in wf["jobs"]["test"]["steps"] if s.get("name") == "Run pytest"]
        assert step["env"] == {"COLUMNS": "40", "LINES": "10", "FORCE_COLOR": "1"}


class TestCiCheckout:
    def _steps(self, action):
        wf = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "tests.yml").read_text())
        return [
            s
            for job in wf["jobs"].values()
            for s in job["steps"]
            if str(s.get("uses", "")).startswith(action + "@")
        ]

    def test_every_checkout_step_drops_persisted_credentials(self):
        steps = self._steps("actions/checkout")
        assert len(steps) == 2
        assert all(s.get("with", {}).get("persist-credentials") is False for s in steps)

    def test_setup_uv_keeps_its_cache_options(self):
        steps = self._steps("astral-sh/setup-uv")
        assert len(steps) == 2
        assert all(
            s["with"] == {"enable-cache": True, "cache-dependency-glob": "uv.lock"}
            for s in steps
        )
