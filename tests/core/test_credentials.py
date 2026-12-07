"""Credential-shaped strings a candidate must not introduce.

Every key shape here is built at runtime from repeated characters, so no
credential-shaped literal appears in the source.
"""

import pytest

from evolution.core.config import EvolutionConfig
from evolution.core.constraints import ConstraintValidator
from evolution.core.credentials import find_credentials

A, D = "A", "1"


def anthropic():
    return "sk-ant-api03-" + "a1B_" * 22


def openrouter():
    return "sk-or-v1-" + "0a" * 32


def openai_project():
    return "sk-proj-" + "Ab1_" * 12


def openai_legacy(n=48):
    return "sk-" + ("Ab1" * 20)[:n]


def github_classic(n=36):
    return "ghp_" + ("Ab1" * 20)[:n]


def github_pat():
    return "github_pat_" + ("Ab1_" * 30)[:82]


def slack_bot():
    return "xoxb-" + D * 10 + "-" + D * 12 + "-" + "Ab1" * 8


def slack_app():
    return "xapp-1-" + "A1" * 5 + "-" + D * 10 + "-" + "0a" * 20


def aws():
    return "AKIA" + "A1B2" * 4


def pem():
    return "-----BEGIN RSA PRIVATE KEY-----"


@pytest.mark.parametrize(("kind", "make"), [
    ("anthropic", anthropic), ("openrouter", openrouter), ("openai_project", openai_project),
    ("openai_legacy", openai_legacy), ("github", github_classic), ("github", github_pat),
    ("slack", slack_bot), ("slack", slack_app), ("aws_access_key", aws), ("private_key", pem),
])
def test_each_shape_is_found_once_under_its_kind(kind, make):
    token = make()
    found = find_credentials(f"Some prose.\n\n    {token}\n\nMore prose.")
    assert found == {(kind, token)}


@pytest.mark.parametrize("text", [
    "sk-...", "Set `sk-xxxx` in your env", "export OPENAI_API_KEY=", "password=hunter2",
    "Authorization: Bearer <token>", "the task-" + "a" * 48 + " flag", "risk-" + "b" * 50,
    "sk-0123e4567-e89b-12d3-a456-426614174000", "id 123e4567-e89b-12d3-a456-426614174000",
    "foo-" + openai_legacy(), openai_legacy(47), openai_legacy(49), github_classic(35), github_classic(37),
    "-----BEGIN PUBLIC KEY-----", "AKIA" + "a1b2" * 4,
])
def test_non_credentials_are_not_found(text):
    assert find_credentials(text) == set()


def test_a_key_inside_a_code_fence_is_found():
    token = github_classic()
    assert find_credentials(f"```bash\nexport GH={token}\n```") == {("github", token)}


@pytest.fixture
def validator():
    return ConstraintValidator(EvolutionConfig())


class TestNoNewCredentials:
    def test_a_new_key_fails_without_echoing_it(self, validator):
        token = github_classic()
        result = validator._check_no_new_credentials(f"Use {token} here.", "Baseline text.")
        assert not result.passed
        assert result.constraint_name == "no_new_credentials"
        assert token not in result.message and token not in str(result.details)
        assert result.details == {"kinds": {"github": 1}}

    def test_moved_or_duplicated_baseline_key_passes(self, validator):
        token = aws()
        baseline = f"Intro.\n{token}\nOutro."
        assert validator._check_no_new_credentials(f"{token}\nIntro.\nOutro.", baseline).passed
        assert validator._check_no_new_credentials(f"{token} and again {token}", baseline).passed

    def test_a_different_key_of_a_known_kind_fails(self, validator):
        baseline = f"key {github_classic()}"
        candidate = "key ghp_" + ("Zz9" * 20)[:36]
        assert not validator._check_no_new_credentials(candidate, baseline).passed

    def test_candidate_static_adds_the_check(self, validator):
        token = aws()
        results = validator.validate_candidate_static(
            f"---\nname: x\ndescription: y\n---\n{token}\n", "skill",
            baseline="---\nname: x\ndescription: y\n---\nbody\n",
        )
        names = [r.constraint_name for r in results]
        assert "no_new_credentials" in names and "skill_structure" in names
        assert not next(r for r in results if r.constraint_name == "no_new_credentials").passed

    def test_baseline_static_has_no_credential_check(self, validator):
        names = [r.constraint_name for r in validator.validate_static("text " + aws(), "tool_description")]
        assert "no_new_credentials" not in names
