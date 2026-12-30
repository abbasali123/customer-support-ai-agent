from support_agent.config import Settings
from support_agent.evals.runner import evaluate, main, summarize
from tests.conftest import ROOT

DATASET = ROOT / "data" / "eval" / "cases.jsonl"


def test_demo_eval_meets_thresholds(settings):
    results = evaluate(DATASET, settings)
    s = summarize(results)
    failed = [r.id for r in results if not r.passed]
    assert s["cases"] >= 20
    assert s["escalation_accuracy"] == 1.0 and s["refund_policy_accuracy"] == 1.0, failed
    assert s["pass_rate"] >= 0.9, failed


def test_eval_cli_requires_credentials(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env here
    assert main(["--dataset", str(DATASET)]) == 2


def test_blank_secrets_are_unset():
    s = Settings(_env_file=None, api_key="", admin_api_key=" ", order_api_url="")
    assert s.api_key is None and s.admin_api_key is None and s.order_api_url is None


def test_missing_credentials_and_staff_key():
    assert Settings(_env_file=None).missing_credentials()
    assert Settings(_env_file=None, demo_mode=True).missing_credentials() == []
    s = Settings(_env_file=None, api_key="a", admin_api_key="b")
    assert s.staff_key.get_secret_value() == "b"
