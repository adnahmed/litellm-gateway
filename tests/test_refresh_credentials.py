import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "providers"))
from common.env import load_env, refresh_credentials
from cloudflare.update_cloudflare_workers_ai_free_models import sanitize_inventory


class RefreshCredentialTests(unittest.TestCase):
    def test_numbered_slots_are_numeric_and_nonempty(self):
        result = refresh_credentials({"GROQ_KEY_1": "", "GROQ_KEY_10": "ten", "GROQ_KEY_2": "two"})
        self.assertEqual(result["GROQ_API_KEY"], "two")

    def test_explicit_key_wins(self):
        result = refresh_credentials({"GROQ_API_KEY": "explicit", "GROQ_KEY_1": "slot"})
        self.assertEqual(result["GROQ_API_KEY"], "explicit")

    def test_cloudflare_account_and_token_stay_paired(self):
        result = refresh_credentials({"CLOUDFLARE_KEY_1": "unpaired", "CLOUDFLARE_KEY_2": "token",
                                      "CLOUDFLARE_ACCOUNT_ID_2": "account", "CLOUDFLARE_ACCOUNT_ID": "other"})
        self.assertEqual(result["CLOUDFLARE_API_TOKEN"], "token")
        self.assertEqual(result["CLOUDFLARE_ACCOUNT_ID"], "account")

    def test_unpaired_cloudflare_slot_is_not_used(self):
        self.assertNotIn("CLOUDFLARE_API_TOKEN", refresh_credentials({"CLOUDFLARE_KEY_1": "unpaired"}))

    def test_google_alias(self):
        self.assertEqual(refresh_credentials({"GOOGLE_API_KEY": "explicit", "GEMINI_KEY_1": "slot"})["GEMINI_API_KEY"], "explicit")

    def test_no_invented_credentials(self):
        self.assertNotIn("SILICONFLOW_API_KEY", refresh_credentials({}))

    def test_windows_bom(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text("GROQ_KEY_1=example\n", encoding="utf-8-sig")
            self.assertEqual(load_env(path)["GROQ_KEY_1"], "example")

    def test_cloudflare_inventory_redaction(self):
        account = "1" * 32
        historical = "2" * 32
        token = "sample-secret-token"
        data = {"pages": [{"url": f"https://api.cloudflare.com/accounts/{account}/ai/models",
                            "old": f"https://api.cloudflare.com/accounts/{historical}/ai/models",
                            "message": token}], "model": "model-id"}
        result = sanitize_inventory(data, account, token)
        self.assertNotIn(account, str(result))
        self.assertNotIn(historical, str(result))
        self.assertNotIn(token, str(result))
        self.assertEqual(result["model"], "model-id")


if __name__ == "__main__":
    unittest.main()
