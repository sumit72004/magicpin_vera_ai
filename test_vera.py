"""Comprehensive verification suite for Vera bot and conversation handlers."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

import bot
from bot import app, compose

ROOT = Path(__file__).parent
DATASET_DIR = ROOT / "dataset"
EXPANDED_DIR = ROOT / "expanded"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class VeraTests(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        bot.close_db()
        bot.DB_PATH = Path(self._tmpdir.name) / "test_vera.db"
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self._close_client)
        self.client.post("/v1/teardown")
        self.categories = {
            f.stem: load_json(f) for f in (DATASET_DIR / "categories").glob("*.json")
        }
        self.merchants = {
            m["merchant_id"]: m for m in load_json(DATASET_DIR / "merchants_seed.json")["merchants"]
        }
        self.customers = {
            c["customer_id"]: c for c in load_json(DATASET_DIR / "customers_seed.json")["customers"]
        }
        self.triggers = {
            t["id"]: t for t in load_json(DATASET_DIR / "triggers_seed.json")["triggers"]
        }

    def _close_client(self):
        self.client.__exit__(None, None, None)
        bot.close_db()

    def test_submission_jsonl_valid_and_deterministic(self):
        pairs = load_json(EXPANDED_DIR / "test_pairs.json")["pairs"]
        self.assertEqual(len(pairs), 30)

        exp_cats = {f.stem: load_json(f) for f in (EXPANDED_DIR / "categories").glob("*.json")}
        exp_merch = {f.stem: load_json(f) for f in (EXPANDED_DIR / "merchants").glob("*.json")}
        exp_cust = {f.stem: load_json(f) for f in (EXPANDED_DIR / "customers").glob("*.json")}
        exp_trg = {f.stem: load_json(f) for f in (EXPANDED_DIR / "triggers").glob("*.json")}

        lines = Path(ROOT / "submission.jsonl").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 30)

        required_keys = {"test_id", "body", "cta", "send_as", "suppression_key", "rationale"}
        for idx, line in enumerate(lines):
            row = json.loads(line)
            self.assertTrue(required_keys.issubset(row.keys()))
            self.assertTrue(len(row["body"]) > 20, f"Empty/short body on {row['test_id']}")
            self.assertNotIn("http://", row["body"])
            self.assertNotIn("https://", row["body"])
            self.assertNotIn("Noned", row["rationale"])
            self.assertNotIn("CTR is", row["body"])

            p = pairs[idx]
            m = exp_merch[p["merchant_id"]]
            c = exp_cats[m["category_slug"]]
            t = exp_trg[p["trigger_id"]]
            cust = exp_cust[p["customer_id"]] if p["customer_id"] else None

            out1 = compose(c, m, t, cust)
            out2 = compose(c, m, t, cust)
            self.assertEqual(out1, out2)
            self.assertEqual(row["body"], out1["body"])
            expected_send_as = "merchant_on_behalf" if cust else "vera"
            self.assertEqual(row["send_as"], expected_send_as)

    def test_consent_enforcement(self):
        cat = self.categories["pharmacies"]
        merch = self.merchants["m_010_sunrisepharm_pharmacy_lucknow"]
        anon = self.customers["c_015_anonymous_for_m010"]
        trg = {
            "id": "trg_test_anon",
            "scope": "customer",
            "kind": "recall_due",
            "source": "internal",
            "merchant_id": merch["merchant_id"],
            "customer_id": anon["customer_id"],
            "payload": {},
            "urgency": 3,
            "suppression_key": "test:anon",
            "expires_at": "2026-12-31T00:00:00Z",
        }
        res = compose(cat, merch, trg, anon)
        self.assertEqual(res["body"], "")
        self.assertEqual(res["cta"], "none")
        self.assertIn("Suppressed", res["rationale"])

        # Scope mismatch: opted in only for appointment_reminders, trigger is customer_lapsed_hard
        priya = json.loads(json.dumps(self.customers["c_001_priya_for_m001"]))
        priya["consent"]["scope"] = ["appointment_reminders"]
        winback_trg = dict(trg, kind="customer_lapsed_hard", merchant_id="m_001_drmeera_dentist_delhi")
        res2 = compose(self.categories["dentists"], self.merchants["m_001_drmeera_dentist_delhi"], winback_trg, priya)
        self.assertEqual(res2["body"], "")

    def test_missing_data_and_unseen_trigger_generalization(self):
        cat = self.categories["dentists"]
        sparse_merchant = {
            "merchant_id": "m_new_999",
            "category_slug": "dentists",
            "identity": {"name": "New Clinic", "locality": "Saket", "city": "Delhi", "languages": ["en"]},
        }
        unseen_trg = {
            "id": "trg_unseen_001",
            "scope": "merchant",
            "kind": "gbp_photo_audit_low",
            "source": "internal",
            "merchant_id": "m_new_999",
            "payload": {"current_photos": 3, "peer_avg_photos": 14},
            "urgency": 3,
            "suppression_key": "unseen:m_new_999",
            "expires_at": "2026-12-31T00:00:00Z",
        }
        res = compose(cat, sparse_merchant, unseen_trg, None)
        self.assertIn("New Clinic", res["body"])
        self.assertNotIn("gbp photo audit low", res["body"].lower())
        self.assertIn("your Google profile photos", res["body"])
        self.assertEqual(res["send_as"], "vera")

        # Very sparse context: asks for one concrete missing detail instead of generic blurb
        very_sparse = compose({}, {"merchant_id": "m_sparse", "identity": {"name": "Quick Care"}}, {"id": "t_sp", "kind": "perf_dip", "payload": {}})
        self.assertIn("Quick Care", very_sparse["body"])
        self.assertIn("locality", very_sparse["body"])

        # Completely empty context: sends nothing
        empty_ctx = compose({}, {}, {"id": "t_emp", "kind": "perf_dip", "payload": {}})
        self.assertEqual(empty_ctx["body"], "")

    def test_sqlite_persistence_across_process_restart(self):
        import os
        import subprocess
        import sys
        import tempfile
        from urllib import request as urlrequest

        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "test_restart.db")
            env = dict(os.environ, VERA_DB_PATH=db_file)
            port = 8109
            base = f"http://127.0.0.1:{port}"

            def post(path, obj):
                req = urlrequest.Request(
                    f"{base}{path}",
                    data=json.dumps(obj).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                return json.loads(urlrequest.urlopen(req, timeout=5).read().decode("utf-8"))

            def get(path):
                return json.loads(urlrequest.urlopen(f"{base}{path}", timeout=5).read().decode("utf-8"))

            def wait_up():
                for _ in range(40):
                    try:
                        return get("/v1/healthz")
                    except Exception:
                        time.sleep(0.15)
                self.fail("Server failed to start")

            p1 = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "bot:app", "--host", "127.0.0.1", "--port", str(port)],
                cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            try:
                wait_up()
                post("/v1/context", {"scope": "category", "context_id": "dentists", "version": 1, "payload": self.categories["dentists"], "delivered_at": "2026-12-15T10:00:00Z"})
                post("/v1/context", {"scope": "merchant", "context_id": "m_001_drmeera_dentist_delhi", "version": 1, "payload": self.merchants["m_001_drmeera_dentist_delhi"], "delivered_at": "2026-12-15T10:00:00Z"})
                post("/v1/context", {"scope": "trigger", "context_id": "trg_001_research_digest_dentists", "version": 1, "payload": self.triggers["trg_001_research_digest_dentists"], "delivered_at": "2026-12-15T10:00:00Z"})
                tick1 = post("/v1/tick", {"now": "2026-12-15T10:05:00Z", "available_triggers": ["trg_001_research_digest_dentists"]})
                self.assertEqual(len(tick1["actions"]), 1)
                conv_id = tick1["actions"][0]["conversation_id"]
            finally:
                p1.terminate()
                p1.wait(timeout=5)

            # Restart a brand-new server process pointing to the same SQLite DB
            p2 = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "bot:app", "--host", "127.0.0.1", "--port", str(port)],
                cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            try:
                hz = wait_up()
                self.assertEqual(hz["contexts_loaded"], {"category": 1, "merchant": 1, "customer": 0, "trigger": 1})
                # Suppression key must still suppress after restart
                tick_dup = post("/v1/tick", {"now": "2026-12-15T10:10:00Z", "available_triggers": ["trg_001_research_digest_dentists"]})
                self.assertEqual(tick_dup["actions"], [])
                # Conversation state must still exist and respond cleanly
                rep = post("/v1/reply", {"conversation_id": conv_id, "merchant_id": "m_001_drmeera_dentist_delhi", "from_role": "merchant", "message": "Ok lets do it", "received_at": "2026-12-15T10:11:00Z", "turn_number": 2})
                self.assertEqual(rep["action"], "send")
                # Teardown must wipe memory + DB
                post("/v1/teardown", {})
                hz2 = get("/v1/healthz")
                self.assertEqual(hz2["contexts_loaded"], {"category": 0, "merchant": 0, "customer": 0, "trigger": 0})
            finally:
                p2.terminate()
                p2.wait(timeout=5)

    def test_context_versioning_size_limit_and_adaptive_update(self):
        # Invalid scope -> 400
        r_bad = self.client.post("/v1/context", json={
            "scope": "unknown", "context_id": "x", "version": 1, "payload": {}, "delivered_at": "2026-04-26T10:00:00Z"
        })
        self.assertEqual(r_bad.status_code, 400)

        # >500 KB payload -> 413
        big_payload = {"blob": "a" * (510 * 1024)}
        r_big = self.client.post("/v1/context", json={
            "scope": "merchant", "context_id": "big", "version": 1, "payload": big_payload, "delivered_at": "2026-04-26T10:00:00Z"
        })
        self.assertEqual(r_big.status_code, 413)

        # Version 1 -> 200
        dentists = self.categories["dentists"]
        meera = self.merchants["m_001_drmeera_dentist_delhi"]
        self.assertEqual(self.client.post("/v1/context", json={
            "scope": "category", "context_id": "dentists", "version": 1, "payload": dentists, "delivered_at": "2026-04-26T09:45:00Z"
        }).status_code, 200)
        self.assertEqual(self.client.post("/v1/context", json={
            "scope": "merchant", "context_id": meera["merchant_id"], "version": 1, "payload": meera, "delivered_at": "2026-04-26T09:45:30Z"
        }).status_code, 200)

        # Re-push version 1 -> 409 stale_version
        r_dup = self.client.post("/v1/context", json={
            "scope": "merchant", "context_id": meera["merchant_id"], "version": 1, "payload": meera, "delivered_at": "2026-04-26T09:46:00Z"
        })
        self.assertEqual(r_dup.status_code, 409)
        self.assertEqual(r_dup.json()["reason"], "stale_version")

        # Push version 2 with updated views and new digest item -> 200 and reflected in tick
        meera_v2 = json.loads(json.dumps(meera))
        meera_v2["performance"]["views"] = 9999
        self.assertEqual(self.client.post("/v1/context", json={
            "scope": "merchant", "context_id": meera["merchant_id"], "version": 2, "payload": meera_v2, "delivered_at": "2026-04-26T10:30:00Z"
        }).status_code, 200)

        dentists_v2 = json.loads(json.dumps(dentists))
        dentists_v2["digest"].append({
            "id": "d_new_injected",
            "kind": "research",
            "title": "Laser desensitizing cuts sensitivity 44% in 1 visit",
            "source": "IJDR May 2026",
            "summary": "Clinical trial n=800 confirms instant relief.",
        })
        self.assertEqual(self.client.post("/v1/context", json={
            "scope": "category", "context_id": "dentists", "version": 2, "payload": dentists_v2, "delivered_at": "2026-04-26T10:30:00Z"
        }).status_code, 200)

        trg = json.loads(json.dumps(self.triggers["trg_001_research_digest_dentists"]))
        trg["id"] = "trg_adaptive_new"
        trg["suppression_key"] = "research:dentists:adaptive_new"
        trg["payload"] = {"category": "dentists", "top_item_id": "d_new_injected"}
        self.client.post("/v1/context", json={
            "scope": "trigger", "context_id": trg["id"], "version": 1, "payload": trg, "delivered_at": "2026-04-26T10:31:00Z"
        })
        tick_res = self.client.post("/v1/tick", json={
            "now": "2026-04-26T10:35:00Z", "available_triggers": ["trg_adaptive_new"]
        }).json()
        self.assertEqual(len(tick_res["actions"]), 1)
        self.assertIn("44%", tick_res["actions"][0]["body"])
        self.assertIn("IJDR May 2026", tick_res["actions"][0]["body"])

        # Re-tick same suppression key -> suppressed (0 actions)
        tick_res2 = self.client.post("/v1/tick", json={
            "now": "2026-04-26T10:40:00Z", "available_triggers": ["trg_adaptive_new"]
        }).json()
        self.assertEqual(tick_res2["actions"], [])

    def test_max_20_actions_per_tick(self):
        for slug, cat in self.categories.items():
            self.client.post("/v1/context", json={
                "scope": "category", "context_id": slug, "version": 1, "payload": cat, "delivered_at": "2026-04-26T09:00:00Z"
            })
        exp_merch = {f.stem: load_json(f) for f in (EXPANDED_DIR / "merchants").glob("*.json")}
        for mid, m in exp_merch.items():
            self.client.post("/v1/context", json={
                "scope": "merchant", "context_id": mid, "version": 1, "payload": m, "delivered_at": "2026-04-26T09:00:00Z"
            })
        tids = []
        for idx, (mid, m) in enumerate(list(exp_merch.items())[:30]):
            tid = f"trg_bulk_{idx}"
            tids.append(tid)
            self.client.post("/v1/context", json={
                "scope": "trigger", "context_id": tid, "version": 1,
                "payload": {
                    "id": tid, "scope": "merchant", "kind": "perf_spike", "source": "internal",
                    "merchant_id": mid, "customer_id": None, "payload": {"metric": "views", "delta_pct": 0.12},
                    "urgency": 2, "suppression_key": f"bulk:{idx}", "expires_at": "2026-12-31T00:00:00Z",
                },
                "delivered_at": "2026-04-26T09:00:00Z",
            })
        res = self.client.post("/v1/tick", json={"now": "2026-04-26T10:00:00Z", "available_triggers": tids}).json()
        self.assertLessEqual(len(res["actions"]), 20)
        self.assertEqual(len(res["actions"]), 20)

    def test_api_call_examples_replay_and_customer_messages(self):
        # Healthz & metadata
        hz = self.client.get("/v1/healthz").json()
        self.assertEqual(hz["status"], "ok")
        self.assertEqual(hz["contexts_loaded"], {"category": 0, "merchant": 0, "customer": 0, "trigger": 0})
        md = self.client.get("/v1/metadata").json()
        self.assertIn("team_name", md)

        # Push category, merchant, customer, trigger (Examples 1.3 - 2.9)
        self.client.post("/v1/context", json={
            "scope": "category", "context_id": "dentists", "version": 1,
            "payload": self.categories["dentists"], "delivered_at": "2026-04-26T09:45:00Z",
        })
        self.client.post("/v1/context", json={
            "scope": "merchant", "context_id": "m_001_drmeera_dentist_delhi", "version": 1,
            "payload": self.merchants["m_001_drmeera_dentist_delhi"], "delivered_at": "2026-04-26T09:45:30Z",
        })
        self.client.post("/v1/context", json={
            "scope": "customer", "context_id": "c_001_priya_for_m001", "version": 1,
            "payload": self.customers["c_001_priya_for_m001"], "delivered_at": "2026-04-26T09:45:45Z",
        })
        self.client.post("/v1/context", json={
            "scope": "trigger", "context_id": "trg_001_research_digest_dentists", "version": 1,
            "payload": self.triggers["trg_001_research_digest_dentists"], "delivered_at": "2026-04-26T10:32:00Z",
        })

        # Tick merchant trigger
        tick1 = self.client.post("/v1/tick", json={
            "now": "2026-04-26T10:35:00Z", "available_triggers": ["trg_001_research_digest_dentists"]
        }).json()
        self.assertEqual(len(tick1["actions"]), 1)
        act1 = tick1["actions"][0]
        for req_field in ("conversation_id", "merchant_id", "send_as", "trigger_id", "template_name", "template_params", "body", "cta", "suppression_key", "rationale"):
            self.assertIn(req_field, act1)

        # Engaged reply (Example 2.4)
        rep1 = self.client.post("/v1/reply", json={
            "conversation_id": act1["conversation_id"],
            "merchant_id": "m_001_drmeera_dentist_delhi",
            "from_role": "merchant",
            "message": "Yes please send the abstract. Also draft the patient WhatsApp.",
            "received_at": "2026-04-26T10:42:00Z",
            "turn_number": 2,
        }).json()
        self.assertEqual(rep1["action"], "send")
        self.assertNotEqual(rep1["body"], act1["body"])

        # Off-topic curveball (Example 2.7)
        rep_gst = self.client.post("/v1/reply", json={
            "conversation_id": act1["conversation_id"],
            "merchant_id": "m_001_drmeera_dentist_delhi",
            "from_role": "merchant",
            "message": "Btw can you also help me with my GST filing this month?",
            "received_at": "2026-04-26T10:44:00Z",
            "turn_number": 3,
        }).json()
        self.assertEqual(rep_gst["action"], "send")
        self.assertIn("GST", rep_gst["body"])

        # Intent transition (Example 4.2): no qualifying words
        rep_int = self.client.post("/v1/reply", json={
            "conversation_id": "conv_intent_test",
            "merchant_id": "m_001_drmeera_dentist_delhi",
            "from_role": "merchant",
            "message": "Ok lets do it. Whats next?",
            "received_at": "2026-04-26T10:45:00Z",
            "turn_number": 2,
        }).json()
        self.assertEqual(rep_int["action"], "send")
        low = rep_int["body"].lower()
        self.assertTrue(any(w in low for w in ("done", "sending", "draft", "here", "confirm", "proceed", "next")))
        self.assertFalse(any(w in low for w in ("would you", "do you", "can you tell", "what if", "how about")))

        # Anti-repetition: sending same prompt again must not emit identical body
        rep_int2 = self.client.post("/v1/reply", json={
            "conversation_id": "conv_intent_test",
            "merchant_id": "m_001_drmeera_dentist_delhi",
            "from_role": "merchant",
            "message": "Ok lets do it. Whats next?",
            "received_at": "2026-04-26T10:46:00Z",
            "turn_number": 3,
        }).json()
        self.assertNotEqual(rep_int["body"], rep_int2.get("body"))

        # Auto-reply handling (Example 2.5 & 4.1)
        auto1 = self.client.post("/v1/reply", json={
            "conversation_id": "conv_auto_a", "merchant_id": "m_002_bharat_dentist_mumbai",
            "from_role": "merchant", "message": "Thank you for contacting us! Our team will respond shortly.",
            "received_at": "2026-04-26T10:47:00Z", "turn_number": 2,
        }).json()
        self.assertEqual(auto1["action"], "wait")
        auto2 = self.client.post("/v1/reply", json={
            "conversation_id": "conv_auto_b", "merchant_id": "m_002_bharat_dentist_mumbai",
            "from_role": "merchant", "message": "Thank you for contacting us! Our team will respond shortly.",
            "received_at": "2026-04-26T10:48:00Z", "turn_number": 3,
        }).json()
        self.assertEqual(auto2["action"], "end")

        # Stop & hostility
        stop_res = self.client.post("/v1/reply", json={
            "conversation_id": "conv_stop", "merchant_id": "m_003_studio11_salon_hyderabad",
            "from_role": "merchant", "message": "stop", "received_at": "2026-04-26T10:49:00Z", "turn_number": 2,
        }).json()
        self.assertEqual(stop_res["action"], "end")

        hostile_res = self.client.post("/v1/reply", json={
            "conversation_id": "conv_hostile", "merchant_id": "m_004_glamour_salon_pune",
            "from_role": "merchant", "message": "Stop messaging me. This is useless spam.",
            "received_at": "2026-04-26T10:50:00Z", "turn_number": 2,
        }).json()
        self.assertEqual(hostile_res["action"], "end")

        # Customer-scoped trigger push + tick + slot reply (Example 2.9)
        self.client.post("/v1/context", json={
            "scope": "trigger", "context_id": "trg_003_recall_due_priya", "version": 1,
            "payload": self.triggers["trg_003_recall_due_priya"], "delivered_at": "2026-04-26T10:55:00Z",
        })
        tick_cust = self.client.post("/v1/tick", json={
            "now": "2026-04-26T11:00:00Z", "available_triggers": ["trg_003_recall_due_priya"]
        }).json()
        self.assertEqual(len(tick_cust["actions"]), 1)
        cust_act = tick_cust["actions"][0]
        self.assertEqual(cust_act["send_as"], "merchant_on_behalf")
        self.assertEqual(cust_act["customer_id"], "c_001_priya_for_m001")
        self.assertIn("Priya", cust_act["body"])

        cust_rep = self.client.post("/v1/reply", json={
            "conversation_id": cust_act["conversation_id"],
            "merchant_id": "m_001_drmeera_dentist_delhi",
            "customer_id": "c_001_priya_for_m001",
            "from_role": "customer",
            "message": "1",
            "received_at": "2026-04-26T11:02:00Z",
            "turn_number": 2,
        }).json()
        self.assertEqual(cust_rep["action"], "send")
        self.assertIn("Wed 5 Nov, 6pm", cust_rep["body"])

    def test_concurrency_10_rps_context_preservation(self):
        def push_one(i: int):
            return self.client.post("/v1/context", json={
                "scope": "merchant",
                "context_id": f"m_conc_{i}",
                "version": 1,
                "payload": {"merchant_id": f"m_conc_{i}", "category_slug": "dentists", "identity": {"name": f"Clinic {i}"}},
                "delivered_at": "2026-04-26T10:00:00Z",
            }).status_code

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=10) as ex:
            codes = list(ex.map(push_one, range(30)))
        elapsed = time.time() - t0
        self.assertTrue(all(c == 200 for c in codes))
        hz = self.client.get("/v1/healthz").json()
        self.assertEqual(hz["contexts_loaded"]["merchant"], 30)
        self.assertLess(elapsed, 3.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
