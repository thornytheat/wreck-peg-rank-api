"""Regression tests for rule-epoch binding rulings, mixed-generation rejection, and re-registration."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from wreck_peg_rank.conserve_audit import generate_synthetic_specimens
from wreck_peg_rank.http_api import create_http_server
from wreck_peg_rank.hull_archive import HullArchiveStore
from wreck_peg_rank.pipeline import WreckPegPipeline
from wreck_peg_rank.soak_ranker.contracts import RuleEpochMismatchError

V3_WEIGHTS = [0.3, -0.2, 0.25, 0.1, 0.28, 0.15, -0.2]


def _record_dict(specimen_id: str, rule_epoch: str, shard_id: str, **overrides) -> dict:
    body = {
        "specimen_id": specimen_id,
        "plan_code": "PEG-1500-MID",
        "tank_slot": f"TANK-01-{specimen_id[-2:]}",
        "desalt_hours": 96.0,
        "max_moisture_pct": 320.0,
        "basic_density_g_cm3": 0.35,
        "peg_molecular_weight": 1500.0,
        "bath_temp_c": 40.0,
        "bath_conc_pct": 30.0,
        "soak_duration_h": 200.0,
        "chloride_ppm": 90.0,
        "volume_dm3": 14.0,
        "thickness_mm": 70.0,
        "target_retention": 0.8,
        "rule_epoch": rule_epoch,
        "shard_id": shard_id,
    }
    body.update(overrides)
    return body


class TestEpochBindingRuling(unittest.TestCase):
    def test_new_epoch_first_batch_ranks_and_keeps_original_epoch(self) -> None:
        pipe = WreckPegPipeline(":memory:")
        try:
            pipe.register_rule_epoch("peg-v3.0", initial_weights=V3_WEIGHTS, learning_rate=0.05)
            specs = [r.to_dict() for r in generate_synthetic_specimens(count=8, rule_epoch="peg-v3.0", seed=77)]
            result = pipe.process_batch("nb-001", specs, rule_epoch="peg-v3.0", shard_id="sh-v3", batch_size=4)

            self.assertEqual(result["rule_epoch"], "peg-v3.0")
            self.assertEqual(len(result["ranked_plans"]), 8)
            self.assertEqual({item["rule_epoch"] for item in result["ranked_plans"]}, {"peg-v3.0"})
            self.assertEqual(result["norm_binding"], {"calibration_epoch": "peg-v2.1", "decision": "inherit_baseline"})
            self.assertEqual(result["checkpoint_revision"], 1)

            ckpt = pipe.store.get_checkpoint("peg-v3.0")
            assert ckpt is not None
            self.assertEqual(ckpt.revision, 1)
            self.assertEqual(ckpt.step_index, 1)

            binding = pipe.store.get_epoch_binding("peg-v3.0")
            assert binding is not None
            self.assertEqual(binding.decision, "inherit_baseline")
            self.assertEqual(binding.calibration_epoch, "peg-v2.1")
        finally:
            pipe.close()

    def test_binding_receipt_survives_restart_and_second_batch_ranks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "restart.sqlite3")
            pipe = WreckPegPipeline(db_path=db_path)
            try:
                pipe.register_rule_epoch("peg-v3.0", initial_weights=V3_WEIGHTS)
                specs = [r.to_dict() for r in generate_synthetic_specimens(count=6, rule_epoch="peg-v3.0", seed=11)]
                pipe.process_batch("nb-001", specs, rule_epoch="peg-v3.0", shard_id="sh-1", batch_size=3)
                binding_before = pipe.store.get_epoch_binding("peg-v3.0")
            finally:
                pipe.close()

            reopened = WreckPegPipeline(db_path=db_path)
            try:
                binding_after = reopened.store.get_epoch_binding("peg-v3.0")
                self.assertEqual(binding_before, binding_after)
                assert binding_after is not None
                self.assertEqual(binding_after.decision, "inherit_baseline")

                specs2 = [r.to_dict() for r in generate_synthetic_specimens(count=6, rule_epoch="peg-v3.0", seed=12)]
                result = reopened.process_batch("nb-002", specs2, rule_epoch="peg-v3.0", shard_id="sh-2", batch_size=3)
                self.assertEqual(len(result["ranked_plans"]), 6)
                ckpt = reopened.store.get_checkpoint("peg-v3.0")
                assert ckpt is not None
                self.assertEqual(ckpt.revision, 2)
            finally:
                reopened.close()

    def test_config_epochs_are_self_calibrated_at_boot(self) -> None:
        pipe = WreckPegPipeline(":memory:")
        try:
            for epoch in ("peg-v2.1", "peg-v2.2"):
                binding = pipe.store.get_epoch_binding(epoch)
                assert binding is not None
                self.assertEqual(binding.decision, "self_calibrated")
                self.assertEqual(binding.calibration_epoch, epoch)
        finally:
            pipe.close()

    def test_first_binding_ruling_is_never_overwritten(self) -> None:
        store = HullArchiveStore(":memory:")
        try:
            first = store.record_epoch_binding("peg-v3.0", "peg-v2.1", "inherit_baseline")
            second = store.record_epoch_binding("peg-v3.0", "peg-v3.0", "self_calibrated")
            self.assertEqual(first, second)
            self.assertEqual(second.decision, "inherit_baseline")
            snap = store.snapshot()
            self.assertEqual(len(snap.epoch_bindings), 1)
            self.assertEqual(snap.epoch_bindings[0].calibration_epoch, "peg-v2.1")
        finally:
            store.close()

    def test_five_state_audit_passes_for_inherited_epoch(self) -> None:
        pipe = WreckPegPipeline(":memory:")
        try:
            pipe.register_rule_epoch("peg-v3.0", initial_weights=V3_WEIGHTS)
            specs = [r.to_dict() for r in generate_synthetic_specimens(count=10, rule_epoch="peg-v3.0", seed=55)]
            result = pipe.process_batch(
                "nb-equiv", specs, rule_epoch="peg-v3.0", shard_id="sh-eq", batch_size=3, verify_equivalence=True,
            )
            self.assertTrue(result["five_state_audit"]["equivalent"])
        finally:
            pipe.close()


class TestMixedGenerationRejection(unittest.TestCase):
    def test_mixed_old_and_new_epoch_batch_rejected_and_checkpoint_frozen(self) -> None:
        pipe = WreckPegPipeline(":memory:")
        try:
            records = [_record_dict(f"HULL-A{idx:02d}", "peg-v2.1", "sh-mix") for idx in range(3)]
            records += [_record_dict(f"HULL-B{idx:02d}", "peg-v2.2", "sh-mix") for idx in range(3)]
            before_21 = pipe.store.get_checkpoint("peg-v2.1")
            before_22 = pipe.store.get_checkpoint("peg-v2.2")
            assert before_21 is not None and before_22 is not None
            batch_count_before = pipe.store.snapshot().batch_count

            with self.assertRaises(RuleEpochMismatchError):
                pipe.process_batch("mix-001", records, rule_epoch="peg-v2.1", shard_id="sh-mix", batch_size=2)

            after_21 = pipe.store.get_checkpoint("peg-v2.1")
            after_22 = pipe.store.get_checkpoint("peg-v2.2")
            assert after_21 is not None and after_22 is not None
            self.assertEqual(before_21, after_21)
            self.assertEqual(before_22, after_22)
            self.assertEqual(pipe.store.snapshot().batch_count, batch_count_before)

            # Rejected batches persist no receipt: resubmission must fail again, never replay.
            with self.assertRaises(RuleEpochMismatchError):
                pipe.process_batch("mix-001", records, rule_epoch="peg-v2.1", shard_id="sh-mix", batch_size=2)
        finally:
            pipe.close()

    def test_fully_foreign_epoch_batch_rejected(self) -> None:
        pipe = WreckPegPipeline(":memory:")
        try:
            records = [_record_dict(f"HULL-C{idx:02d}", "peg-v2.1", "sh-f") for idx in range(4)]
            with self.assertRaises(RuleEpochMismatchError):
                pipe.process_batch("foreign-001", records, rule_epoch="peg-v2.2", shard_id="sh-f")
            ckpt = pipe.store.get_checkpoint("peg-v2.2")
            assert ckpt is not None
            self.assertEqual(ckpt.revision, 0)
            self.assertEqual(ckpt.step_index, 0)
        finally:
            pipe.close()

    def test_inert_padding_with_foreign_epoch_does_not_trigger_rejection(self) -> None:
        pipe = WreckPegPipeline(":memory:")
        try:
            records = [_record_dict(f"HULL-D{idx:02d}", "peg-v2.1", "sh-p") for idx in range(3)]
            records.append(_record_dict("", "peg-v2.2", "sh-p", is_padding=True, plan_code="PAD", tank_slot="TANK-00-PAD"))
            result = pipe.process_batch("pad-001", records, rule_epoch="peg-v2.1", shard_id="sh-p", batch_size=2)
            self.assertEqual(len(result["ranked_plans"]), 3)
            self.assertEqual(result["intake"]["padding_masked"], 1)
        finally:
            pipe.close()


class TestReRegistrationSafety(unittest.TestCase):
    def test_reregister_modified_params_preserves_reconciliation_and_checkpoint(self) -> None:
        pipe = WreckPegPipeline(":memory:")
        try:
            specs = [r.to_dict() for r in generate_synthetic_specimens(count=6, rule_epoch="peg-v2.1", seed=31)]
            first = pipe.process_batch("b-1", specs, rule_epoch="peg-v2.1", shard_id="s-1", batch_size=3)
            ckpt_before = pipe.store.get_checkpoint("peg-v2.1")
            binding_before = pipe.store.get_epoch_binding("peg-v2.1")
            assert ckpt_before is not None and binding_before is not None

            pipe.register_rule_epoch("peg-v2.1", initial_weights=[9.9] * 7, learning_rate=0.5, l2_penalty=0.5, max_grad_norm=0.5)

            ckpt_after = pipe.store.get_checkpoint("peg-v2.1")
            binding_after = pipe.store.get_epoch_binding("peg-v2.1")
            assert ckpt_after is not None and binding_after is not None
            self.assertEqual(ckpt_before, ckpt_after)
            self.assertEqual(binding_before, binding_after)

            stored = pipe.store.get_rule_epoch("peg-v2.1")
            assert stored is not None
            self.assertEqual(stored.learning_rate, 0.5)

            replay = pipe.process_batch("b-1", specs, rule_epoch="peg-v2.1", shard_id="s-1", batch_size=3)
            self.assertTrue(replay["replayed"])
            self.assertEqual(replay["weights"], first["weights"])
            self.assertEqual(replay["consistency"], first["consistency"])
        finally:
            pipe.close()

    def test_reregister_new_epoch_keeps_inherit_binding_and_receipts(self) -> None:
        pipe = WreckPegPipeline(":memory:")
        try:
            pipe.register_rule_epoch("peg-v3.0", initial_weights=V3_WEIGHTS)
            specs = [r.to_dict() for r in generate_synthetic_specimens(count=4, rule_epoch="peg-v3.0", seed=9)]
            first = pipe.process_batch("nb-1", specs, rule_epoch="peg-v3.0", shard_id="sh-r", batch_size=2)

            pipe.register_rule_epoch("peg-v3.0", initial_weights=[1.0] * 7, learning_rate=0.01)
            binding = pipe.store.get_epoch_binding("peg-v3.0")
            assert binding is not None
            self.assertEqual(binding.decision, "inherit_baseline")

            replay = pipe.process_batch("nb-1", specs, rule_epoch="peg-v3.0", shard_id="sh-r", batch_size=2)
            self.assertTrue(replay["replayed"])
            self.assertEqual(replay["weights"], first["weights"])
            ckpt = pipe.store.get_checkpoint("peg-v3.0")
            assert ckpt is not None
            self.assertEqual(ckpt.revision, 1)
        finally:
            pipe.close()


class TestHttpEpochBindingFlow(unittest.TestCase):
    def _http_json(self, url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(url, data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_http_register_rank_mixed_reject_and_archive_bindings(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            status, created = self._http_json(
                f"{base}/wreck/rules", method="POST",
                body={"rule_epoch": "peg-v3.0", "initial_weights": V3_WEIGHTS, "learning_rate": 0.05},
            )
            self.assertEqual(status, 201)
            self.assertEqual(created["rule_epoch"], "peg-v3.0")

            specs = [r.to_dict() for r in generate_synthetic_specimens(count=5, rule_epoch="peg-v3.0", seed=21)]
            status, ranked = self._http_json(
                f"{base}/wreck/peg/rank", method="POST",
                body={"batch_id": "http-v3-1", "shard_id": "sh-http", "rule_epoch": "peg-v3.0",
                      "batch_size": 3, "records": specs},
            )
            self.assertEqual(status, 200)
            self.assertEqual(len(ranked["ranked_plans"]), 5)
            self.assertEqual({item["rule_epoch"] for item in ranked["ranked_plans"]}, {"peg-v3.0"})
            self.assertEqual(ranked["norm_binding"]["decision"], "inherit_baseline")

            mixed = [_record_dict("HULL-M01", "peg-v3.0", "sh-http2"), _record_dict("HULL-M02", "peg-v2.1", "sh-http2")]
            status, err = self._http_json(
                f"{base}/wreck/peg/rank", method="POST",
                body={"batch_id": "http-mix-1", "shard_id": "sh-http2", "rule_epoch": "peg-v3.0", "records": mixed},
            )
            self.assertEqual(status, 400)
            self.assertIn("rejected as a whole", err["error"])

            status, archive = self._http_json(f"{base}/wreck/archive")
            self.assertEqual(status, 200)
            bindings = {b["rule_epoch"]: b for b in archive["epoch_bindings"]}
            self.assertEqual(bindings["peg-v3.0"]["decision"], "inherit_baseline")
            self.assertEqual(bindings["peg-v3.0"]["calibration_epoch"], "peg-v2.1")
            self.assertEqual(bindings["peg-v2.1"]["decision"], "self_calibrated")
            ckpts = {c["rule_epoch"]: c for c in archive["checkpoints"]}
            self.assertEqual(ckpts["peg-v3.0"]["revision"], 1)
        finally:
            server.shutdown()
            server.server_close()
            server.pipeline.close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
