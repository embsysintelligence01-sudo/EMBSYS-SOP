import tempfile
import unittest
from pathlib import Path

import numpy as np

from engines.Jeweltracker.identity_verification.core import Detection, Verification, assignment


class IdentityVerificationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.lab = Verification(self.encode, Path(temp.name) / "run")
        self.a = self.det("a", 0, (0, 0))
        self.b = self.det("b", 1, (20, 0))
        self.stone = np.zeros((80, 80), bool)
        self.stone[40:, :] = True
        self.lab.register(1, {"A": self.a, "B": self.b})

    @staticmethod
    def encode(crops):
        return [crop.mean(axis=(0, 1)) for crop in crops]

    @staticmethod
    def det(key, color, origin, tracker=None, whole=True, size=12, component_of=None):
        image = np.zeros((size, size, 3), np.uint8)
        image[..., color] = 255
        return Detection(key, image, np.ones((size, size), bool), origin, tracker, whole, component_of)

    def finish(self, after=()):
        self.lab.end(4)
        if after:
            self.lab.after(5, after)
        self.lab.close()
        return self.lab.stop()[0]

    def test_global_match_with_abstention_and_competing_swap(self):
        self.assertEqual(assignment(np.array([[.99, .94], [.93, .83]]), .8, .04), {0: 1, 1: 0})
        self.assertEqual(assignment(np.array([[.96, .95], [.95, .96]]), .8, .04), {})
        self.assertEqual(assignment(np.array([[.65], [.64]]), .8, .04), {})

    def test_direct_verified_contact_corrects_tracker_swap_and_needs_no_return(self):
        self.lab.inventory(2, [self.a, self.b])
        snapshot = self.lab.begin("recording", 2.5, "PROVISIONAL", "B")
        moved = self.det("contact", 0, (0, 45), "B")
        bench = self.det("bench", 1, (20, 0), "A")
        self.assertEqual(self.lab.during(3, [moved, bench], self.stone, self.stone), "A")
        with np.load(self.lab.directory / snapshot) as saved:
            self.assertEqual(saved["timestamp"], 2)
            self.assertEqual(saved["jewel_ids"].tolist(), ["A", "B"])
        result = self.finish()
        self.assertEqual((result["predicted_jewel_id"], result["method"]), ("A", "DIRECT"))
        self.assertTrue(result["during"][0]["identities"]["contact"]["tracker_disagrees"])

    def test_partial_transfer_recovers_after_return_to_changed_home(self):
        self.lab.begin("partial", 2, "UNASSIGNED")
        remainder = self.det("remaining", 0, (0, 0), size=8)
        fragment = self.det("fragment", 0, (5, 45), whole=False, size=6)
        self.assertIsNone(self.lab.during(3, [remainder, self.b, fragment], self.stone, self.stone))
        self.assertEqual(self.lab.images_encoded, 2)
        returned = self.det("returned", 0, (35, 0))
        result = self.finish([returned, self.b])
        self.assertEqual((result["predicted_jewel_id"], result["method"]), ("A", "RECOVERED"))
        self.assertEqual(result["after"][0]["changes"]["A"]["relative_change_px"], 35)

    def test_full_transfer_resolves_with_return_view_and_refreshes_next_snapshot(self):
        def changed(key, color, position):
            image = np.full((12, 12, 3), color, np.uint8)
            return Detection(key, image, np.ones((12, 12), bool), position)

        self.lab.begin("full", 2, "PROVISIONAL", "B")
        contact = changed("contact", [150, 132, 0], (0, 45))
        self.assertIsNone(self.lab.during(3, [contact, self.b], self.stone, self.stone))
        self.lab.end(4)
        self.lab.after(5, [changed("new-home", [240, 65, 0], (35, 0)), self.b])
        self.lab.close()
        snapshot = self.lab.begin("next", 6, "UNASSIGNED")
        with np.load(self.lab.directory / snapshot) as saved:
            self.assertEqual(saved["timestamp"], 5)
            np.testing.assert_allclose(saved["home_0"], [40.5, 5.5])
        result = self.lab.stop()[0]
        self.assertEqual((result["predicted_jewel_id"], result["method"]), ("A", "RECOVERED"))

    def test_verified_component_links_to_whole_without_home_departure(self):
        self.lab.begin("partial", 2, "UNASSIGNED")
        fragment = self.det("fragment", 0, (5, 45), whole=False, size=6, component_of="a")
        self.assertIsNone(self.lab.during(3, [self.a, self.b, fragment], self.stone, self.stone))
        self.assertEqual(self.finish()["predicted_jewel_id"], "A")

    def test_appearance_and_motion_do_not_replace_verified_contact(self):
        self.lab.begin("recording", 2, "UNASSIGNED")
        moved = self.det("contact", 0, (0, 45))
        self.assertIsNone(self.lab.during(3, [moved, self.b], self.stone))
        self.assertIsNone(self.finish([self.a, self.b])["predicted_jewel_id"])

    def test_two_arrivals_confirm_recording_identity_before_verified_rubbing(self):
        self.lab.begin("early", 2, "UNASSIGNED")
        moved = self.det("stone", 0, (0, 45))
        self.lab.during(3, [moved, self.b], self.stone)
        self.assertEqual(("A", None), self.lab.active.recording_identity())
        self.lab.during(3.4, [moved, self.b], self.stone)
        self.assertEqual(("A", "A"), self.lab.active.recording_identity())
        result = self.finish()
        self.assertEqual("A", result["arrival_confirmed_id"])
        self.assertIsNone(result["predicted_jewel_id"])

    def test_conflicting_contact_quarantines_initial_direct_assignment(self):
        self.lab.begin("recording", 2, "PROVISIONAL")
        moved_a = self.det("a", 0, (0, 45))
        moved_b = self.det("b", 1, (20, 45))
        self.assertEqual(self.lab.during(3, [moved_a, self.b], self.stone, self.stone), "A")
        self.lab.during(3.5, [self.a, moved_b], self.stone, self.stone)
        result = self.finish()
        self.assertIsNone(result["predicted_jewel_id"])
        self.assertEqual(result["method"], "CONFLICTING_CONTACT")

    def test_home_change_does_not_claim_fragment_with_ambiguous_appearance(self):
        self.lab.begin("partial", 2, "UNASSIGNED")
        image = np.full((7, 7, 3), [255, 255, 0], np.uint8)
        fragment = Detection("fragment", image, np.ones((7, 7), bool), (5, 45), whole=False)
        self.lab.during(3, [self.b, fragment], self.stone, self.stone)
        self.assertIsNone(self.finish([self.det("return", 0, (35, 0)), self.b])["predicted_jewel_id"])

class LiveIdentityVerificationTest(unittest.TestCase):
    def test_live_sampler_corrects_id_and_writes_return_analysis_after_stop(self):
        import json
        from types import SimpleNamespace
        from engines.Jeweltracker.identity_verification.live import LiveVerification

        messages = []
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        output = Path(temp.name) / "identity-experiment"
        lab = LiveVerification(output, lambda msg, _: messages.append(msg),
                               {"demo": IdentityVerificationTest.encode})
        try:
            a = IdentityVerificationTest.det("a", 0, (0, 0))
            b = IdentityVerificationTest.det("b", 1, (20, 0))
            lab.register(7, 1, {"J1": a, "J2": b})
            lab.begin(7, "cycle", 2, "UNASSIGNED", None)
            stone = (0, 40, 80, 80)
            mask = np.ones((12, 12), np.uint8)
            gold = SimpleNamespace(origin=(0, 45), mask=mask)
            other = SimpleNamespace(origin=(20, 0), mask=mask.copy())
            moved = np.zeros((80, 80, 3), np.uint8)
            moved[45:57, :12, 0] = moved[:12, 20:32, 1] = 255
            claims = [SimpleNamespace(id=2, det_seen=3, det_mask=mask)]
            lab.sample(7, 3, moved, [gold, other], claims, stone,
                       dict(origin=(0, 45), mask=mask, cycle_token="cycle"))
            home = np.zeros_like(moved)
            home[:12, 35:47, 0] = home[:12, 20:32, 1] = 255
            back = SimpleNamespace(origin=(35, 0), mask=mask)
            lab.sample(7, 4, home, [back, other], [], stone, None)
            lab.finish(7, "cycle", 5)
        finally:
            lab.stop()
        report = json.loads((output / "batch-7" / "comparison.json").read_text())
        row = report["demo"]["activities"][0]
        self.assertEqual((row["method"], row["predicted_jewel_id"]), ("DIRECT", "J1"))
        self.assertTrue(row["during"][0]["identities"]["d0"]["tracker_disagrees"])
        self.assertEqual(row["after"][0]["changes"]["J1"]["relative_change_px"], 35)
        self.assertTrue(any("assigned to J1" in message for message in messages))


if __name__ == "__main__":
    unittest.main()
