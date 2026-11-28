"""Production export references original purity PDF; independent export is preserved."""

import sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "engines/Packetsealing_001/tests"),
    str(ROOT / "engines/Packetsealing_001"),
    str(ROOT / "engines/Jeweltracker"),
    str(ROOT),
]
import test_evidence as fixtures
from engines.sealing.evidence import export_session, ffmpeg_path


class CentralExportTests(unittest.TestCase):
    def test_production_skips_purity_copy_and_keeps_existing_report_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            purity = root / "purity"
            purity.mkdir()
            original = b"%PDF-1.4\noriginal purity report"
            (purity / "report.pdf").write_bytes(original)
            sealing = root / "sealing"
            sealing.mkdir()
            work, recorder, flow = fixtures.EvidenceTests().fixture(sealing)
            flow.central_report_publication = True
            flow.testing_session = dict(
                directory=str(purity),
                jewels=[
                    dict(
                        id=1,
                        rubbed=True,
                        acid_done=True,
                        prediction=dict(prediction="gold_22k", confidence=0.98),
                    )
                ],
            )
            result = export_session(
                sealing, work, recorder, flow, 102.9, "Complete", ffmpeg_path()
            )
            self.assertFalse((sealing / "jewel_testing_report.pdf").exists())
            self.assertEqual((purity / "report.pdf").read_bytes(), original)
            self.assertEqual(
                (sealing / result["testing_session"]["report"]).resolve(),
                purity / "report.pdf",
            )
            import subprocess

            text = subprocess.check_output(
                ["pdftotext", str(sealing / "report.pdf"), "-"], text=True
            )
            self.assertIn("J1 | Jewel testing result", text)
            self.assertIn("GOLD_22K", text)
