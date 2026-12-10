import importlib.util
from pathlib import Path
import unittest

script = Path(__file__).resolve().parents[1] / "Scripts" / "summarize-bandwidth.py"
spec = importlib.util.spec_from_file_location("bandwidth", script)
bandwidth = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bandwidth)


class SampledBandwidthTests(unittest.TestCase):
    def test_weights_partial_samples_and_excludes_idle_gaps(self):
        # GPU rates are 20, 120 and 110 GB/s. The last sample spans two seconds.
        samples = [
            {"uptime": t, "GFX DCS RD": gpu * 10**9, "GFX DCS WR": 0,
             "DCS RD": system * 10**9, "DCS WR": 0}
            for t, gpu, system in [(0, 0, 0), (1, 20, 30), (2, 140, 150), (4, 360, 390)]
        ]
        windows = [{"startUptime": a, "endUptime": b, "confirmedTokens": 1}
                   for a, b in [(0, 0.5), (1.25, 1.5), (1.75, 3)]]
        report = bandwidth.summarize(samples, windows, peak_gb_s=120)
        profile = report["sampled_bandwidth_during_decode"]
        self.assertEqual(profile["intervals_overlapping_decode"], 3)
        self.assertEqual(profile["decode_seconds_covered"], 2)
        self.assertEqual(profile["longest_counter_interval_seconds"], 2)
        self.assertEqual(profile["gpu"]["p50_GB_s"], 110)
        self.assertEqual(profile["gpu"]["p95_GB_s"], 120)
        self.assertEqual(profile["system"]["p50_GB_s"], 120)
        self.assertEqual(profile["gpu"]["fraction_of_decode_time_at_or_above_rated_percent"],
                         {"80": 0.75, "90": 0.75, "100": 0.25})
        self.assertEqual(profile["system"]["fraction_of_decode_time_at_or_above_rated_percent"]["100"], 0.75)
        self.assertEqual(report["gpu_dram_GB_per_second"], 90)
        isolated = bandwidth.summarize(samples, [{"startUptime": 2, "endUptime": 4, "confirmedTokens": 1}])
        self.assertEqual(isolated["sampled_bandwidth_during_decode"]["gpu"], {"p50_GB_s": 110, "p95_GB_s": 110})
