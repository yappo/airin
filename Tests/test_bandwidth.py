import csv
import importlib.util
import tempfile
from pathlib import Path
import unittest

script = Path(__file__).resolve().parents[1] / "Scripts" / "summarize-bandwidth.py"
spec = importlib.util.spec_from_file_location("bandwidth", script)
bandwidth = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bandwidth)
eval_spec = importlib.util.spec_from_file_location("evaluate", script.with_name("evaluate.py"))
evaluate = importlib.util.module_from_spec(eval_spec)
eval_spec.loader.exec_module(evaluate)


class SampledBandwidthTests(unittest.TestCase):
    def test_decode_report_counts_system_reads_and_writes_once(self):
        # A three-second gap with heavy unrelated traffic must be excluded.
        samples = [
            {"uptime": t, "DCS RD": rd * 10**9, "DCS WR": wr * 10**9,
             "GFX DCS RD": t * 40 * 10**9, "GFX DCS WR": t * 2 * 10**9}
            for t, rd, wr in [(0, 0, 0), (1, 100, 8), (4, 400, 68), (5, 500, 76)]
        ]
        windows = [dict(startUptime=t, endUptime=t + 1, confirmedTokens=60) for t in (0, 4)]
        opts = dict(peak_gb_s=evaluate.M4_PEAK_GB_S)
        full = bandwidth.summarize(samples, windows, **opts)
        self.assertEqual(full["gpu_dram_GB_per_second"], 42)
        timeline = bandwidth.resident_timeline(samples, windows, 0, 5, **opts)
        for group in (full, timeline["after_half_wall_time"], timeline["last_five_wall_minutes"],
                      timeline["five_minute_bins"][0]):
            message = evaluate.format_decode_memory(evaluate.decode_memory(group))
            self.assertEqual(message, "system DRAM 108.00 GB/s (90.0% of 120 GB/s), "
                             "100.00 GB/s read, 8.00 GB/s written, 1.800 GB/confirmed token")
        unknown = bandwidth.summarize(samples, windows)
        self.assertNotIn("%", evaluate.format_decode_memory(unknown))

    def test_thermal_uses_only_generation_and_keeps_physical_and_limit_states_separate(self):
        samples = []
        for t in (0, 1, 2):
            sensors = dict(Tg0G=60 + 8*t, Tg0H=64 + 8*t, Tp01=50, Te05=60)
            limits = dict(P3=18_000_000 * min(t, 1), NO_CLTM=6_000_000 * min(t, 1),
                          OFF=24_000_000 * max(t-1, 0))
            power = dict(PWR_ZONE=3_000_000 * t, OTHER=21_000_000 * t)
            row = dict(uptime=t, sensors_c=sensors, state=t, low_power_mode=False,
                       gpu_cltm_24Mticks=limits, gpu_power_24Mticks=power)
            samples.append(dict.fromkeys(bandwidth.COUNTERS, t * 10**9) |
                           {"uptime": t, "thermal": row, "GPUPH OFF": 0, "GPUPH P15": 24_000_000 * t})
        windows = [dict(startUptime=a, endUptime=b, confirmedTokens=1)
                   for a, b in [(0, .25), (.5, .75), (1, 1.5)]]
        report = bandwidth.summarize(samples, windows)
        self.assertEqual(report["gpu_reported_state_fraction"]["P15"], 1)
        t = report["thermal"]
        self.assertEqual(t["gpu_sensors"], dict(coverage=1, mean_c=68.5, peak_neighboring_sample_c=80))
        self.assertEqual(t["cpu_sensors"]["mean_c"], 55)
        self.assertEqual(t["gpu_cltm"]["p_state_fraction"], .375)
        self.assertEqual(t["gpu_power"]["fractions"]["PWR_ZONE"], .125)
        self.assertEqual(t["low_power_mode"]["fractions"], {"off": 1})
        self.assertEqual(t["macos_thermal_state"]["fractions"], {"0": .5, "1": .5})

    def test_thermal_omits_resets_clock_mismatch_and_sensor_gaps(self):
        windows = [dict(startUptime=0, endUptime=5, confirmedTokens=5)]
        def reading(t, ticks, **extras):
            return dict(thermal=dict(uptime=t, gpu_cltm_24Mticks=dict(P3=ticks, NO_CLTM=0, OFF=0),
                                     **extras))
        samples = [reading(0, 100), reading(1, 0, sensors_c=dict(Tg0G=41)),
                   reading(2, 400, sensors_c=dict(Tg0G=43)), reading(5, 72_000_400, sensors_c=dict(Tg0G=79))]
        t = bandwidth.thermal_during_decode(samples, windows)
        self.assertEqual(t, {"gpu_sensors": dict(coverage=.2, mean_c=42, peak_neighboring_sample_c=43)})
        self.assertIsNone(bandwidth.thermal_during_decode([{}, {}], windows))
        self.assertIsNone(bandwidth.thermal_during_decode(samples[:2], windows))

    def test_thermal_csv_keeps_idle_time_and_unavailable_channels_blank(self):
        samples = [dict.fromkeys(bandwidth.COUNTERS, t * 10**9) |
                   dict(uptime=t, thermal=dict(uptime=t, sensors_c=dict(Tg0G=40+t)))
                   for t in range(26)]
        windows = [dict(startUptime=a, endUptime=a+1, confirmedTokens=5, job="002") for a in (1, 22)]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "thermal.csv"
            bandwidth.write_thermal_csv(out, [{"uptime": 1}], windows)
            self.assertFalse(out.exists())
            bandwidth.write_thermal_csv(out, samples, windows)
            with out.open() as f:
                rows = list(csv.DictReader(f))
        self.assertEqual([r["elapsed_s"] for r in rows], ["0", "10", "20"])
        self.assertEqual([r["gpu_mean_c"] for r in rows], ["41.5", "", "62.5"])
        self.assertEqual([r["jobs"] for r in rows], ["002", "", "002"])
        self.assertTrue(all(r["gpu_cltm_p_fraction"] == "" for r in rows))
        self.assertEqual(rows[1]["tokens_per_second"], "")

    def test_resident_late_rate_uses_wall_time_and_complete_rounds(self):
        samples = [dict.fromkeys(bandwidth.COUNTERS, t * 10**9) | {"uptime": t}
                   for t in range(0, 1101, 100)]
        windows = [dict(startUptime=a, endUptime=b, confirmedTokens=count) for a, b, count in
                   [(90, 101, 150), (110, 120, 100), (399, 401, 10),
                    (710, 712, 8), (990, 1000, 100), (1000, 1001, 20)]]
        result = bandwidth.resident_timeline(samples, windows, 100, 1000)
        self.assertEqual([b["confirmed_tokens"] for b in result["five_minute_bins"]], [110, 0, 108])
        self.assertEqual(result["after_half_wall_time"]["confirmed_tokens_per_second"], 9)
        self.assertEqual(result["last_five_wall_minutes"]["decode_seconds"], 12)
        for a, b in [(100, 100), (-1, 100), (100, 1200)]:
            with self.assertRaises(ValueError):
                bandwidth.resident_timeline(samples, windows, a, b)

    def test_device_gauge_uses_its_own_clock_and_excludes_gaps(self):
        rows = []
        for t, stamp, value in [(0, 0.01, 5), (1, 1.1, 80), (2, 2.00, 10),
                                (3, 3.05, 100), (4, 4.05, 0), (5, 5.05, 2)]:
            row = {key: t * 100 for key in bandwidth.COUNTERS}
            row.update(uptime=t, gpu_utilization_uptime=stamp, system_gpu_device_utilization_percent=value)
            rows.append(row)
        windows = [dict(startUptime=1.1, endUptime=2, confirmedTokens=1),
                   dict(startUptime=3, endUptime=3.1, confirmedTokens=1)]
        result = bandwidth.summarize(rows, iter(windows))
        self.assertEqual(result["system_gpu_device_utilization_percent"],
                         dict(samples=2, mean=90, median=90, min=80, max=100))
        absent = bandwidth.summarize(rows, [dict(startUptime=2.1, endUptime=2.9, confirmedTokens=1)])
        self.assertNotIn("system_gpu_device_utilization_percent", absent)

    def test_task_summary_weights_measured_trials_by_decode_time(self):
        first = {"decode_seconds": 1, "confirmed_tokens": 10, "gpu_dram_GB_per_second": 40,
                 "system_dram_GB_per_second": 48, "rated_shared_memory_GB_per_second": 120,
                 "gpu_command_time_fraction": 0.9}
        second = dict(first, decode_seconds=3, confirmed_tokens=36, gpu_dram_GB_per_second=80,
                      system_dram_GB_per_second=88, gpu_command_time_fraction=0.7)
        first["system_gpu_device_utilization_percent"] = dict(samples=1, mean=84)
        second["system_gpu_device_utilization_percent"] = dict(samples=3, mean=96)
        trials = [{"m4_gpu": {"full_decode": first, "after_half_decode_time": None}},
                  {"m4_gpu": {"full_decode": second, "after_half_decode_time": second}},
                  {"m4_gpu_error": "counter unavailable"}]
        result = evaluate.pooled_decode(trials, "full_decode")
        self.assertEqual(result["system_gpu_device_utilization_percent"],
                         dict(samples=4, measured_trials=2, mean=93))
        self.assertEqual(result["measured_trials"], 2)
        self.assertEqual(result["confirmed_tokens_per_second"], 11.5)
        self.assertEqual(result["gpu_dram_GB_per_second"], 70)
        self.assertEqual(result["system_dram_GB_per_second"], 78)
        self.assertAlmostEqual(result["system_dram_GB_per_confirmed_token"], 312/46)
        self.assertEqual(result["rated_shared_memory_GB_per_second"], 120)
        self.assertAlmostEqual(result["system_dram_fraction_of_rated_bandwidth"], 78/120)
        self.assertAlmostEqual(result["gpu_dram_fraction_of_rated_bandwidth"], 70/120)
        self.assertAlmostEqual(result["gpu_command_time_fraction"], 0.75)
        self.assertEqual(evaluate.pooled_decode(trials, "after_half_decode_time")["measured_trials"], 1)
        self.assertIsNone(evaluate.pooled_decode(trials[-1:], "full_decode"))
        second["rated_shared_memory_GB_per_second"] = 273
        mixed = evaluate.pooled_decode(trials, "full_decode")
        self.assertNotIn("rated_shared_memory_GB_per_second", mixed)
        self.assertNotIn("system_dram_fraction_of_rated_bandwidth", mixed)

    def test_stage_times_follow_each_actual_batch_width(self):
        samples = [{"uptime": t, **{k: t for k in bandwidth.COUNTERS}} for t in (0, 1, 2)]
        first = {"startUptime": 0, "endUptime": 1, "confirmedTokens": 4, "proposedDraftTokens": 4,
                 "targetBatchWidths": [3, 2], "targetBatchProfiles": [
                     {"width": 3, "stageNanoseconds": {"gate": 6_000_000}},
                     {"width": 2, "stageNanoseconds": {"gate": 2_000_000}}]}
        second = {"startUptime": 1, "endUptime": 2, "confirmedTokens": 2,
                  "proposedDraftTokens": 2, "targetBatchWidths": [3]}
        profile = bandwidth.target_stage_profile(samples, [first, second])
        self.assertEqual(profile["profiled_evaluated_positions"], 5)
        self.assertEqual([b["ms_per_evaluated_position"]["gate"] for b in profile["by_batch_width"]], [1, 2])
        self.assertEqual(profile["unprofiled_windows"]["confirmed_tokens"], 2)
        self.assertIsNone(bandwidth.target_stage_profile(samples, [first])["unprofiled_windows"])
        self.assertIsNone(bandwidth.target_stage_profile(samples, [second]))
        with self.assertRaises(ValueError):
            bandwidth.target_stage_profile(samples, [dict(first, targetBatchWidths=[5])])

    def test_rejected_suffix_only_counts_batches_actually_evaluated(self):
        samples = [{"uptime": t, **{key: t for key in bandwidth.COUNTERS}} for t in (0, 1, 2)]
        windows = [{"startUptime": 0, "endUptime": 1, "confirmedTokens": 2,
                    "proposedDraftTokens": 7, "targetBatchWidths": [3]},
                   {"startUptime": 1, "endUptime": 2, "confirmedTokens": 4,
                    "proposedDraftTokens": 4, "targetBatchWidths": [3, 2]}]
        report = bandwidth.summarize(samples, windows)
        self.assertEqual(report["offered_positions_including_anchors"], 13)
        self.assertEqual(report["evaluated_target_positions"], 8)
        self.assertEqual(report["target_batches_by_width"], {2: 1, 3: 2})
        self.assertEqual(report["confirmed_fraction_of_target_positions"], 6/8)
        for widths in [[], [0, 3], [1], [3, 6], [True, 2]]:
            with self.assertRaises(ValueError):
                bandwidth.summarize(samples, [dict(windows[0], targetBatchWidths=widths)])

    def test_target_budget_uses_confirmed_tokens_and_actual_verification_width(self):
        samples = [{"uptime": t, "GFX DCS RD": t * 20 * 10**9, "GFX DCS WR": 0,
                    "DCS RD": t * 24 * 10**9, "DCS WR": 0} for t in (0, 1, 2)]
        windows = [{"startUptime": 0, "endUptime": 1, "confirmedTokens": 2,
                    "proposedDraftTokens": 3, "gpuSeconds": 0.8,
                    "draftGPUTime": {"proposing": 0.2, "updatingHistory": 0.1}},
                   {"startUptime": 1, "endUptime": 2, "confirmedTokens": 1,
                    "proposedDraftTokens": 0}]
        report = bandwidth.summarize(samples, windows, peak_gb_s=120, target_tok_s=10)
        budget = report["target_budget"]
        self.assertEqual(budget["wall_ms_per_confirmed_token"], 100)
        self.assertEqual(budget["shared_dram_GB_available_per_token_at_rated_peak"], 12)
        self.assertAlmostEqual(budget["fraction_of_shared_peak_needed_at_measured_gpu_bytes_per_token"], 40/36)
        self.assertEqual(budget["observed_non_gpu_dram_GB_per_second"], 4)
        self.assertAlmostEqual(budget["system_GB_per_second_at_target_and_observed_non_gpu_rate"], 400/3 + 4)
        self.assertAlmostEqual(budget["fraction_of_shared_peak_at_target_and_observed_non_gpu_rate"], (400/3 + 4)/120)
        self.assertNotIn("minimum_fraction_of_gpu_command_time_to_remove", budget)
        one, four = report["by_evaluated_target_width"]
        self.assertEqual(four["target_budget"]["system_GB_per_second_at_target_and_observed_non_gpu_rate"], 104)
        self.assertNotIn("minimum_fraction_of_gpu_command_time_to_remove", one["target_budget"])
        self.assertAlmostEqual(four["target_budget"]["minimum_fraction_of_gpu_command_time_to_remove"], 0.75)
        self.assertAlmostEqual(four["target_budget"]["tok_s_if_every_position_confirmed_and_only_target_gpu_time_counted"], 8)
        simple = bandwidth.summarize(samples, windows[:1], target_tok_s=1)["target_budget"]
        self.assertNotIn("fraction_of_shared_peak_needed_at_measured_gpu_bytes_per_token", simple)
        self.assertEqual(simple["minimum_fraction_of_gpu_command_time_to_remove"], 0)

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
        self.assertNotIn("by_dominant_gpu_state", profile)

    def test_bandwidth_in_intervals_with_a_dominant_gpu_state(self):
        rows = [
            {"uptime": t, "GFX DCS RD": gpu * 10**9, "GFX DCS WR": 0,
             "DCS RD": (gpu + 5*t) * 10**9, "DCS WR": 0, "GPUPH P15": p15, "GPUPH OFF": off}
            for t, gpu, p15, off in [(0, 0, 0, 0), (1, 90, 9, 1), (2, 160, 27, 1),
                                      (3, 210, 32, 6), (4, 215, 32, 16), (5, 225, 32, 16)]
        ]
        windows = [{"startUptime": 0.5, "endUptime": 5, "confirmedTokens": 5}]
        profile = bandwidth.summarize(rows, windows)["sampled_bandwidth_during_decode"]
        groups = profile["by_dominant_gpu_state"]
        self.assertEqual(groups["P15"]["intervals"], 2)
        self.assertEqual(groups["P15"]["decode_seconds"], 1.5)
        self.assertAlmostEqual(groups["P15"]["gpu_GB_s"], (45 + 70) / 1.5)
        self.assertEqual(groups["mixed"]["system_GB_s"], 55)
        self.assertEqual(groups["OFF"]["gpu_GB_s"], 5)
        self.assertEqual(groups["unreported"]["decode_seconds"], 1)
        self.assertAlmostEqual(sum(g["fraction_of_decode_time"] for g in groups.values()), 1)

    def test_optional_cpu_counters_use_decode_intervals_and_do_not_inflate_system_total(self):
        key = "cpu_cluster_dram_GB_per_second"
        samples = [
            {"uptime": t, "DCS RD": 100*t*10**9, "DCS WR": 9*t*10**9,
             "GFX DCS RD": 40*t*10**9, "GFX DCS WR": t*10**9,
             "PCPU DCS RD": 2**60 + p*10**9, "PCPU DCS WR": 2*t*10**9,
             "ECPU DCS RD": e*10**9, "ECPU DCS WR": t*10**9}
            for t, p, e in [(0, 0, 0), (1, 30, 16), (3, 32, 18), (6, 152, 30)]
        ]
        windows = [dict(startUptime=a, endUptime=b, confirmedTokens=1) for a, b in [(0, 1), (3, 6)]]
        first, second = [bandwidth.summarize(samples, [w]) for w in windows]
        trials = [{"m4_gpu": {"full_decode": m}} for m in (first, second)]
        full = bandwidth.summarize(samples, windows)
        timeline = bandwidth.resident_timeline(samples, windows, 0, 6)
        for report in (full, evaluate.pooled_decode(trials, "full_decode"), timeline["five_minute_bins"][0]):
            self.assertEqual(report[key], {"PCPU": 39.5, "ECPU": 8})
            self.assertEqual(report["system_dram_GB_per_second"], 109)
        self.assertIn("PCPU 39.50 GB/s, ECPU 8.00 GB/s, GPU 41.00 GB/s",
                      evaluate.format_decode_memory(evaluate.decode_memory(full)))
        del first[key]
        self.assertNotIn(key, evaluate.pooled_decode(trials, "full_decode"))
        samples[-1]["PCPU DCS RD"] = 0
        with self.assertRaisesRegex(ValueError, "PCPU DCS RD"):
            bandwidth.summarize(samples, windows)
        del samples[-1]["PCPU DCS RD"]
        self.assertNotIn(key, bandwidth.summarize(samples, windows))
