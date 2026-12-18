"""Counter, output and stop-condition checks for the extended decode test."""
import tempfile
from pathlib import Path
from unittest import TestCase, mock

import check
import sustain


class SustainedTest(TestCase):
    def setUp(self):
        self.valid = dict(
            plan=dict(profile="reference", target="gpu", serial=True),
            inputCount=45, revision=check.revision, stopped=True, tokens=[1, 2, 3, 248044],
            kept=[1, 1, 1], proposed=[1, 1, 1], confirmed=2, decodeSeconds=1.0,
            tokensPerSecond=2.0, concurrentSeconds=0.0, discardedGroups=0, text="abc",
            timedWait=False, confidence=[], worstThermalState=0, peakSwapGrowthBytes=0,
            systemGBps=dict(countersBefore=[0]*8,
                            countersAfter=[v*10**9 for v in (93, 3, 60, 1, 23, 1, 9, 1)],
                            begin=1., end=2., intervalSeconds=1., uncertaintySeconds=0.,
                            read=93., write=3., gpu=61., cpu=34., other=1., total=96.,
                            percent=80., gbPerToken=48.))

    def test_complete_reply(self):
        sustain.validate_one(self.valid, self.valid)
        with self.assertRaisesRegex(ValueError, "traffic"):
            missing = self.valid.copy()
            del missing["systemGBps"]
            sustain.validate_one(missing, self.valid)

    def test_claim_policy_stays_fixed_but_partition_counts_can_change(self):
        active = dict(self.valid, reclaimedPartitions=7)
        sustain.validate_one(dict(active, reclaimedPartitions=3), active)
        for a, b in ((active, self.valid), (self.valid, active)):
            with self.assertRaisesRegex(ValueError, "worker policy"):
                sustain.validate_one(a, b)

    def test_worker_policy_is_checked_against_the_recorded_command(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            case = folder / "reference"
            case.mkdir()
            plan = dict(self.valid["plan"], verify=True, length=4)
            check.write(case / "answer.json", dict(self.valid, plan=plan, reclaimedPartitions=4))
            check.write(case / "settings.json", dict(prompt=check.prompt.decode(), debug=False,
                                                      args=["--work-stealing", "--audit"]))
            trial = check.Trials(folder, True, True)
            trial.target = "gpu"
            with self.assertRaisesRegex(ValueError, "worker policy"):
                trial.run("reference", "reference", 4, audit=True)
            trial.work_stealing = True
            row = trial.run("reference", "reference", 4, audit=True)
            self.assertEqual(row["reclaimedPartitions"], 4)

    def test_cpu_or_gpu_schedule_cannot_drift(self):
        for field, value in (("timedWait", True), ("tokens", [1, 2, 4, 248044]),
                             ("text", "different"), ("confidence", [0.98])):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    sustain.validate_one({**self.valid, field: value}, self.valid)

    def test_memory_or_temperature_limit(self):
        for field, value in (("peakSwapGrowthBytes", 256*1024**2+1), ("worstThermalState", 2)):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "limit"):
                    sustain.validate_one({**self.valid, field: value}, self.valid)

    def test_bad_baseline_or_invalid_repetitions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for name, count in (("..", 1), ("../other", 2), ("base", 0), ("base", 5)):
                cfg = dict(baseline=name, profile="eight", blocks=count)
                with self.subTest(cfg=cfg), mock.patch.object(sustain, "read", return_value=cfg):
                    with self.assertRaises(ValueError):
                        sustain.run(path, True)

    def test_swap_peak_includes_prior_processes_and_teardown(self):
        process = dict(before=125, after=127)
        self.assertEqual(sustain.swap_peak(process, []), 127)
        replies = [dict(peakSwapGrowthBytes=n * 2**20) for n in (13, 10)]
        self.assertEqual(sustain.swap_peak(process, replies), 138)
        self.assertEqual(sustain.swap_peak(dict(before=125, after=151), replies), 151)

    def test_no_restart_after_failed_process(self):
        record = dict(before=0, after=0, code=1, count=1)
        values = [
            dict(last=[dict(low_power=False, state=0, Tp=50, Te=46, Tg=40)] * 3),
            dict(base=0, processes=[record, record]),
            dict(before=0, start=0, after=0, code=1),
        ]
        with mock.patch.object(sustain, "read", side_effect=values), \
                mock.patch.object(sustain, "read_block", return_value=[self.valid]):
            with self.assertRaisesRegex(ValueError, "Restart"):
                sustain.aggregate(Path("."), 2, self.valid)

    def test_swap_reading(self):
        with mock.patch.object(sustain.subprocess, "check_output") as result:
            result.return_value = "total = 256.00M  used = 12.25M  free = 243.75M"
            self.assertEqual(sustain.used_mib(), 12.25)
            result.return_value = "total = 256.00M"
            with self.assertRaisesRegex(ValueError, "telemetry"):
                sustain.used_mib()


if __name__ == "__main__":
    import unittest
    unittest.main()
