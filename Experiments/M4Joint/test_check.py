"""Offline regression tests for the M4 joint decode accounting."""
import unittest

import check


class WorkerTests(unittest.TestCase):
    def test_worker_count_only_for_requested_policy(self):
        check.check_worker_mode({}, False)
        for count in (0, 371):
            check.check_worker_mode({"reclaimedPartitions": count}, True)
        for record, mode in (({}, True), ({"reclaimedPartitions": 3}, False),
                             ({"reclaimedPartitions": -1}, True),
                             ({"reclaimedPartitions": True}, True)):
            with self.assertRaises(ValueError):
                check.check_worker_mode(record, mode)


class MetalCoverageTests(unittest.TestCase):
    def test_out_of_order_overlap_and_idle_time(self):
        commands = [[10.4, 10.6], [10.3, 10.7], [11.0, 11.1], [11.1, 11.2]]
        self.assertEqual(check.device_coverage(commands), [[10.3, 10.7], [11.0, 11.2]])
        self.assertEqual(commands[0], [10.4, 10.6])

    def test_clock_errors(self):
        for lane in ([[0, 3.4]], [[1.1, 1.0]]):
            with self.assertRaises(ValueError):
                check.device_coverage(lane)

    def test_wait_time_is_subtracted_once(self):
        row = {
            "revision": check.revision, "inputCount": 45, "tokens": [1, 2, 3, 4, 5, 6, 248044],
            "stopped": True, "confirmed": 5, "proposed": [2, 4], "kept": [2, 4],
            "decodeSeconds": 5, "tokensPerSecond": 1.0, "concurrentSeconds": 1.75,
            "plan": {"target": "positions-2", "profile": "speed", "serial": False},
            "submittedGroups": 1, "discardedGroups": 0,
            "phases": [[0, 2, 0, 2, 0, 0], [2, 2, 2, 4, 0, 20]], "sharedRows": [],
            "waits": [[2.0, 2.25, 2]],
            "trace": {
                "host": [[0.3, 0.8, 0, 2, 2], [1, 4, 2, 2, 2]], "fronts": [[2, 4, 0, 2, 0]],
                "device": [[2+i/10, 2+(i+1)/10] for i in range(20)],
                "scores": ["00"*32, "11"*32, "22"*32],
            },
        }
        row["trace"]["device"][3][1] = 2.5
        check.validate(row, 7)
        row["concurrentSeconds"] = 1.85
        with self.assertRaisesRegex(ValueError, "simultaneous"):
            check.validate(row, 7)


class GPUGroupTests(unittest.TestCase):
    def test_only_use_the_second_group_after_acceptance(self):
        check.verify_eight([(16,8),(16,9),(3,1)], [
            [1,2,0,8,0,8], [2,3,0,8,0,8], [3,4,8,8,0,1], [4,5,0,3,0,1]])

    def test_no_rejected_suffix_or_missing_output(self):
        for steps,fronts in [
                ([(16,8)], [[1,2,0,8,0,8],[2,3,8,8,1,0]]),
                ([(16,9)], [[1,2,0,8,0,8]]),
                ([(13,11)], [[1,2,0,8,0,8],[2,3,8,8,0,3]]),
                ([(17,9)], [])]:
            with self.assertRaises(ValueError):
                check.verify_eight(steps,fronts)


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.answer = dict(plan=dict(profile="overlap", serial=False), kept=[2,1,2],
                           anchorWork=[[2.1,2.3,2]])
        self.trace = dict(device=[[1.1,1.5],[1.5,2.0],[2.3,2.6],[2.7,3.0]],
                          fronts=[[1,2,0],[1,2,2],[2,3,0],[3,4,0]])

    def test_first_input_overlaps_only_its_own_group(self):
        self.assertEqual(check.validate_anchors(self.answer, self.trace), [[2.1,2.3]])
        self.answer["anchorWork"].append([2.65,2.7,3])
        self.assertEqual(len(check.validate_anchors(self.answer, self.trace)), 2)

    def test_invalid_order_or_placement(self):
        for slot in (0, 1, 1.5, 4, -1):
            self.answer["anchorWork"] = [[1.2,1.4,slot]]
            with self.assertRaises(ValueError):
                check.validate_anchors(self.answer, self.trace)
        for jobs in ([[2.5,2.6,2]], [[2.2,2.1,2]], [[2,2.1,2],[2.1,2.2,2]]):
            self.answer["anchorWork"] = jobs
            with self.assertRaises(ValueError):
                check.validate_anchors(self.answer, self.trace)

    def test_serial_forbids_early_start(self):
        self.answer["plan"]["serial"] = True
        with self.assertRaises(ValueError):
            check.validate_anchors(self.answer, self.trace)
        self.answer["anchorWork"] = []
        self.assertEqual(check.validate_anchors(self.answer, self.trace), [])


class PlacementTests(unittest.TestCase):
    def test_cpu_groups_start_afresh_after_rejection(self):
        row = {
            "plan": {"target": "cpu"},
            "submittedGroups": 0, "discardedGroups": 0,
            "proposed": [4, 4, 2], "kept": [2, 4, 1],
            "phases": [[0, 4, 0, 2, 0, 0], [0, 4, 0, 4, 0, 0], [0, 2, 0, 1, 0, 0]],
        }
        check.verify_positions(row, 4)
        row["phases"][1][1:3] = [3, 1]
        with self.assertRaisesRegex(ValueError, "CPU placement"):
            check.verify_positions(row, 4)

    def test_output_sharing_is_the_only_metal_work_in_cpu_mode(self):
        row = {
            "revision": check.revision, "inputCount": 45, "tokens": [1, 2, 3, 4, 248044],
            "stopped": True, "confirmed": 3, "proposed": [4], "kept": [4],
            "decodeSeconds": 3, "tokensPerSecond": 1.0, "concurrentSeconds": 0.25,
            "plan": {"target": "cpu", "profile": "speed", "serial": False},
            "submittedGroups": 0, "discardedGroups": 0, "phases": [[0, 4, 0, 4, 0, 0]],
            "sharedRows": [dict(batch=4, firstRow=151552, gpuStart=2.25, gpuEnd=2.75,
                                cpuStart=1.75, cpuEnd=2.5, completed=2.9)],
            "waits": [], "trace": {"host": [[0.5, 3, 0, 4, 4]], "device": [], "fronts": [],
                                    "scores": ["00"*32]},
        }
        check.validate(row, 5)
        row["sharedRows"][0]["batch"] = 3
        with self.assertRaisesRegex(ValueError, "batch"):
            check.validate(row, 5)
        row["sharedRows"] = []
        with self.assertRaisesRegex(ValueError, "Missing CPU"):
            check.validate(row, 5)

    def test_rejection_then_gpu_leader(self):
        row = {
            "submittedGroups": 2, "discardedGroups": 0,
            "proposed": [8, 7], "kept": [5, 2],
            "phases": [[0, 4, 4, 5, 0, 20], [5, 4, 3, 2, 20, 40]],
        }
        check.verify_positions(row, 4)
        row["phases"][1][0] = 0
        with self.assertRaisesRegex(ValueError, "phase"):
            check.verify_positions(row, 4)

    def test_partial_group_has_fixed_owner(self):
        row = {
            "submittedGroups": 2, "discardedGroups": 1,
            "proposed": [4, 3], "kept": [1, 2],
            "phases": [[0, 2, 2, 1, 0, 20], [1, 1, 2, 2, 20, 40]],
        }
        check.verify_positions(row, 2)
        row["phases"][1][1:3] = [2, 1]
        with self.assertRaisesRegex(ValueError, "position"):
            check.verify_positions(row, 2)


class RelayTests(unittest.TestCase):
    def setUp(self):
        self.a = dict(plan=dict(target="relay", profile="speed", serial=False),
                      submittedGroups=3, discardedGroups=0, decodeSeconds=0.2, deferredSeconds=0,
                      phases=[[4, 4, 4, 3, 0, 20], [4, 2, 4, 5, 20, 40], [4, 0, 2, 2, 40, 60]],
                      proposed=[8, 6, 2], kept=[3, 5, 2], cutoffs=[27, 0, 0], confidence=[0.3, 0.9, -1])

    def test_reject_only_unused_work(self):
        check.verify_positions(self.a, 4)
        self.a["cutoffs"][1] = 12
        with self.assertRaisesRegex(ValueError, "usable"):
            check.verify_positions(self.a, 4)

    def test_serial_and_deferred_wait_for_the_gpu_leader(self):
        self.a["plan"]["profile"] = "adaptive"
        self.a["deferredSeconds"] = 0.001
        with self.assertRaisesRegex(ValueError, "known rejection"):
            check.verify_positions(self.a, 4)
        self.a["cutoffs"][0] = -1
        check.verify_positions(self.a, 4)
        self.a["plan"]["serial"] = True
        with self.assertRaisesRegex(ValueError, "deferral"):
            check.verify_positions(self.a, 4)
        self.a["deferredSeconds"] = 0
        check.verify_positions(self.a, 4)

    def test_no_cpu_group_without_full_leader(self):
        self.a["phases"][2][1:3] = [1, 1]
        with self.assertRaisesRegex(ValueError, "placement"):
            check.verify_positions(self.a, 4)

    def test_single_step_starts_after_each_correction(self):
        self.a.update(plan=dict(target="relay", profile="reference", serial=True),
                      submittedGroups=5, proposed=[8, 1], kept=[5, 1],
                      confidence=[-1]*6, cutoffs=[0]*6,
                      phases=[[4+i, 0, 1, 1, i*20, (i+1)*20] for i in range(4)] +
                             [[0, 1, 0, 1, 80, 80], [4, 0, 1, 1, 80, 100]])
        check.verify_positions(self.a, 4)
        self.a["phases"][-1][0] = 1
        with self.assertRaisesRegex(ValueError, "phase"):
            check.verify_positions(self.a, 4)


class CounterTests(unittest.TestCase):
    def setUp(self):
        self.meter = dict(countersBefore=[0]*8,
                          countersAfter=[v*10**9 for v in (105, 4, 50, 3, 30, 2, 21, 1)],
                          begin=1., end=1.99, intervalSeconds=1., uncertaintySeconds=0.02,
                          read=105, write=4, gpu=53, cpu=54, other=2, total=109,
                          percent=109/1.2, gbPerToken=109/2)
        self.a = dict(plan=dict(profile="reference", target="split", serial=True),
                      inputCount=45, tokens=[1, 2, 3, 248044], confirmed=2,
                      stopped=True, proposed=[1]*3, kept=[1]*3, revision=check.revision,
                      decodeSeconds=.99, tokensPerSecond=2/.99, concurrentSeconds=0,
                      discardedGroups=0, systemGBps=self.meter)

    def test_split_can_only_join_two_pairs_when_explicit(self):
        self.a.update(plan=dict(profile="overlap", target="split", serial=False),
                      timedWait=True, concurrentSeconds=.2, proposed=[4], kept=[3],
                      alternatives=0, selectedAlternatives=0, completeSearches=1,
                      sharedRows=[dict(batch=4, firstRow=151552, gpuStart=1.5, gpuEnd=1.6,
                                       cpuStart=1.45, cpuEnd=1.55, completed=1.61)])
        with self.assertRaisesRegex(ValueError, "row partition"):
            check.validate(self.a, 5)
        check.validate(self.a, 5, split_width=4)
        self.a["sharedRows"][0]["batch"] = 5
        with self.assertRaisesRegex(ValueError, "row partition"):
            check.validate(self.a, 5, split_width=4)
        with self.assertRaisesRegex(ValueError, "width"):
            check.validate(self.a, 5, split_width=5)

    def test_read_write_and_other_traffic(self):
        check.validate(self.a, 4)
        self.meter["total"] = 107
        with self.assertRaisesRegex(ValueError, "total"):
            check.validate(self.a, 4)

    def test_counter_length_and_reset(self):
        self.meter["countersAfter"].append(0)
        with self.assertRaisesRegex(ValueError, "Counters"):
            check.validate(self.a, 4)
        self.meter["countersAfter"].pop()
        self.meter["countersBefore"][0] = 106*10**9
        with self.assertRaisesRegex(ValueError, "Counters"):
            check.validate(self.a, 4)

    def test_decode_time_excludes_the_counter_reads(self):
        self.a["tokensPerSecond"] = 2
        with self.assertRaisesRegex(ValueError, "rate"):
            check.validate(self.a, 4)
        self.a["tokensPerSecond"] = 2/.99
        self.meter["intervalSeconds"] = .99
        with self.assertRaisesRegex(ValueError, "interval"):
            check.validate(self.a, 4)


class SeriesTests(unittest.TestCase):
    @staticmethod
    def reply(begin, seconds, confirmed, start, end):
        return dict(decodeSeconds=seconds, confirmed=confirmed, peakSwapGrowthBytes=0,
                    worstThermalState=0, systemGBps=dict(
                        begin=begin, end=begin+seconds, intervalSeconds=seconds,
                        countersBefore=[v*10**9 for v in start], countersAfter=[v*10**9 for v in end]))

    def setUp(self):
        self.first = self.reply(4, 1, 55, [0]*8, [91, 9, 40, 5, 30, 2, 16, 5])
        self.other = self.reply(7, 3, 135, [101, 10, 42, 5, 30, 3, 17, 5],
                                [351, 30, 152, 10, 126, 5, 65, 8])

    def test_repeated_benchmark_requires_complete_timed_replies(self):
        from series import continuous
        for rows in ([], ['{"plan":{"verify":true}}'], ['{"plan":{"verify":false,"length":128}}']):
            with self.assertRaises(ValueError):
                continuous(rows, 2)
        for count in (1, 17):
            with self.assertRaises(ValueError):
                continuous([], count)

    def test_only_generation_counts(self):
        from series import summarize
        r = summarize([self.first, self.other])
        self.assertEqual(r["betweenSeconds"], 2)
        self.assertAlmostEqual(r["total"], 92.5)
        self.assertEqual(r["tps"], 47.5)
        self.assertAlmostEqual(r["gpu"], 40)
        self.assertAlmostEqual(r["cpu"], 50.5)
        self.assertAlmostEqual(r["other"], 2)
        self.assertAlmostEqual(r["cpuPlusGPU"], 90.5)
        self.assertAlmostEqual(r["cpuPlusGPUPercent"], 90.5/1.2)
        self.assertAlmostEqual(r["gbPerToken"], 370/190)

    def test_no_overlap_or_counter_reset(self):
        from series import summarize
        self.other["systemGBps"]["begin"] = 4.9
        with self.assertRaisesRegex(ValueError, "Concurrent replies"):
            summarize([self.first, self.other])
        self.other["systemGBps"]["begin"] = 7
        self.other["systemGBps"]["countersBefore"][-1] = 1
        with self.assertRaisesRegex(ValueError, "discontinuity"):
            summarize([self.first, self.other])


if __name__ == "__main__":
    unittest.main()
