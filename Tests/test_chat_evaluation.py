from pathlib import Path
import runpy
import sys
import unittest

scripts = Path(__file__).resolve().parents[1] / "Scripts"
sys.path.insert(0, str(scripts))
try:
    check = runpy.run_path(str(scripts / "evaluate-chat.py"))["check"]
finally:
    sys.path.pop(0)


class ConversationEvaluationTests(unittest.TestCase):
    answers = (
        "10:00〜11:00 打合せ\n12:00〜13:00 昼食\n15:00〜16:00 面談\n"
        "空き 09:00〜10:00、11:00〜12:00、13:00〜15:00、16:00〜17:00",
        "09:00～10:00、11:00～12:00、13:00～14:00、15:30～17:00",
        "食品 豆腐・卵・牛乳\n日用品 洗剤・スポンジ・石けん",
        "食費 １，８５０円\n交通費 600円\n総額 **2,450円**",
        "件名 読書会の日程のご相談\n田中さん、金曜の19時に中央図書館でいかがでしょうか。",
    )

    def test_complete_conversation(self):
        self.assertEqual(check(self.answers), [True] * 5)

    def test_partial_or_misleading_response_fails_the_affected_turn(self):
        for index, source, replacement in [
            (0, "13:00〜15:00", ""),
            (1, "09:00～10:00", ""),
            (1, "15:30～17:00", "15:30～16:00、16:00～17:00"),
            (2, "食品", "日用品"),
            (2, "豆腐", "豆腐・豆腐"),
            (3, "2,450", "12,450"),
            (4, "田中さん、", "田中さん、私用のため"),
            (4, "いかがでしょうか。", "確定しました。"),
        ]:
            with self.subTest(turn=index, error=replacement):
                answers = list(self.answers)
                answers[index] = answers[index].replace(source, replacement)
                self.assertEqual(check(answers), [i != index for i in range(5)])
