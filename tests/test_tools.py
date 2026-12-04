import string
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from tools.tools import (
    DATA_FOLDER,
    generate_password,
    get_current_time,
    roll_dice,
    safe_file_path,
)


class TestGetCurrentTime(unittest.TestCase):

    def test_formats_day_month_year_and_12_hour_time(self):
        # Month (11) and minutes (05) differ, so mixing up %m and %M fails this test
        fixed_now = datetime(2026, 11, 9, 14, 5, 9)

        with mock.patch("tools.tools.datetime") as fake_datetime:
            fake_datetime.now.return_value = fixed_now
            self.assertEqual(get_current_time(), "09-11-2026 02:05:09 PM")

    def test_returns_the_real_current_time(self):
        result = datetime.strptime(get_current_time(), "%d-%m-%Y %I:%M:%S %p")

        self.assertLess(abs((datetime.now() - result).total_seconds()), 5)


class TestRollDice(unittest.TestCase):

    def test_rolls_are_between_1_and_6(self):
        for _ in range(1000):
            self.assertIn(roll_dice(), range(1, 7))

    def test_every_face_comes_up(self):
        rolls = {roll_dice() for _ in range(1000)}

        self.assertEqual(rolls, {1, 2, 3, 4, 5, 6})


class TestGeneratePassword(unittest.TestCase):

    def test_default_length_is_12(self):
        self.assertEqual(len(generate_password()), 12)

    def test_custom_length(self):
        self.assertEqual(len(generate_password(length=20)), 20)

    def test_uses_only_letters_digits_and_punctuation(self):
        allowed = set(string.ascii_letters + string.digits + string.punctuation)

        self.assertTrue(set(generate_password(length=200)) <= allowed)

    def test_passwords_are_different_each_time(self):
        passwords = {generate_password() for _ in range(100)}

        self.assertEqual(len(passwords), 100)


class TestSafeFilePath(unittest.TestCase):

    def setUp(self):
        # project/data/notes.txt, project/data/sub/more.txt and project/secret.txt
        project = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = project / "data"
        (self.folder / "sub").mkdir(parents=True)
        (self.folder / "notes.txt").write_text("notes")
        (self.folder / "sub" / "more.txt").write_text("more")
        self.secret = project / "secret.txt"
        self.secret.write_text("secret")

    def check(self, name):
        return safe_file_path(name, self.folder)

    def test_files_inside_the_folder_are_allowed(self):
        for name in ["notes.txt", "sub/more.txt", "sub/../notes.txt", "new.txt"]:
            with self.subTest(name=name):
                path = self.check(name)

                self.assertTrue(path.is_absolute())
                self.assertIn(self.folder.resolve(), path.parents)

    def test_names_that_lead_outside_are_denied(self):
        for name in [
            "../secret.txt",
            "sub/../../secret.txt",
            str(self.secret),
            "/etc/passwd",
            "",
            ".",
            "sub/..",
        ]:
            with self.subTest(name=name):
                with self.assertRaisesRegex(PermissionError, "Access denied"):
                    self.check(name)

    def test_a_link_inside_the_folder_to_a_file_outside_is_denied(self):
        (self.folder / "link.txt").symlink_to(self.secret)

        with self.assertRaises(PermissionError):
            self.check("link.txt")

    def test_a_folder_whose_name_starts_the_same_is_outside(self):
        # A text comparison would wrongly treat data-private as inside data
        (self.folder.parent / "data-private").mkdir()

        with self.assertRaises(PermissionError):
            self.check("../data-private/x.txt")

    def test_the_default_folder_is_the_projects_data_folder(self):
        self.assertEqual(DATA_FOLDER.resolve(), Path("data").resolve())
        self.assertEqual(
            safe_file_path("notes.txt"), (Path("data") / "notes.txt").resolve()
        )



if __name__ == "__main__":
    unittest.main()
