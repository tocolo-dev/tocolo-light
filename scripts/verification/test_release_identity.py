import unittest

from release_identity import check_tags, version


class ReleaseIdentity(unittest.TestCase):
    def test_versions(self):
        self.assertTrue(version())

    def test_existing_tag_cannot_be_repurposed(self):
        for tag in ("v2.1.0", "bindings/go/v2.1.0"):
            with self.assertRaisesRegex(AssertionError, "another commit"):
                check_tags("2.1.0", "new", {tag: "old"})
            check_tags("2.1.0", "new", {tag: "new"})

    def test_mismatched_requested_tag(self):
        with self.assertRaisesRegex(AssertionError, "expected"):
            check_tags("2.1.0", "new", {}, "v2.0.0")
