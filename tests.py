import difflib
from typing import Any
import unittest

from merge3 import Merge3

import tuimerge.v2 as tuimerge
from tuimerge.v2 import Version

C = tuimerge.Chunk
R = tuimerge.Range


def test_lines(s: str | None) -> list[str]:
    if s is None:
        return []
    return [f'{l}\n' for l in s.replace(' ', '').split('.')]


class ZMergeTests(unittest.TestCase):
    pass


class HelperTests(unittest.TestCase):
    def test_sync_regions_to_matching_blocks_match_at_ends(self):
        sync_regions = [
            (0, 1, 0, 1, 0, 1),
            (2, 4, 3, 5, 4, 6),
            (7, 8, 7, 8, 7, 8),
            (8, 8, 8, 8, 8, 8),
        ]
        matching_blocks = tuimerge.sync_regions_to_matching_blocks(sync_regions)
        self.assertEqual(list(matching_blocks), [
            (0, 0, 0, 1),
            (2, 3, 4, 2),
            (7, 7, 7, 1),
            (8, 8, 8, 0)
        ])

    def test_sync_regions_to_block_alignments(self):
        sync_regions = [
            (2, 4, 3, 5, 4, 6),
            (8, 8, 8, 8, 8, 8),
        ]
        merge_blocks = tuimerge.sync_regions_to_block_alignments(sync_regions)
        self.assertEqual(list(merge_blocks), [
            (0, 0, 0),
            (2, 3, 4),
            (4, 5, 6),
            (8, 8, 8),
        ])

    def test_sync_regions_to_block_alignments_match_at_ends(self):
        sync_regions = [
            (0, 1, 0, 1, 0, 1),
            (2, 4, 3, 5, 4, 6),
            (7, 8, 7, 8, 7, 8),
            (8, 8, 8, 8, 8, 8),
        ]
        merge_blocks = tuimerge.sync_regions_to_block_alignments(sync_regions)
        self.assertEqual(list(merge_blocks), [
            (0, 0, 0),
            (1, 1, 1),
            (2, 3, 4),
            (4, 5, 6),
            (7, 7, 7),
            (8, 8, 8),
        ])

    def test_difflib_matching_blocks_to_block_alignments(self):
        matching_blocks = [
            difflib.Match(2, 3, 2),
            difflib.Match(8, 8, 0),
        ]
        diff_blocks = tuimerge.difflib_matching_blocks_to_block_alignments(matching_blocks)
        self.assertEqual(list(diff_blocks), [
            (0, 0),
            (2, 3),
            (4, 5),
            (8, 8),
        ])

    def test_difflib_matching_blocks_to_block_alignments_match_at_ends(self):
        matching_blocks = [
            difflib.Match(2, 3, 2),
            difflib.Match(7, 7, 1),
            difflib.Match(8, 8, 0),
        ]
        diff_blocks = tuimerge.difflib_matching_blocks_to_block_alignments(matching_blocks)
        self.assertEqual(list(diff_blocks), [
            (0, 0),
            (2, 3),
            (4, 5),
            (7, 7),
            (8, 8),
        ])


def merge_lines(z: Version, a: Version, b: Version, *args: Any, **kwargs: Any) -> Version:
    return list(Merge3(z, a, b).merge_lines(*args, **kwargs))


class ChunkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.maxDiff = 1000
        return super().setUp()

    def test_all_empty(self):
        z = a = b = m = test_lines(None)
        chunks = list(tuimerge.chunks(z, a, b, m))
        self.assertEqual(chunks, [])

    def test_no_diff(self):
        z = a = b = m = test_lines('a.b.c.d.e')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [C(R(0, 5), R(0, 5), R(0, 5), R(0, 5))])

    def test_all_a(self):
        z = test_lines('a.b.c.d.e')
        a = test_lines('A.B.C.D.E')
        b = z
        m = merge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 5), R(0, 5), R(0, 5), R(0, 5), tuimerge.Resolution.USE_A),
        ])

    def test_all_b(self):
        z = test_lines('a.b.c.d.e')
        a = z
        b = test_lines('A.B.C.D.E')
        m = merge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 5), R(0, 5), R(0, 5), R(0, 5), tuimerge.Resolution.USE_B),
        ])

    def test_use_a_beginning(self):
        z = test_lines('a.b.c.d.e')
        a = test_lines('A.B.c.d.e')
        b = z
        m = merge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 2), R(0, 2), R(0, 2), R(0, 2), tuimerge.Resolution.USE_A),
            C(R(2, 5), R(2, 5), R(2, 5), R(2, 5)),
        ])

    def test_use_a_middle(self):
        z = test_lines('a.b.c.d.e')
        a = test_lines('a.b.C.D.e')
        b = z
        m = merge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 2), R(0, 2), R(0, 2), R(0, 2)),
            C(R(2, 4), R(2, 4), R(2, 4), R(2, 4), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(4, 5)),
        ])

    def test_use_a_end(self):
        z = test_lines('a.b.c.d.e')
        a = test_lines('a.b.c.D.E')
        b = z
        m = merge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 3), R(0, 3), R(0, 3), R(0, 3)),
            C(R(3, 5), R(3, 5), R(3, 5), R(3, 5), tuimerge.Resolution.USE_A),
        ])

    def test_use_a_and_use_b(self):
        z = test_lines('a.b.c.d.e')
        a = test_lines('a.B.c.d.e')
        b = test_lines('a.b.c.D.e')
        m = merge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 2), R(1, 2), R(1, 2), R(1, 2), tuimerge.Resolution.USE_A),
            C(R(2, 3), R(2, 3), R(2, 3), R(2, 3)),
            C(R(3, 4), R(3, 4), R(3, 4), R(3, 4), tuimerge.Resolution.USE_B),
            C(R(4, 5), R(4, 5), R(4, 5), R(4, 5)),
        ])

    def test_different_lengths(self):
        z = test_lines('a. b.   c.   d. e')
        a = test_lines('a. B.B. c.   d. e')
        b = test_lines('a. b.   c. D.D. e')
        m = merge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 2), R(1, 3), R(1, 2), R(1, 3), tuimerge.Resolution.USE_A),
            C(R(2, 3), R(3, 4), R(2, 3), R(3, 4)),
            C(R(3, 4), R(4, 5), R(3, 5), R(4, 6), tuimerge.Resolution.USE_B),
            C(R(4, 5), R(5, 6), R(5, 6), R(6, 7)),
        ])

    def test_conflict(self):
        z = test_lines('a.b. c.d.e')
        a = test_lines('a.B. c.d.e')
        b = test_lines('a.bb.c.d.e')
        m = merge_lines(z, a, b, base_marker='|||||||')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 2), R(1, 2), R(1, 2), R(1, 8), tuimerge.Resolution.UNRESOLVED),
            C(R(2, 5), R(2, 5), R(2, 5), R(8, 11)),
        ])
