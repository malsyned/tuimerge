import difflib
import unittest

from merge3 import Merge3

import tuimerge.v2 as tuimerge
from tuimerge.v2 import Version

C = tuimerge.Chunk
R = tuimerge.Range


def test_lines(s: str | None) -> list[str]:
    if s is None:
        return []
    markers = {s: s * 7 for s in '<>=|'}
    return [f'{markers.get(l, l)}\n' for l in s.replace(' ', '').split('.')]


def zmerge_lines(z: Version, a: Version, b: Version) -> Version:
    return list(tuimerge.ZMerge3(z, a, b).merge_lines(base_marker='|||||||'))


class ZMergeTests(unittest.TestCase):
    def test_zealous_merge(self):
        z = test_lines('a.b.c .d.e')
        a = test_lines('a.B.cc.D.e')
        b = test_lines('a.B.cC.D.e')
        m = zmerge_lines(z, a, b)
        self.assertEqual(m, test_lines('a.B.<.cc.|.b.c.d.=.cC.>.D.e'))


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

    def test_zealous_block_alignments(self):
        z = test_lines('a.  b.c.d.  e')
        a = test_lines('a.B.cc.   D.e')
        b = test_lines('a.B.cC.   D.e')

        alignments = tuimerge.zealous_block_alignments(Merge3(z, a, b))
        self.assertEqual(list(alignments), [
            (0, 0, 0, False),
            (1, 1, 1, True),
            (1, 2, 2, False),
            (4, 3, 3, True),
            (4, 4, 4, False),
            (5, 5, 5, False),
        ])

    def test_zealous_block_alignments_prefix_only(self):
        z = test_lines('a.b.c.  d.e')
        a = test_lines('a.B.cc. d.e')
        b = test_lines('a.B.cC. d.e')

        alignments = tuimerge.zealous_block_alignments(Merge3(z, a, b))
        self.assertEqual(list(alignments), [
            (0, 0, 0, False),
            (1, 1, 1, True),
            (1, 2, 2, False),
            (3, 3, 3, False),
            (5, 5, 5, False),
        ])

    def test_zealous_block_alignments_prefix_only_beginning(self):
        z = test_lines('    a.b.c.d.e')
        a = test_lines('A.B.cc.   d.e')
        b = test_lines('A.B.cC.   d.e')

        alignments = tuimerge.zealous_block_alignments(Merge3(z, a, b))
        self.assertEqual(list(alignments), [
            (0, 0, 0, True),
            (0, 2, 2, False),
            (3, 3, 3, False),
            (5, 5, 5, False),
        ])

    def test_zealous_block_alignments_suffix_only(self):
        z = test_lines('a.b.c.d.    e')
        a = test_lines('a.b.cc.   D.e')
        b = test_lines('a.b.cC.   D.e')

        alignments = tuimerge.zealous_block_alignments(Merge3(z, a, b))
        self.assertEqual(list(alignments), [
            (0, 0, 0, False),
            (2, 2, 2, False),
            (4, 3, 3, True),
            (4, 4, 4, False),
            (5, 5, 5, False),
        ])

    def test_zealous_block_alignments_suffix_only_end(self):
        z = test_lines('a.b.c.d.e')
        a = test_lines('a.b.cc.  D.E')
        b = test_lines('a.b.cC.  D.E')

        alignments = tuimerge.zealous_block_alignments(Merge3(z, a, b))
        self.assertEqual(list(alignments), [
            (0, 0, 0, False),
            (2, 2, 2, False),
            (5, 3, 3, True),
            (5, 5, 5, False),
        ])

    def test_zealous_block_alignments_beginning(self):
        z = test_lines('    a.b.c.d.  e')
        a = test_lines('A.B.cc.     D.e')
        b = test_lines('A.B.cC.     D.e')

        alignments = tuimerge.zealous_block_alignments(Merge3(z, a, b))
        self.assertEqual(list(alignments), [
            (0, 0, 0, True),
            (0, 2, 2, False),
            (4, 3, 3, True),
            (4, 4, 4, False),
            (5, 5, 5, False),
        ])

    def test_zealous_block_alignments_end(self):
        z = test_lines('a.  b.c.d.e')
        a = test_lines('a.B.cc.    D.E')
        b = test_lines('a.B.cC.    D.E')

        alignments = tuimerge.zealous_block_alignments(Merge3(z, a, b))
        self.assertEqual(list(alignments), [
            (0, 0, 0, False),
            (1, 1, 1, True),
            (1, 2, 2, False),
            (5, 3, 3, True),
            (5, 5, 5, False),
        ])

    def test_zealous_block_alignment_passthrough(self):
        z = test_lines('a.b. c .d. e')
        a = test_lines('a.B. cc.D. e')
        b = test_lines('a.bb.cC.dd.e')

        alignments = tuimerge.zealous_block_alignments(Merge3(z, a, b))
        self.assertEqual(list(alignments), [
            (0, 0, 0, False),
            (1, 1, 1, False),
            (4, 4, 4, False),
            (5, 5, 5, False),
        ])

class ChunkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.maxDiff = 2000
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
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 5), R(0, 5), R(0, 5), R(0, 5), tuimerge.Resolution.USE_A),
        ])

    def test_all_b(self):
        z = test_lines('a.b.c.d.e')
        a = z
        b = test_lines('A.B.C.D.E')
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 5), R(0, 5), R(0, 5), R(0, 5), tuimerge.Resolution.USE_B),
        ])

    def test_use_a_beginning(self):
        z = test_lines('a.b.c.d.e')
        a = test_lines('A.B.c.d.e')
        b = z
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 2), R(0, 2), R(0, 2), R(0, 2), tuimerge.Resolution.USE_A),
            C(R(2, 5), R(2, 5), R(2, 5), R(2, 5)),
        ])

    def test_use_a_middle(self):
        z = test_lines('a.b.c.d.e')
        a = test_lines('a.b.C.D.e')
        b = z
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 2), R(0, 2), R(0, 2), R(0, 2)),
            C(R(2, 4), R(2, 4), R(2, 4), R(2, 4), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(4, 5)),
        ])

    def test_use_a_deletion(self):
        z = test_lines('a.b.c.d.e')
        a = test_lines('a.b.  d.e')
        b = z
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 2), R(0, 2), R(0, 2), R(0, 2)),
            C(R(2, 3), R(2, 2), R(2, 3), R(2, 2), tuimerge.Resolution.USE_A),
            C(R(3, 5), R(2, 4), R(3, 5), R(2, 4)),
        ])

    def test_use_a_end(self):
        z = test_lines('a.b.c.d.e')
        a = test_lines('a.b.c.D.E')
        b = z
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 3), R(0, 3), R(0, 3), R(0, 3)),
            C(R(3, 5), R(3, 5), R(3, 5), R(3, 5), tuimerge.Resolution.USE_A),
        ])

    def test_use_b_deletion(self):
        z = test_lines('a.b.c.d.e')
        a = z
        b = test_lines('a.b.  d.e')
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 2), R(0, 2), R(0, 2), R(0, 2)),
            C(R(2, 3), R(2, 3), R(2, 2), R(2, 2), tuimerge.Resolution.USE_B),
            C(R(3, 5), R(3, 5), R(2, 4), R(2, 4)),
        ])

    def test_use_base(self):
        z = test_lines('a.b.c. d.e')
        a = test_lines('a.b.C .d.e')
        b = test_lines('a.b.cc.d.e')
        m = test_lines('a.b.c. d.e')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 2), R(0, 2), R(0, 2), R(0, 2)),
            C(R(2, 3), R(2, 3), R(2, 3), R(2, 3), tuimerge.Resolution.USE_BASE),
            C(R(3, 5), R(3, 5), R(3, 5), R(3, 5)),
        ])

    def test_same_use_base_empty(self):
        z = test_lines('a.b.   d.e')
        a = test_lines('a.b.C. d.e')
        b = test_lines('a.b.cc.d.e')
        m = test_lines('a.b.   d.e')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 2), R(0, 2), R(0, 2), R(0, 2)),
            C(R(2, 2), R(2, 3), R(2, 3), R(2, 2), tuimerge.Resolution.USE_BASE),
            C(R(2, 4), R(3, 5), R(3, 5), R(2, 4)),
        ])

    def test_same_use_base_empty_same(self):
        z = test_lines('a.b.  d.e')
        a = test_lines('a.b.C.d.e')
        b = test_lines('a.b.C.d.e')
        m = test_lines('a.b.  d.e')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 2), R(0, 2), R(0, 2), R(0, 2)),
            C(R(2, 2), R(2, 3), R(2, 3), R(2, 2), tuimerge.Resolution.USE_BASE),
            C(R(2, 4), R(3, 5), R(3, 5), R(2, 4)),
        ])

    def test_use_a_and_use_b(self):
        z = test_lines('a.b.c.d.e')
        a = test_lines('a.B.c.d.e')
        b = test_lines('a.b.c.D.e')
        m = zmerge_lines(z, a, b)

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
        m = zmerge_lines(z, a, b)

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
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 2), R(1, 2), R(1, 2), R(1, 8), tuimerge.Resolution.UNRESOLVED),
            C(R(2, 5), R(2, 5), R(2, 5), R(8, 11)),
        ])

    def test_zealous_conflict(self):
        z = test_lines('a.b.c .d.e')
        a = test_lines('a.B.cc.D.e')
        b = test_lines('a.B.cC.D.e')
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 2),   tuimerge.Resolution.USE_A),
            C(R(1, 4), R(2, 3), R(2, 3), R(2, 11),  tuimerge.Resolution.UNRESOLVED),
            C(R(4, 4), R(3, 4), R(3, 4), R(11, 12), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(12, 13)),
        ])

    def test_use_a_and_b_middle(self):
        z = test_lines('a.b.   c.d.e')
        a = test_lines('a.B.   c.d.e')
        b = test_lines('a.bb.  c.d.e')
        m = test_lines('a.B.bb.c.d.e')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 2), R(1, 2), R(1, 2), R(1, 3), tuimerge.Resolution.USE_A_FIRST),
            C(R(2, 5), R(2, 5), R(2, 5), R(3, 6)),
        ])

    def test_use_a_zealous_prefix(self):
        z = test_lines('a.  b.c.d.                e')
        a = test_lines('a.B.cc.                 D.e')
        b = test_lines('a.B.cC.                 D.e')
        m = test_lines('a.B.<.cc.|.b.c.d.=.cC.>.D.e')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 2),   tuimerge.Resolution.USE_A),
            C(R(1, 4), R(2, 3), R(2, 3), R(2, 11),  tuimerge.Resolution.UNRESOLVED),
            C(R(4, 4), R(3, 4), R(3, 4), R(11, 12), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(12, 13)),
        ])

    def test_use_base_zealous_prefix(self):
        z = test_lines('a.  b.c.d.                e')
        a = test_lines('a.B.cc.                 D.e')
        b = test_lines('a.B.cC.                 D.e')
        m = test_lines('a.  <.cc.|.b.c.d.=.cC.>.D.e')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 1),   tuimerge.Resolution.USE_BASE),
            C(R(1, 4), R(2, 3), R(2, 3), R(1, 10),  tuimerge.Resolution.UNRESOLVED),
            C(R(4, 4), R(3, 4), R(3, 4), R(10, 11), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(11, 12)),
        ])

    def test_use_a_zealous_suffix(self):
        z = test_lines('a.  b.c.d.                e')
        a = test_lines('a.B.cc.                 D.e')
        b = test_lines('a.B.cC.                 D.e')
        m = test_lines('a.B.<.cc.|.b.c.d.=.cC.>.D.e')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 2),   tuimerge.Resolution.USE_A),
            C(R(1, 4), R(2, 3), R(2, 3), R(2, 11),  tuimerge.Resolution.UNRESOLVED),
            C(R(4, 4), R(3, 4), R(3, 4), R(11, 12), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(12, 13)),
        ])

    def test_use_a_and_b_zealous_prefix(self):
        z = test_lines('a.    b.c.d.                e')
        a = test_lines('a.B.  cc.                 D.e')
        b = test_lines('a.B.  cC.                 D.e')
        m = test_lines('a.B.B.<.cc.|.b.c.d.=.cC.>.D.e')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 3),   tuimerge.Resolution.USE_A_FIRST),
            C(R(1, 4), R(2, 3), R(2, 3), R(3, 12),  tuimerge.Resolution.UNRESOLVED),
            C(R(4, 4), R(3, 4), R(3, 4), R(12, 13), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(13, 14)),
        ])

    def test_use_a_and_b_zealous_suffix(self):
        z = test_lines('a.  b.c.d.                  e')
        a = test_lines('a.B.cc.                 D.  e')
        b = test_lines('a.B.cC.                 D.  e')
        m = test_lines('a.B.<.cc.|.b.c.d.=.cC.>.D.D.e')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 2),   tuimerge.Resolution.USE_A),
            C(R(1, 4), R(2, 3), R(2, 3), R(2, 11),  tuimerge.Resolution.UNRESOLVED),
            C(R(4, 4), R(3, 4), R(3, 4), R(11, 13), tuimerge.Resolution.USE_A_FIRST),
            C(R(4, 5), R(4, 5), R(4, 5), R(13, 14)),
        ])

    def test_use_a_zealous_conflict(self):
        z = test_lines('a.  b.c.d.  e')
        a = test_lines('a.B.cc.   D.e')
        b = test_lines('a.B.cC.   D.e')
        m = test_lines('a.B.cc.   D.e')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 2), tuimerge.Resolution.USE_A),
            C(R(1, 4), R(2, 3), R(2, 3), R(2, 3), tuimerge.Resolution.USE_A),
            C(R(4, 4), R(3, 4), R(3, 4), R(3, 4), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(4, 5)),
        ])

    def test_use_b_zealous_conflict(self):
        z = test_lines('a.  b.c.d.  e')
        a = test_lines('a.B.cc.   D.e')
        b = test_lines('a.B.cC.   D.e')
        m = test_lines('a.B.cC.   D.e')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 2), tuimerge.Resolution.USE_A),
            C(R(1, 4), R(2, 3), R(2, 3), R(2, 3), tuimerge.Resolution.USE_B),
            C(R(4, 4), R(3, 4), R(3, 4), R(3, 4), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(4, 5)),
        ])

    def test_use_a_and_b_zealous_conflict(self):
        z = test_lines('a.  b.c.d.  e')
        a = test_lines('a.B.cc.   D.e')
        b = test_lines('a.B.cC.   D.e')
        m = test_lines('a.B.cc.cC.D.e')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 2), tuimerge.Resolution.USE_A),
            C(R(1, 4), R(2, 3), R(2, 3), R(2, 4), tuimerge.Resolution.USE_A_FIRST),
            C(R(4, 4), R(3, 4), R(3, 4), R(4, 5), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(5, 6)),
        ])

    def test_use_b_and_a_zealous_conflict(self):
        z = test_lines('a.  b.c.d.  e')
        a = test_lines('a.B.cc.   D.e')
        b = test_lines('a.B.cC.   D.e')
        m = test_lines('a.B.cC.cc.D.e')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 2), tuimerge.Resolution.USE_A),
            C(R(1, 4), R(2, 3), R(2, 3), R(2, 4), tuimerge.Resolution.USE_B_FIRST),
            C(R(4, 4), R(3, 4), R(3, 4), R(4, 5), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(5, 6)),
        ])

    def test_use_b_and_a_middle(self):
        z = test_lines('a.b.   c.d.e')
        a = test_lines('a.B.   c.d.e')
        b = test_lines('a.bb.  c.d.e')
        m = test_lines('a.bb.B.c.d.e')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 2), R(1, 2), R(1, 2), R(1, 3), tuimerge.Resolution.USE_B_FIRST),
            C(R(2, 5), R(2, 5), R(2, 5), R(3, 6)),
        ])

    # Zealous prefix only
    # Zealous suffix only
    # Zealous at beginning
    # Zealous at end
    # Zealous suffix only at beginning
    # Zealous prefix only at end
    # Zealous prefix USE_BASE
    # Zealous suffix USE_BASE
    # Zealous all three USE_BASE
    # More zealous scenarios
    # More complete coverage of non-edited resolutions generally
    # Parse non-zealous merges
    # EDITED (phew)
