# mypy: allow-untyped-defs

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
    return [f'{markers.get(l, l)}\n' for l in s.replace(' ', '')]


def zmerge_lines(z: Version, a: Version, b: Version) -> Version:
    return list(tuimerge.ZMerge3(z, a, b).merge_lines(base_marker='|||||||'))


class ZMergeTests(unittest.TestCase):
    def test_zealous_merge(self):
        z = test_lines('12345')
        a = test_lines('1sas5')
        b = test_lines('1sbs5')
        m = zmerge_lines(z, a, b)
        self.assertEqual(m, test_lines('1s<a|234=b>s5'))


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
        z = test_lines('1   234   5')
        a = test_lines('1 s a   s 5')
        b = test_lines('1 s b   s 5')

        alignments = tuimerge.zealous_block_alignments(Merge3(z, a, b))
        self.assertEqual(list(alignments), [
            (0, 0, 0),
            (1, 1, 1),
            (1, 2, 2),
            (4, 3, 3),
            (4, 4, 4),
            (5, 5, 5),
        ])

    def test_zealous_block_alignments_prefix_only(self):
        z = test_lines('1   23 45')
        a = test_lines('1 s a  45')
        b = test_lines('1 s b  45')

        alignments = tuimerge.zealous_block_alignments(Merge3(z, a, b))
        self.assertEqual(list(alignments), [
            (0, 0, 0),
            (1, 1, 1),
            (1, 2, 2),
            (3, 3, 3),
            (5, 5, 5),
        ])

    def test_zealous_block_alignments_prefix_only_beginning(self):
        z = test_lines('   123 45')
        a = test_lines('ss a   45')
        b = test_lines('ss b   45')

        alignments = tuimerge.zealous_block_alignments(Merge3(z, a, b))
        self.assertEqual(list(alignments), [
            (0, 0, 0),
            (0, 2, 2),
            (3, 3, 3),
            (5, 5, 5),
        ])

    def test_zealous_block_alignments_suffix_only(self):
        z = test_lines('12 34   5')
        a = test_lines('12 a  s 5')
        b = test_lines('12 b  s 5')

        alignments = tuimerge.zealous_block_alignments(Merge3(z, a, b))
        self.assertEqual(list(alignments), [
            (0, 0, 0),
            (2, 2, 2),
            (4, 3, 3),
            (4, 4, 4),
            (5, 5, 5),
        ])

    def test_zealous_block_alignments_suffix_only_end(self):
        z = test_lines('12 345')
        a = test_lines('12 a   ss')
        b = test_lines('12 b   ss')

        alignments = tuimerge.zealous_block_alignments(Merge3(z, a, b))
        self.assertEqual(list(alignments), [
            (0, 0, 0),
            (2, 2, 2),
            (5, 3, 3),
            (5, 5, 5),
        ])

    def test_zealous_block_alignments_beginning(self):
        z = test_lines('   1234   5')
        a = test_lines('ss a    s 5')
        b = test_lines('ss b    s 5')

        alignments = tuimerge.zealous_block_alignments(Merge3(z, a, b))
        self.assertEqual(list(alignments), [
            (0, 0, 0),
            (0, 2, 2),
            (4, 3, 3),
            (4, 4, 4),
            (5, 5, 5),
        ])

    def test_zealous_block_alignments_end(self):
        z = test_lines('1   2345')
        a = test_lines('1 s a    ss')
        b = test_lines('1 s b    ss')

        alignments = tuimerge.zealous_block_alignments(Merge3(z, a, b))
        self.assertEqual(list(alignments), [
            (0, 0, 0),
            (1, 1, 1),
            (1, 2, 2),
            (5, 3, 3),
            (5, 5, 5),
        ])

    def test_zealous_block_alignment_passthrough(self):
        z = test_lines('1 234 5')
        a = test_lines('1 aaa 5')
        b = test_lines('1 bbb 5')

        alignments = tuimerge.zealous_block_alignments(Merge3(z, a, b))
        self.assertEqual(list(alignments), [
            (0, 0, 0),
            (1, 1, 1),
            (4, 4, 4),
            (5, 5, 5),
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
        z = a = b = m = test_lines('12345')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [C(R(0, 5), R(0, 5), R(0, 5), R(0, 5))])

    def test_all_a(self):
        z = test_lines('12345')
        a = test_lines('aaaaa')
        b = z
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 5), R(0, 5), R(0, 5), R(0, 5), tuimerge.Resolution.USE_A),
        ])

    def test_all_b(self):
        z = test_lines('12345')
        a = z
        b = test_lines('bbbbb')
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 5), R(0, 5), R(0, 5), R(0, 5), tuimerge.Resolution.USE_B),
        ])

    def test_use_a_beginning(self):
        z = test_lines('12 345')
        a = test_lines('aa 345')
        b = z
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 2), R(0, 2), R(0, 2), R(0, 2), tuimerge.Resolution.USE_A),
            C(R(2, 5), R(2, 5), R(2, 5), R(2, 5)),
        ])

    def test_use_a_middle(self):
        z = test_lines('12 34 5')
        a = test_lines('12 aa 5')
        b = z
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 2), R(0, 2), R(0, 2), R(0, 2)),
            C(R(2, 4), R(2, 4), R(2, 4), R(2, 4), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(4, 5)),
        ])

    def test_use_a_deletion(self):
        z = test_lines('12 3 45')
        a = test_lines('12   45')
        b = z
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 2), R(0, 2), R(0, 2), R(0, 2)),
            C(R(2, 3), R(2, 2), R(2, 3), R(2, 2), tuimerge.Resolution.USE_A),
            C(R(3, 5), R(2, 4), R(3, 5), R(2, 4)),
        ])

    def test_use_a_addition(self):
        z = test_lines('12   45')
        a = test_lines('12 3 45')
        b = z
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 2), R(0, 2), R(0, 2), R(0, 2)),
            C(R(2, 2), R(2, 3), R(2, 2), R(2, 3), tuimerge.Resolution.USE_A),
            C(R(2, 4), R(3, 5), R(2, 4), R(3, 5)),
        ])

    def test_use_a_end(self):
        z = test_lines('123 45')
        a = test_lines('123 aa')
        b = z
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 3), R(0, 3), R(0, 3), R(0, 3)),
            C(R(3, 5), R(3, 5), R(3, 5), R(3, 5), tuimerge.Resolution.USE_A),
        ])

    def test_use_b_deletion(self):
        z = test_lines('12 3 45')
        a = z
        b = test_lines('12   45')
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 2), R(0, 2), R(0, 2), R(0, 2)),
            C(R(2, 3), R(2, 3), R(2, 2), R(2, 2), tuimerge.Resolution.USE_B),
            C(R(3, 5), R(3, 5), R(2, 4), R(2, 4)),
        ])

    def test_use_base(self):
        z = test_lines('12 3 45')
        a = test_lines('12 a 45')
        b = test_lines('12 b 45')
        m = test_lines('12 3 45')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 2), R(0, 2), R(0, 2), R(0, 2)),
            C(R(2, 3), R(2, 3), R(2, 3), R(2, 3), tuimerge.Resolution.USE_BASE),
            C(R(3, 5), R(3, 5), R(3, 5), R(3, 5)),
        ])

    def test_use_base_empty(self):
        z = test_lines('12   45')
        a = test_lines('12 a 45')
        b = test_lines('12 b 45')
        m = test_lines('12   45')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 2), R(0, 2), R(0, 2), R(0, 2)),
            C(R(2, 2), R(2, 3), R(2, 3), R(2, 2), tuimerge.Resolution.USE_BASE),
            C(R(2, 4), R(3, 5), R(3, 5), R(2, 4)),
        ])

    def test_use_base_empty_same(self):
        z = test_lines('12   45')
        a = test_lines('12 s 45')
        b = test_lines('12 s 45')
        m = test_lines('12   45')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 2), R(0, 2), R(0, 2), R(0, 2)),
            C(R(2, 2), R(2, 3), R(2, 3), R(2, 2), tuimerge.Resolution.USE_BASE),
            C(R(2, 4), R(3, 5), R(3, 5), R(2, 4)),
        ])

    def test_use_a_and_use_b(self):
        z = test_lines('1 2 3 4 5')
        a = test_lines('1 a 3 4 5')
        b = test_lines('1 2 3 b 5')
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
        z = test_lines('1 2  3 4  5')
        a = test_lines('1 aa 3 4  5')
        b = test_lines('1 2  3 bb 5')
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
        z = test_lines('1 2 345')
        a = test_lines('1 a 345')
        b = test_lines('1 b 345')
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 2), R(1, 2), R(1, 2), R(1, 8), tuimerge.Resolution.UNRESOLVED),
            C(R(2, 5), R(2, 5), R(2, 5), R(8, 11)),
        ])

    def test_conflict_empty_base(self):
        z = test_lines('12   45')
        a = test_lines('12 a 45')
        b = test_lines('12 b 45')
        m = zmerge_lines(z, a, b)

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 2), R(0, 2), R(0, 2), R(0, 2)),
            C(R(2, 2), R(2, 3), R(2, 3), R(2, 8), tuimerge.Resolution.UNRESOLVED),
            C(R(2, 4), R(3, 5), R(3, 5), R(8, 10)),
        ])

    def test_zealous_conflict(self):
        z = test_lines('1 2 3 4 5')
        a = test_lines('1 s a s 5')
        b = test_lines('1 s b s 5')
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
        z = test_lines('1 2  345')
        a = test_lines('1 a  345')
        b = test_lines('1 b  345')
        m = test_lines('1 ab 345')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 2), R(1, 2), R(1, 2), R(1, 3), tuimerge.Resolution.USE_A_FIRST),
            C(R(2, 5), R(2, 5), R(2, 5), R(3, 6)),
        ])

    def test_use_a_zealous_prefix_and_suffix(self):
        z = test_lines('1   234         5')
        a = test_lines('1 s a         s 5')
        b = test_lines('1 s b         s 5')
        m = test_lines('1 s <a|234=b> s 5')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 2),   tuimerge.Resolution.USE_A),
            C(R(1, 4), R(2, 3), R(2, 3), R(2, 11),  tuimerge.Resolution.UNRESOLVED),
            C(R(4, 4), R(3, 4), R(3, 4), R(11, 12), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(12, 13)),
        ])

    def test_use_base_zealous_prefix(self):
        z = test_lines('1   234         5')
        a = test_lines('1 s a         s 5')
        b = test_lines('1 s b         s 5')
        m = test_lines('1   <a|234=b> s 5')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 1),   tuimerge.Resolution.USE_BASE),
            C(R(1, 4), R(2, 3), R(2, 3), R(1, 10),  tuimerge.Resolution.UNRESOLVED),
            C(R(4, 4), R(3, 4), R(3, 4), R(10, 11), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(11, 12)),
        ])

    def test_use_base_zealous_suffix(self):
        z = test_lines('1   234         5')
        a = test_lines('1 s a         s 5')
        b = test_lines('1 s b         s 5')
        m = test_lines('1 s <a|234=b>   5')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 2),   tuimerge.Resolution.USE_A),
            C(R(1, 4), R(2, 3), R(2, 3), R(2, 11),  tuimerge.Resolution.UNRESOLVED),
            C(R(4, 4), R(3, 4), R(3, 4), R(11, 11), tuimerge.Resolution.USE_BASE),
            C(R(4, 5), R(4, 5), R(4, 5), R(11, 12)),
        ])

    def test_use_a_and_b_zealous_prefix(self):
        z = test_lines('1    234         5')
        a = test_lines('1 s  a         s 5')
        b = test_lines('1 s  b         s 5')
        m = test_lines('1 ss <a|234=b> s 5')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 3),   tuimerge.Resolution.USE_A_FIRST),
            C(R(1, 4), R(2, 3), R(2, 3), R(3, 12),  tuimerge.Resolution.UNRESOLVED),
            C(R(4, 4), R(3, 4), R(3, 4), R(12, 13), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(13, 14)),
        ])

    def test_use_a_and_b_zealous_suffix(self):
        z = test_lines('1   234          5')
        a = test_lines('1 s a         s  5')
        b = test_lines('1 s b         s  5')
        m = test_lines('1 s <a|234=b> ss 5')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 2),   tuimerge.Resolution.USE_A),
            C(R(1, 4), R(2, 3), R(2, 3), R(2, 11),  tuimerge.Resolution.UNRESOLVED),
            C(R(4, 4), R(3, 4), R(3, 4), R(11, 13), tuimerge.Resolution.USE_A_FIRST),
            C(R(4, 5), R(4, 5), R(4, 5), R(13, 14)),
        ])

    def test_use_a_zealous_conflict(self):
        z = test_lines('1   234   5')
        a = test_lines('1 s a   s 5')
        b = test_lines('1 s b   s 5')
        m = test_lines('1 s a   s 5')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 2), tuimerge.Resolution.USE_A),
            C(R(1, 4), R(2, 3), R(2, 3), R(2, 3), tuimerge.Resolution.USE_A),
            C(R(4, 4), R(3, 4), R(3, 4), R(3, 4), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(4, 5)),
        ])

    def test_use_b_zealous_conflict(self):
        z = test_lines('1   234   5')
        a = test_lines('1 s a   s 5')
        b = test_lines('1 s b   s 5')
        m = test_lines('1 s b   s 5')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 2), tuimerge.Resolution.USE_A),
            C(R(1, 4), R(2, 3), R(2, 3), R(2, 3), tuimerge.Resolution.USE_B),
            C(R(4, 4), R(3, 4), R(3, 4), R(3, 4), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(4, 5)),
        ])

    def test_use_a_and_b_zealous_conflict(self):
        z = test_lines('1   234   5')
        a = test_lines('1 s a   s 5')
        b = test_lines('1 s b   s 5')
        m = test_lines('1 s ab  s 5')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 2), tuimerge.Resolution.USE_A),
            C(R(1, 4), R(2, 3), R(2, 3), R(2, 4), tuimerge.Resolution.USE_A_FIRST),
            C(R(4, 4), R(3, 4), R(3, 4), R(4, 5), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(5, 6)),
        ])

    def test_use_b_and_a_zealous_conflict(self):
        z = test_lines('1   234   5')
        a = test_lines('1 s a   s 5')
        b = test_lines('1 s b   s 5')
        m = test_lines('1 s ba  s 5')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 2), tuimerge.Resolution.USE_A),
            C(R(1, 4), R(2, 3), R(2, 3), R(2, 4), tuimerge.Resolution.USE_B_FIRST),
            C(R(4, 4), R(3, 4), R(3, 4), R(4, 5), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(4, 5), R(4, 5), R(5, 6)),
        ])

    def test_use_base_entire_zealous_conflict(self):
        z = test_lines('1   234   5')
        a = test_lines('1 s a   s 5')
        b = test_lines('1 s b   s 5')
        m = test_lines('1   234   5')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 1), tuimerge.Resolution.USE_BASE),
            C(R(1, 4), R(2, 3), R(2, 3), R(1, 4), tuimerge.Resolution.USE_BASE),
            C(R(4, 4), R(3, 4), R(3, 4), R(4, 4), tuimerge.Resolution.USE_BASE),
            C(R(4, 5), R(4, 5), R(4, 5), R(4, 5)),
        ])

    def test_use_base_prefix_and_suffix_use_empty_a_zealous_conflict(self):
        z = test_lines('1   234   5')
        a = test_lines('1 s     S 5')
        b = test_lines('1 s b   S 5')
        m = test_lines('1         5')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 1), tuimerge.Resolution.USE_BASE),
            C(R(1, 4), R(2, 2), R(2, 3), R(1, 1), tuimerge.Resolution.USE_A),
            C(R(4, 4), R(2, 3), R(3, 4), R(1, 1), tuimerge.Resolution.USE_BASE),
            C(R(4, 5), R(3, 4), R(4, 5), R(1, 2)),
        ])

    def test_use_empty_a_zealous_conflict(self):
        z = test_lines('1   234   5')
        a = test_lines('1 s     S 5')
        b = test_lines('1 s b   S 5')
        m = test_lines('1 s     S 5')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 1), R(1, 2), R(1, 2), R(1, 2), tuimerge.Resolution.USE_A),
            C(R(1, 4), R(2, 2), R(2, 3), R(2, 2), tuimerge.Resolution.USE_A),
            C(R(4, 4), R(2, 3), R(3, 4), R(2, 3), tuimerge.Resolution.USE_A),
            C(R(4, 5), R(3, 4), R(4, 5), R(3, 4)),
        ])

    def test_use_b_and_a_middle(self):
        z = test_lines('1 2  345')
        a = test_lines('1 a  345')
        b = test_lines('1 b  345')
        m = test_lines('1 ba 345')

        chunks = list(tuimerge.chunks(z, a, b, m))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 1)),
            C(R(1, 2), R(1, 2), R(1, 2), R(1, 3), tuimerge.Resolution.USE_B_FIRST),
            C(R(2, 5), R(2, 5), R(2, 5), R(3, 6)),
        ])

    def test_alternate_sequence_matcher(self):
        # Test data chosen to have different match sequences under Gestalt
        # (difflib) and Myers (GNU) diff algorithms
        z = test_lines('x  xx')
        a = test_lines('a  xx')
        b = test_lines('b  xx')
        m = test_lines('ab xx')

        chunks = list(tuimerge.chunks(z, a, b, m, tuimerge.SubprocessSequenceMatcher))

        self.assertEqual(chunks, [
            C(R(0, 1), R(0, 1), R(0, 1), R(0, 2), tuimerge.Resolution.USE_A_FIRST),
            C(R(1, 3), R(1, 3), R(1, 3), R(2, 4)),
        ])

    # Zealous prefix only
    # Zealous suffix only
    # Zealous at beginning
    # Zealous at end
    # Zealous suffix only at beginning
    # Zealous prefix only at end
    # More zealous scenarios
    # More complete coverage of non-edited resolutions generally
    # Parse non-zealous merges
    # EDITED (phew)
