from dataclasses import dataclass
from itertools import pairwise
from typing import Iterable, Iterator, Optional, Sequence, TypeVarTuple, cast
from merge3 import Merge3, MergeRegion, SyncRegion
import merge3
import difflib

from tuimerge import Resolution as Resolution


TInts = TypeVarTuple('TInts') # future: bound=int
Version = list[str]


class ZMerge3(Merge3[merge3.T]):
    def merge_regions(self) -> Iterator[MergeRegion]:
        for region in super().merge_regions():
            if region[0] != 'conflict':
                yield region
                continue

            _, base_start, base_end, a_start, a_end, b_start, b_end = region

            prefix_size, za_end, zb_end, suffix_size = \
                self._zealous_parts_positions(
                    self.a[Range(a_start, a_end).slice],
                    self.b[Range(b_start, b_end).slice],
            )

            if prefix_size:
                yield 'same', a_start, a_start + prefix_size
            yield (
                'conflict',
                base_start, base_end,
                a_start + prefix_size, a_start + za_end,
                b_start + prefix_size, b_start + zb_end)
            if suffix_size:
                yield 'same', a_end - suffix_size, a_end

    def _zealous_parts_positions(
            self,
            alines: Sequence[merge3.T], blines: Sequence[merge3.T]
    ) -> tuple[int, int, int, int]:
        matcher = self.sequence_matcher(a=alines, b=blines)
        matches = cast(Sequence[difflib.Match], matcher.get_matching_blocks())
        sentinel = matches[-1]
        first = matches[0]
        last = matches[-2] if len(matches) > 1 else None
        prefix = first if first.a == first.b == 0 else difflib.Match(0, 0, 0)
        suffix = last if last and (
            difflib.Match(last.a + last.size, last.b + last.size, 0) == sentinel
        ) else sentinel

        if prefix == suffix:
            return 0, prefix.size, prefix.size, 0
        return prefix.size, suffix.a, suffix.b, suffix.size


@dataclass
class Range:
    start: int
    end: int

    @property
    def slice(self):
        return slice(self.start, self.end)


@dataclass
class Chunk:
    base: Range
    a: Range
    b: Range
    merge: Range
    resolution: Optional[Resolution] = None


def sync_regions_to_block_alignments(
        sync_regions: Sequence[SyncRegion]
) -> Iterator[tuple[int, int, int]]:
    matching_blocks = sync_regions_to_matching_blocks(sync_regions)
    yield from merge3_matching_blocks_to_block_alignments(matching_blocks)


def sync_regions_to_matching_blocks(
        sync_regions: Sequence[SyncRegion]
) -> Iterator[tuple[int, int, int, int]]:
    """Convert merge3 sync_regions to difflib-style zmatch, amatch, bmatch, size"""
    for zmatch, zend, amatch, aend, bmatch, bend in sync_regions:
        assert zend - zmatch == aend - amatch
        assert zend - zmatch == bend - bmatch
        yield zmatch, amatch, bmatch, zend - zmatch


def merge3_matching_blocks_to_block_alignments(
        matching_blocks: Iterable[tuple[int, int, int, int]]
) -> Iterator[tuple[int, int, int]]:
    return _matching_blocks_to_block_alignments(matching_blocks, (0, 0, 0))


def difflib_matching_blocks_to_block_alignments(
        matching_blocks: Iterable[tuple[int, int, int]]
) -> Iterator[tuple[int, int]]:
    return _matching_blocks_to_block_alignments(matching_blocks, (0, 0))


def _matching_blocks_to_block_alignments(
        matching_blocks: Iterable[tuple[*TInts, int]],
        initial: tuple[*TInts]
) -> Iterator[tuple[*TInts]]:
    for *rest, size in matching_blocks:
        match = cast(tuple[*TInts], tuple(rest))
        yield initial
        if match != initial:
            yield match
        initial = cast(tuple[*TInts], tuple(cast(int, n) + size for n in match))


def chunks(z: Version, a: Version, b: Version, m: Version) -> Iterator[Chunk]:
    resolution: Resolution | None

    merge = Merge3(z, a, b)
    merge_blocks = sync_regions_to_block_alignments(merge.find_sync_regions())
    matches = merge.sequence_matcher(a=z, b=m).get_matching_blocks()
    diff_blocks = difflib_matching_blocks_to_block_alignments(matches)

    itm = pairwise(merge_blocks)
    itd = pairwise(diff_blocks)

    for (mzstart, mastart, mbstart), (mzend, maend, mbend) in itm:
        (dzstart, dmstart), (dzend, dmend) = next(itd)

        assert mzstart == dzstart

        zblock = z[mzstart:mzend]
        ablock = a[mastart:maend]
        bblock = b[mbstart:mbend]
        mblock = m[dmstart:dmend]

        if mblock[-1].startswith('|||||||'):
            start_marker = next((i for (i, line) in enumerate(mblock)
                                 if line.startswith('<<<<<<<')), None)
            assert start_marker is not None

            prefix = mblock[:start_marker]

            zealous_start_adjust = 0
            if (
                prefix == ablock[:start_marker]
                and prefix == bblock[:start_marker]
            ):
                zealous_start_adjust = start_marker
                resolution = Resolution.USE_A
            elif (
                ablock[:start_marker // 2] == bblock[:start_marker // 2]
                and prefix == ablock[:start_marker // 2] * 2
            ):
                zealous_start_adjust = start_marker // 2
                resolution = Resolution.USE_A_FIRST
            else:
                raise NotImplementedError

            if start_marker:
                yield Chunk(
                    Range(mzstart, mzstart),
                    Range(mastart, mastart + zealous_start_adjust),
                    Range(mbstart, mbstart + zealous_start_adjust),
                    Range(dmstart, dmstart + start_marker),
                    resolution
                )

            (_, block_dmstart), (_, block_dmend) = next(itd)
            mzblock = m[block_dmstart:block_dmend]
            (_, block_dmstart), (dzend, dmend) = next(itd)
            mbblock = m[block_dmstart:dmend]

            assert mzblock == zblock
            assert mbblock[0].startswith('=======')

            end_marker = next((i for (i, line) in enumerate(reversed(mbblock))
                               if line.startswith('>>>>>>>')), None)
            assert end_marker is not None

            zealous_end_adjust = 0
            suffix = mbblock[len(mbblock) - end_marker:]
            if (
                suffix == ablock[len(ablock) - end_marker:]
                and suffix == bblock[len(bblock) - end_marker:]
            ):
                zealous_end_adjust = end_marker
                resolution = Resolution.USE_A
            elif (
                ablock[len(ablock) - end_marker // 2:] == bblock[len(bblock) - end_marker // 2:]
                and suffix == ablock[len(ablock) - end_marker // 2:] * 2
            ):
                zealous_end_adjust = end_marker // 2
                resolution = Resolution.USE_A_FIRST
            else:
                raise NotImplementedError

            yield Chunk(
                Range(mzstart, mzend),
                Range(mastart + zealous_start_adjust, maend - zealous_end_adjust),
                Range(mbstart + zealous_start_adjust, mbend - zealous_end_adjust),
                Range(dmstart + start_marker, dmend - end_marker),
                Resolution.UNRESOLVED
            )

            if end_marker:
                yield Chunk(
                    Range(mzend, mzend),
                    Range(maend - zealous_end_adjust, maend),
                    Range(mbend - zealous_end_adjust, mbend),
                    Range(dmend - end_marker, dmend),
                    resolution
                )
        else:
            if mblock == zblock:
                resolution = None
            elif mblock == ablock:
                resolution = Resolution.USE_A
            elif mblock == bblock:
                resolution = Resolution.USE_B
            elif mblock == ablock + bblock:
                resolution = Resolution.USE_A_FIRST
            elif mblock == bblock + ablock:
                resolution = Resolution.USE_B_FIRST
            else:
                raise NotImplementedError

            yield Chunk(
                Range(mzstart, mzend),
                Range(mastart, maend),
                Range(mbstart, mbend),
                Range(dmstart, dmend),
                resolution
            )

        assert mzend == dzend
