from dataclasses import dataclass
from typing import Iterable, Iterator, Optional, Sequence, TypeVarTuple, cast
from merge3 import Merge3, MergeRegion, SyncRegion
import merge3
import difflib

from tuimerge import Resolution as Resolution


Ts = TypeVarTuple('Ts')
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
        matching_blocks: Iterable[tuple[*Ts, int]],
        initial: tuple[*Ts]
) -> Iterator[tuple[*Ts]]:
    yield initial
    for *rest, size in matching_blocks:
        match = tuple(rest)
        if match != initial:
            yield cast(tuple[*Ts], match)
        next = cast(tuple[*Ts], tuple(cast(int, n) + size for n in match))
        if size:
            yield next
        initial = next


def chunks(
        z: Version,
        a: Version,
        b: Version,
        m: Version,
) -> Iterator[Chunk]:
    merge = Merge3(z, a, b)
    merge_blocks = list(sync_regions_to_block_alignments(merge.find_sync_regions()))
    matches = merge.sequence_matcher(a=z, b=m).get_matching_blocks()
    diff_blocks = list(difflib_matching_blocks_to_block_alignments(matches))

    di = 0
    for mi in range(len(merge_blocks) - 1):
        mzstart, mastart, mbstart = merge_blocks[mi]
        mzend, maend, mbend = merge_blocks[mi + 1]
        dzstart, dmstart = diff_blocks[di]
        dzend, dmend = diff_blocks[di + 1]

        if mzstart != dzstart:
            raise NotImplementedError

        zblock = z[mzstart:mzend]
        ablock = a[mastart:maend]
        bblock = b[mbstart:mbend]
        mblock = m[dmstart:dmend]

        if (mblock[0].startswith('<<<<<<<')
            and mblock[-1].startswith('|||||||')
            and mblock[1:len(mblock) - 1] == ablock):

            for _ in range(2):
                di += 1
                _dzstart, next_dmstart = diff_blocks[di]
                dzend, dmend = diff_blocks[di + 1]
                mblock.extend(m[next_dmstart:dmend])
            resolution = Resolution.UNRESOLVED
        elif mblock == zblock:
            resolution = None
        elif mblock == ablock:
            resolution = Resolution.USE_A
        elif mblock == bblock:
            resolution = Resolution.USE_B
        else:
            raise NotImplementedError

        if mzend != dzend:
            raise NotImplementedError

        chunk = Chunk(
            Range(mzstart, mzend),
            Range(mastart, maend),
            Range(mbstart, mbend),
            Range(dmstart, dmend),
            resolution)

        yield chunk

        di += 1
