from dataclasses import dataclass
from itertools import pairwise
from typing import NamedTuple, Optional, cast
from collections.abc import Iterable, Iterator, Sequence
from merge3 import Merge3, MergeRegion, SequenceMatcherProtocol, SyncRegion
import merge3
import difflib

from tuimerge import (
    Resolution as Resolution,
    SubprocessSequenceMatcher as SubprocessSequenceMatcher
)


Version = list[str]


class ZMerge3(Merge3[merge3.T]):
    def merge_regions(self) -> Iterator[MergeRegion]:
        for region in super().merge_regions():
            if region[0] != 'conflict':
                yield region
                continue

            _, base_start, base_end, a_start, a_end, b_start, b_end = region

            prefix_size, za_end, zb_end, suffix_size = \
                _zealous_parts_positions(
                    self.a[Range(a_start, a_end).slice],
                    self.b[Range(b_start, b_end).slice],
                    self.sequence_matcher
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


def _zealous_parts_positions[T](
        alines: Sequence[T], blines: Sequence[T],
        sequence_matcher: type[SequenceMatcherProtocol[T]]
) -> tuple[int, int, int, int]:
    matcher = sequence_matcher(a=alines, b=blines)
    matches = matcher.get_matching_blocks()
    sentinel = difflib.Match(*matches[-1])
    first = difflib.Match(*matches[0])
    last = difflib.Match(*matches[-2]) if len(matches) > 1 else None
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
    def slice(self) -> slice[int, int, None]:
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


def _matching_blocks_to_block_alignments[*TInts](
        matching_blocks: Iterable[tuple[*TInts, int]],
        initial: tuple[*TInts]
) -> Iterator[tuple[*TInts]]:
    for *match_list, size in matching_blocks:
        match = cast(tuple[*TInts], tuple(match_list))
        yield initial
        if match != initial:
            yield match
        new_initial = tuple(cast(int, n) + size for n in match)
        initial = cast(tuple[*TInts], new_initial)


def zealous_block_alignments(
        merge: Merge3[str],
) -> Iterator[tuple[int, int, int]]:
    merge_blocks = sync_regions_to_block_alignments(merge.find_sync_regions())
    yield (0, 0, 0)
    for (zstart, astart, bstart), (zend, aend, bend) in pairwise(merge_blocks):
        prefix, _, _, suffix = _zealous_parts_positions(
            merge.a[astart:aend],
            merge.b[bstart:bend],
            merge.sequence_matcher
        )
        if prefix:
            yield zstart, astart + prefix, bstart + prefix
        yield zend, aend - suffix, bend - suffix
        if suffix:
            yield zend, aend, bend


def list_startswith[T](big: list[T], small: list[T]) -> bool:
    return big[:len(small)] == small


def return_false(*_args: object, **_kwargs: object) -> bool:
    return False


def starts_with_conflict_a_part(ablock: Version, mblock: Version) -> bool:
    return (
        len(mblock) >= 2
        and mblock[0].startswith('<<<<<<<')
        and mblock[len(ablock) + 1].startswith('|||||||')
        and list_startswith(mblock[1:], ablock)
    )


def starts_with_conflict_b_part(bblock: Version, mblock: Version) -> bool:
    return (
        len(mblock) >= 2
        and mblock[0].startswith('=======')
        and mblock[len(bblock) + 1].startswith('>>>>>>>')
        and list_startswith(mblock[1:], bblock)
    )


class ResolutionMatcher(NamedTuple):
    block: list[str]
    resolution: Resolution | None

    @classmethod
    def longest_match_first_key(cls, matcher: ResolutionMatcher) -> int:
        """Pass to sort(key=) to sort matchers in decreasing order by block length"""
        return -len(matcher.block)


def chunks(
        z: Version, a: Version, b: Version, m: Version,
        sequence_matcher: Optional[type[SequenceMatcherProtocol[str]]] = None
) -> Iterator[Chunk]:
    merge = Merge3(z, a, b, sequence_matcher=sequence_matcher)
    merge_blocks = zealous_block_alignments(merge)
    diff_matches = merge.sequence_matcher(a=z, b=m).get_matching_blocks()
    diff_blocks = difflib_matching_blocks_to_block_alignments(diff_matches)

    itm = pairwise(merge_blocks)
    itd = pairwise(diff_blocks)

    dmstart = dmend = dzstart = dzend = mzend = 0 # for assertion edge cases
    for (mzstart, mastart, mbstart), (mzend, maend, mbend) in itm:
        assert mzstart <= dzend
        if mzstart == dzend:
            (dzstart, dmstart), (dzend, dmend) = next(itd)
        assert mzstart == dzstart

        while True:
            zblock = z[mzstart:mzend]
            ablock = a[mastart:maend]
            bblock = b[mbstart:mbend]
            mblock = m[dmstart:dmend]

            resolution: Resolution | None
            if starts_with_conflict_a_part(ablock, mblock):
                new_dmstart = dmstart + 1 + len(ablock) + 1

                if new_dmstart == dmend:
                    (_, new_dmstart), (_, dmend) = next(itd)
                    mzblock = m[new_dmstart:dmend]
                    (_, new_dmstart), (dzend, dmend) = next(itd)
                    mbblock = m[new_dmstart:dmend]
                    assert mzblock == zblock
                    mblock.extend(mzblock)
                    mblock.extend(mbblock)

                mbblock = mblock[new_dmstart - dmstart:]  # or m[new_dmstart:]
                assert starts_with_conflict_b_part(bblock, mbblock)

                resolution = Resolution.UNRESOLVED
                new_dmstart += 1 + len(bblock) + 1
            else:
                is_match = zblock == ablock == bblock
                base_resolution = None if is_match else Resolution.USE_BASE

                # Tie breaks determined by pre-sort order
                matchers: list[ResolutionMatcher] = [
                    ResolutionMatcher(zblock,          base_resolution),
                    ResolutionMatcher(ablock,          Resolution.USE_A),
                    ResolutionMatcher(bblock,          Resolution.USE_B),
                    ResolutionMatcher(ablock + bblock, Resolution.USE_A_FIRST),
                    ResolutionMatcher(bblock + ablock, Resolution.USE_B_FIRST),
                ]
                matchers.sort(key=ResolutionMatcher.longest_match_first_key)

                for expected, res in matchers:
                    if list_startswith(mblock, expected):
                        resolution = res
                        new_dmstart = dmstart + len(expected)
                        break
                else:
                    raise NotImplementedError

            yield Chunk(
                Range(mzstart, mzend),
                Range(mastart, maend),
                Range(mbstart, mbend),
                Range(dmstart, new_dmstart),
                resolution
            )

            if new_dmstart == dmend:
                break
            assert new_dmstart < dmend
            dmstart = new_dmstart

            (mzstart, mastart, mbstart), (mzend, maend, mbend) = next(itm)
    assert mzend == dzend
