"""Regression tests for the Plackett-Burman screen's dispatch order and analysis.

Run:  .venv/bin/python codebase/tune/test_pb_design.py

These cover one defect found on 2026-09-05, which had two halves:

  (a) rows were dispatched and executed in ascending index order, which aliases
      the dispatch with the design's own Walsh-Hadamard bit structure, so every
      PARTIAL screen was a maximally degenerate subset rather than a random one;
  (b) --pb-analyse then reported the resulting unestimable and aliased contrasts
      as 'below resolution' -- a positive claim of a small effect -- and fed the
      aliased duplicates to Lenth's PSE as if they were independent.

The screen that exposed it had completed rows 0, 1, 34 and 35; `box`, `degrees`,
`scale` and `hsv_v` were pinned at their high level by the dispatch order alone
and printed as measured-and-small. test_observed_partial_screen_is_degenerate
and test_unestimable_is_never_reported_as_small pin that exact case.

No pytest in this venv; stdlib unittest only.
"""
import os
import random
import statistics
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tune_optuna import (_hadamard, _prime_power, alias_groups,  # noqa: E402
                         design_run_order, lenth, parse_runs, pb_matrix,
                         prefix_resolution, run_order)

N_FACT = 64
N_CENTRE = 4
N_RUNS = N_FACT + N_CENTRE
K = 24                      # factors in the live screen


def build_matrix():
    """The live screen's contrast matrix as plain lists: factor cols, dummy cols."""
    X, n = pb_matrix(K, N_FACT)
    assert n == N_FACT
    full = [[int(v) for v in r] for r in X]
    return full, [r[:K] for r in full], [r[K:] for r in full]


def fake_design(coded, dummies, order=None):
    return {'factors': [f'f{j}' for j in range(K)],
            'coded': coded + [[0] * K for _ in range(N_CENTRE)],
            'dummy_coded': dummies + [[0] * (N_FACT - 1 - K) for _ in range(N_CENTRE)],
            'n_factorial': N_FACT, 'n_runs': N_RUNS,
            'n_dummy_columns': N_FACT - 1 - K,
            **({'run_order': order} if order else {})}


def n_constant_columns(full, rows):
    """Contrast columns with no low level across `rows` -- i.e. unestimable."""
    return sum(1 for j in range(len(full[0]))
               if len({full[i][j] for i in rows}) == 1)


def n_distinct_directions(full, rows):
    """Contrasts the rows can SEPARATE: distinct non-constant columns up to sign.

    This is the resolution of a partial design. Columns sharing a direction are
    aliased and give one number between them; constant columns give none at all.
    """
    seen = set()
    for j in range(len(full[0])):
        v = tuple(full[i][j] for i in rows)
        lead = next((x for x in v if x), 1)
        seen.add(v if lead > 0 else tuple(-x for x in v))
    return len([d for d in seen if len(set(d)) > 1])


class TestDesignIntegrity(unittest.TestCase):
    """The fix must reorder execution and nothing else."""

    def test_run_order_is_a_permutation(self):
        full, coded, dummies = build_matrix()
        order = run_order(full, N_FACT, N_RUNS, seed=0)
        self.assertEqual(sorted(order), list(range(N_RUNS)))

    def test_matrix_itself_is_untouched(self):
        """Reordering rows must not disturb balance or orthogonality."""
        full, _, _ = build_matrix()
        n_cols = len(full[0])
        for j in range(n_cols):
            self.assertEqual(sum(full[i][j] for i in range(N_FACT)), 0,
                             f'column {j} is not balanced')
        for a in range(0, n_cols, 7):            # sampled: full check is 63*63
            for b in range(a + 1, n_cols, 11):
                dot = sum(full[i][a] * full[i][b] for i in range(N_FACT))
                self.assertEqual(dot, 0, f'columns {a},{b} are not orthogonal')

    def test_centre_points_are_spread_not_trailing(self):
        """An interrupted screen still needs replicates for pure error/curvature."""
        full, coded, dummies = build_matrix()
        order = run_order(full, N_FACT, N_RUNS, seed=0)
        first_centre = min(order.index(i) for i in range(N_FACT, N_RUNS))
        self.assertLess(first_centre, N_RUNS // 2,
                        'no centre replicate in the first half of the order')


class TestDispatchOrder(unittest.TestCase):
    """(a) -- index order aliases the design; run_order must not."""

    def test_four_rows_are_degenerate_for_any_choice_of_four(self):
        """The 2026-09-05 case, and the correction to the first diagnosis of it.

        Rows 0, 1, 34, 35 pinned `box`, `degrees`, `scale` and `hsv_v` at their
        high level, which was briefly read as those rows being an unusually bad
        draw. They are not. Four rows span at most 2**3 = 8 sign-normalised
        directions whichever four they are, so ~7 of 63 columns are unestimable
        and the rest alias into 8 groups for ANY choice. The pattern is
        arithmetic, not sampling luck and not signal.
        """
        full, coded, dummies = build_matrix()
        observed = [0, 1, 34, 35]
        self.assertEqual(n_distinct_directions(full, observed), 7)
        self.assertEqual(n_constant_columns(full, observed), 7)

        random.seed(0)
        draws = [n_distinct_directions(full, random.sample(range(N_FACT), 4))
                 for _ in range(400)]
        self.assertLessEqual(max(draws), 7,
                             'no 4-row subset can separate more than 7 contrasts')
        self.assertEqual(statistics.mean(draws), 7.0,
                         'random 4-row draws should be exactly as degenerate')

        design = fake_design(coded, dummies)
        groups, _ = alias_groups(design, observed)
        pinned = {n for key, g in groups.items() if len(set(key)) == 1 for n in g}
        self.assertEqual(len([n for n in pinned if n.startswith('f')]), 4)

    def test_index_order_saturates_at_half_the_design(self):
        """The defect run_order actually fixes: index order stops improving.

        A contiguous prefix separates 31 of 63 contrasts at 8 rows and still only
        31 at 32 rows -- doubling the compute four times over buys nothing --
        because every column below the Kronecker split depends on i mod 32 alone.
        The chosen order reaches 61 at 8 rows and all 63 by 12.
        """
        full, coded, dummies = build_matrix()
        for k in (8, 12, 16, 24, 32):
            self.assertEqual(n_distinct_directions(full, list(range(k))), 31,
                             f'index-order prefix of {k} should saturate at 31')
        order = run_order(full, N_FACT, N_RUNS, seed=0)
        fact_order = [i for i in order if i < N_FACT]
        self.assertGreaterEqual(n_distinct_directions(full, fact_order[:8]), 61)
        for k in (12, 16, 24, 32):
            self.assertEqual(n_distinct_directions(full, fact_order[:k]), 63,
                             f'run_order prefix of {k} should separate everything')

    def test_kronecker_split_is_what_causes_it(self):
        """Rows i and i+32 are identical on every column below the split."""
        full, _, _ = build_matrix()
        H = _hadamard(N_FACT)
        self.assertIsNone(_prime_power(63), '63 is not a prime power: kron branch')
        self.assertTrue(_prime_power(31), '31 is: the 32-block is Paley I')
        self.assertFalse(all(H[i][j] == (-1) ** bin(i & j).count('1')
                             for i in range(N_FACT) for j in range(N_FACT)),
                         'this is NOT a natural-order Walsh-Hadamard matrix')
        for i in range(N_FACT // 2):
            self.assertEqual([H[i][j] for j in range(32)],
                             [H[i + 32][j] for j in range(32)])

    def test_power_of_two_shard_pins_columns_but_run_order_does_not(self):
        """The default shard on a SLURM array: i % n_tasks holds low bits fixed."""
        full, coded, dummies = build_matrix()
        order = design_run_order(fake_design(coded, dummies))
        # n_tasks 2 and 4 are already fine under i % n_tasks (63 and 59 of 63).
        # 8 is where the modulus lines up with the design and collapses every
        # worker to 15 of 63; run_order lifts the same 8 rows to 47 or better.
        for w in range(8):
            naive = [i for i in range(N_FACT) if i % 8 == w]
            self.assertEqual(n_distinct_directions(full, naive), 15,
                             f'i%8=={w} should collapse to 15')
            mine = [i for i in parse_runs(None, N_RUNS, w, 8, order=order)
                    if i < N_FACT]
            self.assertGreaterEqual(n_distinct_directions(full, mine), 47,
                                    f'sharded run_order is no better at w={w}')
        # At 16 tasks a worker holds ~4 factorial rows, which cap at 7 separable
        # contrasts no matter how they are chosen -- ordering cannot rescue a
        # share that small, so the requirement here is only that it not regress.
        for w in range(16):
            naive = n_distinct_directions(full, [i for i in range(N_FACT) if i % 16 == w])
            mine = n_distinct_directions(
                full, [i for i in parse_runs(None, N_RUNS, w, 16, order=order) if i < N_FACT])
            self.assertGreaterEqual(mine, naive, f'run_order regressed at n_tasks=16, w={w}')
        # and it must not make the already-fine shards worse
        for n_tasks in (2, 4):
            for w in range(n_tasks):
                mine = [i for i in parse_runs(None, N_RUNS, w, n_tasks, order=order)
                        if i < N_FACT]
                self.assertGreaterEqual(n_distinct_directions(full, mine), 59)

    def test_shards_partition_the_design(self):
        full, coded, dummies = build_matrix()
        order = design_run_order(fake_design(coded, dummies))
        for n_tasks in (1, 3, 4, 7, 8):
            got = []
            for w in range(n_tasks):
                got += parse_runs(None, N_RUNS, w, n_tasks, order=order)
            self.assertEqual(sorted(got), list(range(N_RUNS)),
                             f'shards do not partition the design at n_tasks={n_tasks}')

    def test_explicit_run_keeps_exactly_the_rows_named(self):
        """--run is the user's choice; only the sequence may change."""
        full, coded, dummies = build_matrix()
        order = design_run_order(fake_design(coded, dummies))
        got = parse_runs('2,3,13,20', N_RUNS, 0, 1, order=order)
        self.assertEqual(sorted(got), [2, 3, 13, 20])
        rank = {r: k for k, r in enumerate(order)}
        self.assertEqual(got, sorted(got, key=lambda i: rank[i]))

    def test_run_order_beats_index_order_on_prefix_resolution(self):
        full, coded, dummies = build_matrix()
        order = run_order(full, N_FACT, N_RUNS, seed=0)
        chosen = prefix_resolution(full, [i for i in order if i < N_FACT], N_FACT)
        naive = prefix_resolution(full, list(range(N_FACT)), N_FACT)
        self.assertLess(chosen, naive)
        # index order leaves ~51% of contrasts unseparated on average over the
        # sampled prefixes; the chosen order leaves under 1%.
        self.assertGreater(naive[0], 0.5)
        self.assertLess(chosen[0], 0.02)

    def test_run_order_is_deterministic(self):
        """A screen must be reproducible across invocations and across workers."""
        full, coded, dummies = build_matrix()
        a = run_order(full, N_FACT, N_RUNS, seed=0)
        b = run_order(full, N_FACT, N_RUNS, seed=0)
        self.assertEqual(a, b)
        self.assertEqual(a, design_run_order(fake_design(coded, dummies)))

    def test_legacy_design_without_run_order_still_works(self):
        """Screens written before this key existed must not need rebuilding."""
        full, coded, dummies = build_matrix()
        legacy = fake_design(coded, dummies)
        self.assertNotIn('run_order', legacy)
        self.assertEqual(sorted(design_run_order(legacy)), list(range(N_RUNS)))


class TestAliasReporting(unittest.TestCase):
    """(b) -- unestimable and aliased must never be reported as small."""

    def test_complete_design_has_no_aliasing(self):
        """The critical no-op check: a finished screen is unaffected by the fix."""
        full, coded, dummies = build_matrix()
        design = fake_design(coded, dummies)
        groups, _ = alias_groups(design, list(range(N_FACT)))
        self.assertEqual(len(groups), N_FACT - 1,
                         'a complete design must give every contrast its own group')
        self.assertTrue(all(len(g) == 1 for g in groups.values()))
        pinned = {n for key, g in groups.items() if len(set(key)) == 1 for n in g}
        self.assertEqual(pinned, set(), 'nothing is unestimable on a complete design')

    def test_unestimable_is_never_reported_as_small(self):
        """box/degrees/scale/hsv_v had no low level -- they were not 'small'."""
        full, coded, dummies = build_matrix()
        design = fake_design(coded, dummies)
        observed = [0, 1, 34, 35]
        groups, direction_of = alias_groups(design, observed)
        pinned = {n for key, g in groups.items() if len(set(key)) == 1 for n in g}
        self.assertTrue(pinned, 'the observed subset does pin columns')
        for name in pinned:
            col = direction_of[name]
            self.assertEqual(len(set(col)), 1,
                             f'{name} reported pinned but varies over the rows run')

    def test_aliased_contrasts_are_not_attributable(self):
        """8 columns sharing one direction cannot be told apart by any arithmetic."""
        full, coded, dummies = build_matrix()
        design = fake_design(coded, dummies)
        groups, _ = alias_groups(design, [0, 1, 34, 35])
        multi = [g for g in groups.values() if len(g) > 1]
        self.assertTrue(multi, '4 rows must produce alias groups')
        self.assertTrue(any(len(g) > 1 and any(n.startswith('f') for n in g)
                            for g in multi),
                        'at least one FACTOR should be aliased on 4 rows')

    def test_four_rows_separate_only_eight_directions(self):
        """k rows span at most 2**(k-1) sign-normalised directions. Here: 8."""
        full, coded, dummies = build_matrix()
        design = fake_design(coded, dummies)
        groups, _ = alias_groups(design, [0, 1, 34, 35])
        self.assertEqual(len(groups), 8)
        self.assertLessEqual(len(groups), 2 ** (4 - 1))
        # 63 columns over 8 directions: every group is large, none is a singleton.
        self.assertTrue(all(len(g) > 1 for g in groups.values()),
                        'no contrast is attributable to one factor on 4 rows')

    def test_lenth_over_duplicates_fabricates_precision(self):
        """Why Lenth must see one representative per direction, not all columns.

        Feeding the same 7 values eight times over does not add information, but
        it multiplies m by 8 and df = m//3 with it, tightening ME on nothing.
        """
        distinct = [0.04073, 0.02214, 0.01957, 0.01938, 0.01489, 0.01463, 0.01121]
        honest = lenth(distinct)
        inflated = lenth(distinct * 8)
        self.assertLess(inflated['ME'], honest['ME'],
                        'duplicated contrasts should have tightened ME (the bug)')
        self.assertGreater(inflated['df'], honest['df'])
        self.assertEqual(honest['m'], len(distinct))


if __name__ == '__main__':
    unittest.main(verbosity=2)
