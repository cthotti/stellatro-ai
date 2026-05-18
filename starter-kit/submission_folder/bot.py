from copy import deepcopy
from itertools import combinations
from typing import Any, List, Optional, Tuple
from collections import Counter

from stellatro_common import GameState, PlayerTurn
from stellatro_game import Card, Suit, Rank, evaluate_hand, PLAYER_CARDS
from stellatro_game.jokers import ALL_JOKER_CLASSES, RegularJoker

_JOKER_NAME_TO_CLASS = {cls.name: cls for cls in ALL_JOKER_CLASSES}

# ── constants ─────────────────────────────────────────────────────────────────

# Approach 1: adaptive pool-quality threshold
# base = 3000 - (gen_rank + con_rank) * 100
# Pips(10)+Starcorn(10) → 3000-2000 = 1000  (commit easily, elite combo)
# BinaryStar(4)+Snowball(4) → 3000-800 = 2200 (need strong hand fit)
THRESHOLD_BASE      = 3000
THRESHOLD_RANK_COST = 100

# Approach 2: adaptive deny threshold per pick number
# pick 1: 3.5 (conservative, focus on our pipeline)
# pick 3: 2.5 (balanced)
# pick 5: 1.5 (aggressive, last chance to block)
DENY_THRESHOLD_START = 3.5   # pick 1
DENY_THRESHOLD_STEP  = 0.5   # decrease per pick

# Approach 4: opponent-relative floor
# stella is only worth committing to if it beats opponent's best greedy score
OPP_RELATIVE_FACTOR  = 0.8   # our stella must beat 80% of opponent's best score

GENERATOR_RANK = {
    "Pips":            10,
    "Star Fish":        8,
    "Fallen Star":      7,
    "Thrice Twice":     6,
    "Starjack":         5,
    "Report Card":      5,
    "Binary Star":      4,
    "Wish Upon a Star": 3,
}

CONSUMER_RANK = {
    "Starcorn":     10,
    "Supernova":     8,
    "Galaxy":        7,
    "Constellation": 6,
    "Stargazing":    6,
    "Boiling Point": 5,
    "Snowball":      4,
    "Popcorn":       1,
}

AVOID_IN_STELLA_BUILD = {"Popcorn"}

_DENY_JOKER_VALUE = {
    "The Duo":          (2000, lambda h: 1 if _rank_max_count(h) >= 2 else 0),
    "The Trio":         (3000, lambda h: 1 if _rank_max_count(h) >= 3 else 0),
    "The Tribe":        (3000, lambda h: 1 if _suit_max_count(h) >= 5 else 0),
    "The Order":        (3000, lambda h: 1 if _straight_run(h) >= 5 else 0),
    "Flower Pot":       (2500, lambda h: 1 if _has_all_suits(h) else 0),
    "PhotoGraph Joker": (1500, lambda h: sum(1 for c in h if c.rank >= 11)),
    "Sun God":          (1200, lambda h: sum(1 for c in h if any(
                            str(s) == 'heart' or 'HEART' in str(s) for s in c.suits))),
    "Starcorn":         (1500, lambda h: 1),
    "Galaxy":           (1000, lambda h: 1),
    "Supernova":        (1000, lambda h: 1),
    "Pips":             (1500, lambda h: 1),
    "Star Fish":        (1000, lambda h: 1 if _rank_max_count(h) >= 2 else 0),
}


# ── hand stat helpers ─────────────────────────────────────────────────────────

def _rank_max_count(cards: List[Card]) -> int:
    if not cards:
        return 0
    return max(Counter(c.rank for c in cards).values())

def _suit_max_count(cards: List[Card]) -> int:
    if not cards:
        return 0
    counts: Counter = Counter()
    for c in cards:
        for s in c.suits:
            counts[s] += 1
    return max(counts.values())

def _has_all_suits(cards: List[Card]) -> bool:
    suits = set()
    for c in cards:
        suits.update(str(s) for s in c.suits)
    return len(suits) >= 4

def _straight_run(cards: List[Card]) -> int:
    ranks = sorted(set(c.rank for c in cards))
    best = cur = 1
    for i in range(1, len(ranks)):
        if ranks[i] == ranks[i-1] + 1:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
    return best


# ── conversion helpers ────────────────────────────────────────────────────────

def _to_cards(card_models) -> List[Card]:
    cards = []
    for c in card_models:
        card = Card(c.rank, Suit(c.suits[0]))
        for s in c.suits[1:]:
            card.add_suit(Suit(s))
        card.scored = c.scored
        card.num_triggers = c.num_triggers
        cards.append(card)
    return cards

def _to_jokers(joker_models):
    return [_JOKER_NAME_TO_CLASS.get(j.name, RegularJoker)() for j in joker_models]

def _joker_from_name(name: str):
    return _JOKER_NAME_TO_CLASS.get(name, RegularJoker)()


# ── hand scoring ──────────────────────────────────────────────────────────────

def _best_hand(cards: List[Card], jokers) -> Tuple[int, List[int]]:
    best_score = -1
    best_indices = list(range(5))
    n = min(PLAYER_CARDS, len(cards))
    for combo in combinations(range(n), 5):
        try:
            score = evaluate_hand(
                [deepcopy(cards[i]) for i in combo],
                deepcopy(jokers),
            )
        except Exception:
            continue
        if score > best_score:
            best_score = score
            best_indices = list(combo)
    return best_score, best_indices


# ── stella viability ──────────────────────────────────────────────────────────

def _simulate_stella_pipeline(cards, generator_name, consumer_name) -> int:
    jokers = [_joker_from_name(generator_name), _joker_from_name(consumer_name)]
    score, _ = _best_hand(cards, jokers)
    return score


# ── pool analysis ─────────────────────────────────────────────────────────────

def _find_best_generator(pool_names):
    best, best_rank = None, -1
    for name in pool_names:
        r = GENERATOR_RANK.get(name, 0)
        if r > best_rank:
            best_rank, best = r, name
    return (best, best_rank) if best and best_rank > 0 else None

def _find_best_consumer(pool_names):
    best, best_rank = None, -1
    for name in pool_names:
        r = CONSUMER_RANK.get(name, 0)
        if r > best_rank and r > 1:
            best_rank, best = r, name
    return (best, best_rank) if best and best_rank > 0 else None


# ── approach 1: adaptive pool-quality threshold ───────────────────────────────

def _adaptive_stella_threshold(gen_rank: int, con_rank: int) -> int:
    """
    Better generator+consumer pair → lower threshold → commit more easily.
    Pips(10)+Starcorn(10) → 1000  (elite combo, commit on almost any hand)
    BinaryStar(4)+Snowball(4) → 2200 (weak combo, need strong hand fit)
    """
    return max(500, THRESHOLD_BASE - (gen_rank + con_rank) * THRESHOLD_RANK_COST)


# ── approach 2: adaptive deny threshold per pick ─────────────────────────────

def _adaptive_deny_threshold(pick_number: int) -> float:
    """
    pick 1: 3.5 — conservative, we're building our own pipeline
    pick 3: 2.5 — balanced, start thinking about blocking
    pick 5: 1.5 — aggressive, last chance to deny opponent
    """
    return max(1.0, DENY_THRESHOLD_START - pick_number * DENY_THRESHOLD_STEP)


# ── approach 4: opponent-relative floor ──────────────────────────────────────

def _opponent_best_greedy_score(opp_hand: List[Card], pool_names: List[str]) -> int:
    """
    Fast estimate: what's the best score the opponent could get from
    the single best joker in the pool on their hand?
    Only runs once at archetype decision time.
    Costs one _best_hand call per pool joker — same as our greedy scan.
    """
    best_score = 0
    for name in pool_names:
        candidate = _joker_from_name(name)
        score, _ = _best_hand(opp_hand, [candidate])
        if score > best_score:
            best_score = score
    return best_score


# ── greedy pick ───────────────────────────────────────────────────────────────

def _greedy_pick_index(state, my_hand, my_jokers, exclude_names=None) -> int:
    exclude_names = exclude_names or set()
    best_score, best_idx = -1, 0
    for i, jm in enumerate(state.joker_pool):
        if jm.name in exclude_names:
            continue
        candidate = _JOKER_NAME_TO_CLASS.get(jm.name, RegularJoker)()
        score, _ = _best_hand(my_hand, my_jokers + [candidate])
        if score > best_score:
            best_score, best_idx = score, i
    return best_idx


# ── deny pick with adaptive threshold ────────────────────────────────────────

def _deny_pick_index(state, my_hand, my_jokers, my_baseline,
                     deny_threshold: float) -> Optional[int]:
    """
    Uses adaptive deny_threshold instead of fixed constant.
    Lower threshold = more aggressive denial.
    """
    is_p1 = state.current_turn == PlayerTurn.PLAYER1
    opp_hand = _to_cards(state.player2_hand if is_p1 else state.player1_hand)

    best_deny_score = 0
    best_deny_idx   = None

    for i, jm in enumerate(state.joker_pool):
        entry = _DENY_JOKER_VALUE.get(jm.name)
        if entry is None:
            continue
        value_per_match, count_fn = entry
        opp_match = count_fn(opp_hand)
        opp_heuristic = value_per_match * opp_match
        if opp_heuristic == 0:
            continue

        candidate = _JOKER_NAME_TO_CLASS.get(jm.name, RegularJoker)()
        my_with, _ = _best_hand(my_hand, my_jokers + [candidate])
        my_gain = max(1, my_with - my_baseline)

        ratio = opp_heuristic / my_gain
        if ratio > deny_threshold and opp_heuristic > best_deny_score:
            best_deny_score = opp_heuristic
            best_deny_idx   = i

    return best_deny_idx


# ── the bot ───────────────────────────────────────────────────────────────────

class StellaPipelineBot:
    """
    Three adaptive improvements over the baseline 8/10 bot:

    1. Adaptive pool-quality threshold (Approach 1):
       Better gen+consumer pair → lower threshold to commit.
       Pips+Starcorn commits at 1000, BinaryStar+Snowball needs 2200.

    2. Adaptive deny threshold per pick (Approach 2):
       Pick 1: threshold 3.5 (conservative, build our pipeline)
       Pick 5: threshold 1.5 (aggressive, last chance to deny)

    3. Opponent-relative floor (Approach 4):
       Only commit to stella if it beats 80% of what opponent can score.
       Prevents committing to stella when opponent has a better plan.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.archetype: Optional[str] = None
        self.target_generator: Optional[str] = None
        self.target_consumer:  Optional[str] = None
        self.drafted_names: List[str] = []
        # computed once at game start, reused each pick
        self.stella_threshold: int = 1500

    def _my_hand_and_jokers(self, state):
        is_p1 = state.current_turn == PlayerTurn.PLAYER1
        hand   = _to_cards(state.player1_hand   if is_p1 else state.player2_hand)
        jokers = _to_jokers(state.player1_jokers if is_p1 else state.player2_jokers)
        return hand, jokers

    def _decide_archetype(self, state, my_hand) -> str:
        """
        Approach 1: compute adaptive threshold from pool quality.
        Approach 4: compute opponent-relative floor.
        Final threshold = max(pool_quality_threshold, opponent_floor).
        """
        pool_names = [j.name for j in state.joker_pool]
        self.target_generator = None
        self.target_consumer  = None

        gen = _find_best_generator(pool_names)
        con = _find_best_consumer(pool_names)

        if gen and con:
            # Approach 1: pool-quality adaptive threshold
            quality_threshold = _adaptive_stella_threshold(gen[1], con[1])

            # Approach 4: opponent-relative floor
            is_p1    = state.current_turn == PlayerTurn.PLAYER1
            opp_hand = _to_cards(state.player2_hand if is_p1 else state.player1_hand)
            opp_best = _opponent_best_greedy_score(opp_hand, pool_names)
            opp_floor = int(opp_best * OPP_RELATIVE_FACTOR)

            # final threshold: must beat BOTH quality threshold AND opponent floor
            self.stella_threshold = max(quality_threshold, opp_floor)

            simulated = _simulate_stella_pipeline(my_hand, gen[0], con[0])
            if simulated >= self.stella_threshold:
                self.target_generator = gen[0]
                self.target_consumer  = con[0]
                return "stella"

        return "greedy"

    def pick_joker(self, state: GameState) -> int:
        pool = state.joker_pool
        if not pool:
            return 0

        my_hand, my_jokers = self._my_hand_and_jokers(state)

        if self.archetype is None:
            self.archetype = self._decide_archetype(state, my_hand)

        pool_names   = [j.name for j in pool]
        my_baseline, _ = _best_hand(my_hand, my_jokers)

        # Approach 2: adaptive deny threshold based on pick number
        pick_number   = len(self.drafted_names)
        deny_threshold = _adaptive_deny_threshold(pick_number)

        # ── STELLA MODE ───────────────────────────────────────────────────────
        if self.archetype == "stella":

            # 1. draft generator
            if (self.target_generator
                    and self.target_generator in pool_names
                    and self.target_generator not in self.drafted_names):
                idx = pool_names.index(self.target_generator)
                self.drafted_names.append(self.target_generator)
                return idx

            # 2. draft consumer
            if (self.target_consumer
                    and self.target_consumer in pool_names
                    and self.target_consumer not in self.drafted_names):
                idx = pool_names.index(self.target_consumer)
                self.drafted_names.append(self.target_consumer)
                return idx

            # 3-5. adaptive deny then greedy fill
            deny_idx = _deny_pick_index(
                state, my_hand, my_jokers, my_baseline, deny_threshold
            )
            if deny_idx is not None:
                self.drafted_names.append(pool[deny_idx].name)
                return deny_idx

            idx = _greedy_pick_index(state, my_hand, my_jokers, AVOID_IN_STELLA_BUILD)
            self.drafted_names.append(pool[idx].name)
            return idx

        # ── GREEDY MODE ───────────────────────────────────────────────────────
        deny_idx = _deny_pick_index(
            state, my_hand, my_jokers, my_baseline, deny_threshold
        )
        if deny_idx is not None:
            self.drafted_names.append(pool[deny_idx].name)
            return deny_idx

        idx = _greedy_pick_index(state, my_hand, my_jokers)
        self.drafted_names.append(pool[idx].name)
        return idx

    def pick_hand(self, state: GameState) -> list[int]:
        hand, jokers = self._my_hand_and_jokers(state)
        _, best_indices = _best_hand(hand, jokers)
        return best_indices


Bot = StellaPipelineBot