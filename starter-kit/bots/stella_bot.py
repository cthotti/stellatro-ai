from copy import deepcopy
from itertools import combinations
from typing import Any, List, Optional, Tuple
from collections import Counter

from stellatro_common import GameState, PlayerTurn
from stellatro_game import Card, Suit, Rank, evaluate_hand, PLAYER_CARDS
from stellatro_game.jokers import ALL_JOKER_CLASSES, RegularJoker

_JOKER_NAME_TO_CLASS = {cls.name: cls for cls in ALL_JOKER_CLASSES}

# ── constants ─────────────────────────────────────────────────────────────────

THRESHOLD_BASE       = 3000
THRESHOLD_RANK_COST  = 100
DENY_THRESHOLD_START = 3.5
DENY_THRESHOLD_STEP  = 0.5
OPP_RELATIVE_FACTOR  = 0.8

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


# ── adaptive helpers ──────────────────────────────────────────────────────────

def _adaptive_stella_threshold(gen_rank: int, con_rank: int) -> int:
    return max(500, THRESHOLD_BASE - (gen_rank + con_rank) * THRESHOLD_RANK_COST)

def _adaptive_deny_threshold(pick_number: int) -> float:
    return max(1.0, DENY_THRESHOLD_START - pick_number * DENY_THRESHOLD_STEP)

def _opponent_best_greedy_score(opp_hand: List[Card], pool_names: List[str]) -> int:
    best_score = 0
    for name in pool_names:
        candidate = _joker_from_name(name)
        score, _ = _best_hand(opp_hand, [candidate])
        if score > best_score:
            best_score = score
    return best_score


# ── Strategy C: pair-based greedy selection ───────────────────────────────────

def _find_best_joker_pair(
    my_hand: List[Card],
    pool_names: List[str],
    exclude_names: set = None,
) -> Tuple[Optional[str], Optional[str], int]:
    """
    Find the pair of jokers from the pool that scores highest together
    on our hand. Returns (joker1_name, joker2_name, score).

    This replaces single-joker greedy for pick 1 in greedy mode.
    Cost: C(pool_size, 2) × 252 evaluate_hand calls
    For pool_size=10: 45 × 252 = ~11,340 calls — fast enough (<50ms).

    Why this fixes seed 102/104:
    - Single greedy picks Flower Pot (good alone) → dead on our hand
    - Pair search finds Study Group + Bit Byte score well TOGETHER
      on our specific rank/suit distribution
    """
    exclude_names = exclude_names or set()
    available = [n for n in pool_names if n not in exclude_names]

    best_score = -1
    best_pair  = (None, None)

    for n1, n2 in combinations(available, 2):
        j1 = _joker_from_name(n1)
        j2 = _joker_from_name(n2)
        score, _ = _best_hand(my_hand, [j1, j2])
        if score > best_score:
            best_score = score
            best_pair  = (n1, n2)

    return best_pair[0], best_pair[1], best_score


# ── standard greedy and deny picks ───────────────────────────────────────────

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

def _deny_pick_index(state, my_hand, my_jokers, my_baseline,
                     deny_threshold: float) -> Optional[int]:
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
    Adaptive archetype bot with four improvements:

    1. Adaptive pool-quality stella threshold
    2. Adaptive deny threshold per pick (conservative early, aggressive late)
    3. Opponent-relative stella floor
    4. Strategy C: pair-based greedy selection
       - On pick 1 in greedy mode: find the best PAIR of jokers together
       - Commit to both jokers in that pair (picks 1+2)
       - Fill picks 3-5 with standard greedy + deny
       - Fixes the "good alone, dead together" problem in seeds 102/104
    """

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.archetype: Optional[str] = None
        self.target_generator:  Optional[str] = None
        self.target_consumer:   Optional[str] = None
        # Strategy C: committed pair for greedy mode
        self.target_pair_1:     Optional[str] = None
        self.target_pair_2:     Optional[str] = None
        self.drafted_names: List[str] = []
        self.stella_threshold: int = 1500

    def _my_hand_and_jokers(self, state):
        is_p1 = state.current_turn == PlayerTurn.PLAYER1
        hand   = _to_cards(state.player1_hand   if is_p1 else state.player2_hand)
        jokers = _to_jokers(state.player1_jokers if is_p1 else state.player2_jokers)
        return hand, jokers

    def _decide_archetype(self, state, my_hand) -> str:
        pool_names = [j.name for j in state.joker_pool]
        self.target_generator = None
        self.target_consumer  = None
        self.target_pair_1    = None
        self.target_pair_2    = None

        gen = _find_best_generator(pool_names)
        con = _find_best_consumer(pool_names)

        if gen and con:
            quality_threshold = _adaptive_stella_threshold(gen[1], con[1])
            is_p1    = state.current_turn == PlayerTurn.PLAYER1
            opp_hand = _to_cards(state.player2_hand if is_p1 else state.player1_hand)
            opp_best = _opponent_best_greedy_score(opp_hand, pool_names)
            opp_floor = int(opp_best * OPP_RELATIVE_FACTOR)
            self.stella_threshold = max(quality_threshold, opp_floor)

            simulated = _simulate_stella_pipeline(my_hand, gen[0], con[0])
            if simulated >= self.stella_threshold:
                self.target_generator = gen[0]
                self.target_consumer  = con[0]
                return "stella"

        # Strategy C: find best joker pair for greedy mode
        p1, p2, pair_score = _find_best_joker_pair(my_hand, pool_names)
        if p1 and p2:
            self.target_pair_1 = p1
            self.target_pair_2 = p2

        return "greedy"

    def pick_joker(self, state: GameState) -> int:
        pool = state.joker_pool
        if not pool:
            return 0

        my_hand, my_jokers = self._my_hand_and_jokers(state)

        if self.archetype is None:
            self.archetype = self._decide_archetype(state, my_hand)
            pool_names_debug = [j.name for j in pool]
            print(f"\n=== GAME START DEBUG ===")
            print(f"POOL: {pool_names_debug}")
            print(f"MY HAND RANKS: {[c.rank for c in my_hand]}")
            print(f"ARCHETYPE: {self.archetype}")
            print(f"STELLA THRESHOLD: {self.stella_threshold}")
            if self.archetype == 'stella':
                print(f"STELLA PAIR: {self.target_generator} + {self.target_consumer}")
            else:
                print(f"GREEDY PAIR: {self.target_pair_1} + {self.target_pair_2}")
                if self.target_pair_1 and self.target_pair_2:
                    j1 = _joker_from_name(self.target_pair_1)
                    j2 = _joker_from_name(self.target_pair_2)
                    pair_score, _ = _best_hand(my_hand, [j1, j2])
                    print(f"PAIR SIMULATED SCORE: {pair_score}")

        pool_names     = [j.name for j in pool]
        my_baseline, _ = _best_hand(my_hand, my_jokers)
        pick_number    = len(self.drafted_names)
        deny_threshold = _adaptive_deny_threshold(pick_number)

        # ── STELLA MODE ───────────────────────────────────────────────────────
        if self.archetype == "stella":

            if (self.target_generator
                    and self.target_generator in pool_names
                    and self.target_generator not in self.drafted_names):
                idx = pool_names.index(self.target_generator)
                self.drafted_names.append(self.target_generator)
                return idx

            if (self.target_consumer
                    and self.target_consumer in pool_names
                    and self.target_consumer not in self.drafted_names):
                idx = pool_names.index(self.target_consumer)
                self.drafted_names.append(self.target_consumer)
                return idx

            deny_idx = _deny_pick_index(
                state, my_hand, my_jokers, my_baseline, deny_threshold
            )
            if deny_idx is not None:
                self.drafted_names.append(pool[deny_idx].name)
                return deny_idx

            idx = _greedy_pick_index(state, my_hand, my_jokers, AVOID_IN_STELLA_BUILD)
            self.drafted_names.append(pool[idx].name)
            return idx

        # ── GREEDY MODE with Strategy C ───────────────────────────────────────

        # Pick 1: take first joker of committed pair
        if (self.target_pair_1
                and self.target_pair_1 in pool_names
                and self.target_pair_1 not in self.drafted_names):
            idx = pool_names.index(self.target_pair_1)
            self.drafted_names.append(self.target_pair_1)
            return idx

        # Pick 2: take second joker of committed pair
        if (self.target_pair_2
                and self.target_pair_2 in pool_names
                and self.target_pair_2 not in self.drafted_names):
            idx = pool_names.index(self.target_pair_2)
            self.drafted_names.append(self.target_pair_2)
            return idx

        # Picks 3-5: adaptive deny then greedy fill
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