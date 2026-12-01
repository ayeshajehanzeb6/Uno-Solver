[UNO solver.py](https://github.com/user-attachments/files/35698737/UNO.solver.py)

import random
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

COLORS = ("red", "yellow", "green", "blue")
WILDS = ("wild", "wild_draw_four")
SPECIAL = ("skip", "reverse", "draw_two")

ROLLOUTS_PER_MOVE = 40
MAX_ROLLOUT_TURNS = 200

CARD_PRIORITY = {
    "number": 1.0,
    "skip": 0.7,
    "reverse": 0.7,
    "draw_two": 0.7,
    "wild": 0.7,
    "wild_draw_four": 0.7
}

NORMAL_WEIGHTS = {
    "priority": 0.30,
    "color": 0.25,
    "blocking": 0.15,
    "inference": 0.10,
    "future": 0.20
}

DANGER_WEIGHTS = {
    "priority": 0.20,
    "color": 0.20,
    "blocking": 0.35,
    "inference": 0.10,
    "future": 0.15
}


@dataclass(frozen=True)
class Card:
    color: str
    kind: str
    value: int | None = None

    def __str__(self):
        if self.kind == "number":
            return f"{self.color.upper()} {self.value}"

        name = self.kind.upper().replace("_", " ")

        if self.color == "wild":
            return name

        return f"{self.color.upper()} {name}"


def create_deck():

    cards = []

    for color in COLORS:

        cards.append(Card(color, "number", 0))

        for value in range(1, 10):
            cards.extend(
                [Card(color, "number", value)] * 2
            )

        for kind in SPECIAL:
            cards.extend(
                [Card(color, kind)] * 2
            )

    for kind in WILDS:
        cards.extend(
            [Card("wild", kind)] * 4
        )

    assert len(cards) == 108

    return cards


# OPPONENT CARD INFERENCE

class OpponentTracker:

    def __init__(self, hand_sizes):

        self.hand_sizes = hand_sizes.copy()

        self.beliefs = {
            player: {
                color: self.initial_probability(n)
                for color in COLORS
            }
            for player, n in hand_sizes.items()
        }

    @staticmethod
    def initial_probability(n):

        return 1 - (1 - 25 / 108) ** max(n, 0)

    def clone(self):

        other = OpponentTracker(self.hand_sizes)

        other.beliefs = {
            player: probabilities.copy()
            for player, probabilities in self.beliefs.items()
        }

        return other

    def draw(self, player, count, forced_color=None):

        if player not in self.hand_sizes or count == 0:
            return

        # Forced drawing provides evidence that
        # the player lacked the active color.

        if forced_color in COLORS:
            self.beliefs[player][forced_color] = 0.0

        for color in COLORS:

            p = self.beliefs[player][color]

            self.beliefs[player][color] = (
                1 - (1 - p) * (1 - 25 / 108) ** count
            )

        self.hand_sizes[player] += count

    def play(self, player, card):

        if player not in self.hand_sizes:
            return

        old_size = self.hand_sizes[player]
        new_size = max(0, old_size - 1)

        self.hand_sizes[player] = new_size

        for color in COLORS:

            if new_size == 0:
                probability = 0.0

            elif card.color == color:
                probability = self.initial_probability(
                    new_size
                )

            else:
                probability = (
                    self.beliefs[player][color]
                    * new_size / max(old_size, 1)
                )

            self.beliefs[player][color] = probability


# UNO GAME CLASS

class Game:

    def __init__(self, seed=42, num_players=4):

        if not 2 <= num_players <= 10:
            raise ValueError(
                "Number of players must be 2-10"
            )

        self.rng = random.Random(seed)

        self.hands = [
            [] for _ in range(num_players)
        ]

        self.draw_pile = create_deck()
        self.rng.shuffle(self.draw_pile)

        # Deal seven cards per player.
        for _ in range(7):
            for hand in self.hands:
                hand.append(self.draw_pile.pop())

        # Start with a numbered card.
        while True:

            first = self.draw_pile.pop()

            if first.kind == "number":
                break

            self.draw_pile.insert(0, first)

        self.discard = [first]
        self.active_color = first.color

        self.direction = 1
        self.current = 0
        self.turns = 0

        self.tracker = OpponentTracker({
            player: 7
            for player in range(1, num_players)
        })

    # COPY GAME STATE

    def clone(self, seed):

        copy = Game.__new__(Game)

        copy.rng = random.Random(seed)

        copy.hands = [
            hand.copy() for hand in self.hands
        ]

        copy.draw_pile = self.draw_pile.copy()
        copy.discard = self.discard.copy()

        copy.active_color = self.active_color
        copy.direction = self.direction
        copy.current = self.current
        copy.turns = self.turns

        copy.tracker = self.tracker.clone()

        return copy

    # SAMPLE HIDDEN OPPONENT HANDS

    def sample_hidden_state(self, seed):

        sample = self.clone(seed)

        # Only subtract information known to AI:
        # its own cards and public discard pile.
        #
        # Actual opponent card identities are
        # NEVER used here.

        unknown = list(
            (
                Counter(create_deck())
                - Counter(self.hands[0])
                - Counter(self.discard)
            ).elements()
        )

        sample.rng.shuffle(unknown)

        sample.hands[0] = self.hands[0].copy()

        for player in range(1, len(self.hands)):

            # Opponent HAND SIZE is public.
            n = len(self.hands[player])

            sample.hands[player] = [
                unknown.pop() for _ in range(n)
            ]

        sample.draw_pile = unknown

        assert (
            sum(len(h) for h in sample.hands)
            + len(sample.draw_pile)
            + len(sample.discard)
        ) == 108

        return sample

    # LEGAL MOVES

    def legal_indices(self, player):

        hand = self.hands[player]
        top = self.discard[-1]

        legal = []

        for index, card in enumerate(hand):

            if card.kind == "wild":
                valid = True

            elif card.kind == "wild_draw_four":

                valid = not any(
                    c.color == self.active_color
                    for c in hand
                )

            else:

                valid = (
                    card.color == self.active_color
                    or (
                        card.kind == "number"
                        and top.kind == "number"
                        and card.value == top.value
                    )
                    or (
                        card.kind != "number"
                        and card.kind == top.kind
                    )
                )

            if valid:
                legal.append(index)

        return legal

    # NEXT PLAYER AFTER A MOVE
    
    def next_actor(self, card, player):

        direction = (
            -self.direction
            if card.kind == "reverse"
            else self.direction
        )

        step = (
            2 if card.kind in (
                "skip", "draw_two", "wild_draw_four"
            )
            else 1
        )

        if (
            card.kind == "reverse"
            and len(self.hands) == 2
        ):
            step = 2

        return (
            player + direction * step
        ) % len(self.hands)

    # DRAW ONE CARD

    def draw_one(self, player):

        if (
            not self.draw_pile
            and len(self.discard) > 1
        ):

            self.draw_pile = self.discard[:-1]

            self.discard = [self.discard[-1]]

            self.rng.shuffle(self.draw_pile)

        if not self.draw_pile:
            return None

        card = self.draw_pile.pop()

        self.hands[player].append(card)

        return card

    # PLAY A CARD

    def play(self, player, index, chosen_color):

        if index not in self.legal_indices(player):
            raise ValueError("Illegal move")

        card = self.hands[player][index]

        if (
            card.kind in WILDS
            and chosen_color not in COLORS
        ):
            raise ValueError(
                "Wild requires a declared color"
            )

        card = self.hands[player].pop(index)

        next_player = self.next_actor(
            card, player
        )

        self.discard.append(card)

        self.active_color = (
            chosen_color
            if card.kind in WILDS
            else card.color
        )

        self.tracker.play(player, card)

        if card.kind == "reverse":
            self.direction *= -1

        # Apply Draw Two / Wild Draw Four.
        drawn = 0

        if card.kind in (
            "draw_two", "wild_draw_four"
        ):

            target = (
                player + self.direction
            ) % len(self.hands)

            amount = (
                2 if card.kind == "draw_two"
                else 4
            )

            for _ in range(amount):

                if self.draw_one(target) is not None:
                    drawn += 1

            self.tracker.draw(target, drawn)

        self.current = next_player

        winner = (
            player if not self.hands[player]
            else None
        )

        return card, drawn, winner

    # EXECUTE ONE TURN

    def turn(self, ai_policy, verbose=False):

        player = self.current
        self.turns += 1

        legal = self.legal_indices(player)

        # Forced draw when no legal cards.
        if not legal:

            previous_color = self.active_color

            drawn = self.draw_one(player)

            if drawn is None:

                self.current = (
                    player + self.direction
                ) % len(self.hands)

                return None

            self.tracker.draw(
                player,
                1,
                forced_color=previous_color
            )

            if verbose:

                shown = (
                    str(drawn)
                    if player == 0
                    else "hidden"
                )

                print("  Forced draw:", shown)

            # Only the newly drawn card
            # can be played immediately.
            legal = self.legal_indices(player)

            new_index = (
                len(self.hands[player]) - 1
            )

            if new_index not in legal:

                self.current = (
                    player + self.direction
                ) % len(self.hands)

                return None

            legal = [new_index]

        # AI decision
        if player == 0:

            index, color = ai_policy(
                self, legal
            )

        # Random opponent decision
        else:

            index = self.rng.choice(legal)

            card = self.hands[player][index]

            color = (
                self.rng.choice(COLORS)
                if card.kind in WILDS
                else card.color
            )

        card, drawn, winner = self.play(
            player, index, color
        )

        if verbose:

            name = (
                "AI" if player == 0
                else f"Random {player}"
            )

            print(
                f"  {name} plays {card} "
                f"(active: {self.active_color})"
            )

            if drawn:

                target = (
                    player + self.direction
                ) % len(self.hands)

                name = (
                    "AI" if target == 0
                    else f"Random {target}"
                )

                print(
                    f"  {name} draws {drawn} "
                    f"and skips"
                )

        return winner


# MONTE CARLO UNO SOLVER

class UNOSolver:

    def __init__(
        self,
        rollouts=ROLLOUTS_PER_MOVE,
        seed=2026
    ):

        self.rollouts = rollouts
        self.rng = random.Random(seed)

    # H1: CARD PRIORITY

    @staticmethod
    def priority(card):
        return CARD_PRIORITY[card.kind]

    # H2: COLOR CONCENTRATION

    @staticmethod
    def concentration(
        hand, index, declared_color
    ):

        counts = Counter(
            card.color
            for j, card in enumerate(hand)
            if j != index and card.color in COLORS
        )

        total = sum(counts.values())

        if total == 0:
            return 1.0

        return (
            0.30 * max(counts.values()) / total
            + 0.70 * counts[declared_color] / total
        )

    # H5: SEQUENCE-BASED FUTURE PLAYABILITY

    @staticmethod
    def future_score(
        hand, index, declared_color,
        max_depth=5
    ):

        top = hand[index]

        remaining = tuple(
            card
            for i, card in enumerate(hand)
            if i != index
        )

        if not remaining:
            return 1.0

        depth = min(
            len(remaining), max_depth
        )

        @lru_cache(maxsize=None)
        def search(
            mask, top_kind, top_value,
            active_color, remaining_depth
        ):

            if mask == 0 or remaining_depth == 0:
                return 0

            best = 0

            for j, card in enumerate(remaining):

                if not (mask & (1 << j)):
                    continue

                if card.kind == "wild":
                    legal = True

                elif card.kind == "wild_draw_four":

                    legal = not any(
                        k != j
                        and (mask & (1 << k))
                        and other.color == active_color
                        for k, other in enumerate(remaining)
                    )

                else:

                    legal = (
                        card.color == active_color
                        or (
                            card.kind == "number"
                            and top_kind == "number"
                            and card.value == top_value
                        )
                        or (
                            card.kind != "number"
                            and card.kind == top_kind
                        )
                    )

                if not legal:
                    continue

                next_mask = mask & ~(1 << j)

                possible_colors = (
                    COLORS
                    if card.kind in WILDS
                    else (card.color,)
                )

                for color in possible_colors:

                    length = 1 + search(
                        next_mask,
                        card.kind,
                        card.value,
                        color,
                        remaining_depth - 1
                    )

                    best = max(best, length)

                if best >= remaining_depth:
                    break

            return best

        full_mask = (
            (1 << len(remaining)) - 1
        )

        longest = search(
            full_mask,
            top.kind,
            top.value,
            declared_color,
            depth
        )

        return longest / depth

    # COMBINE THE FIVE HEURISTICS

    def heuristic_scores(self, game, legal):

        player = game.current
        hand = game.hands[player]

        original_next = (
            player + game.direction
        ) % len(game.hands)

        evaluations = []

        for index in legal:

            card = hand[index]

            possible_colors = (
                COLORS
                if card.kind in WILDS
                else (card.color,)
            )

            for color in possible_colors:

                next_player = game.next_actor(
                    card, player
                )

                danger = (
                    len(game.hands[original_next]) <= 2
                    or (
                        next_player != player
                        and len(game.hands[next_player]) <= 2
                    )
                )

                weights = (
                    DANGER_WEIGHTS
                    if danger
                    else NORMAL_WEIGHTS
                )

                # H1
                priority = self.priority(card)

                # H2
                concentration = self.concentration(
                    hand, index, color
                )

                # H3: Opponent blocking
                target_size = len(
                    game.hands[original_next]
                )

                threat = (
                    1 / target_size
                    if target_size > 0
                    else 0
                )

                if card.kind in (
                    "draw_two", "wild_draw_four"
                ):
                    blocking = threat

                elif card.kind == "skip":
                    blocking = 0.9 * threat

                elif card.kind == "reverse":

                    factor = (
                        0.9 if len(game.hands) == 2
                        else 0.6
                    )

                    blocking = factor * threat

                else:
                    blocking = 0.0

                # H4: Opponent inference and
                # immediate-loss risk.
                if (
                    next_player != player
                    and next_player in game.tracker.beliefs
                ):

                    p_color = game.tracker.beliefs[
                        next_player
                    ][color]

                    inference = 1 - p_color

                    immediate_risk = (
                        p_color
                        + (1 - p_color) * 0.20
                    )

                    risk = (
                        0.85 * immediate_risk
                        if len(game.hands[next_player]) == 1
                        else 0.0
                    )

                else:
                    inference = 0.5
                    risk = 0.0

                # H5
                future = self.future_score(
                    hand, index, color
                )

                score = (
                    weights["priority"] * priority
                    + weights["color"] * concentration
                    + weights["blocking"] * blocking
                    + weights["inference"] * inference
                    + weights["future"] * future
                    - risk
                )

                evaluations.append(
                    (score, index, color)
                )

        return evaluations

    # HEURISTIC POLICY FOR SIMULATIONS

    def heuristic_choice(self, game, legal):

        evaluations = self.heuristic_scores(
            game, legal
        )

        best_score = max(
            evaluation[0]
            for evaluation in evaluations
        )

        best = [
            evaluation
            for evaluation in evaluations
            if abs(evaluation[0] - best_score) < 1e-10
        ]

        _, index, color = game.rng.choice(best)

        return index, color

    # SIMULATE A GAME TO COMPLETION

    def rollout(self, simulation):

        for _ in range(MAX_ROLLOUT_TURNS):

            winner = simulation.turn(
                self.heuristic_choice
            )

            if winner is not None:

                return (
                    1.0 if winner == 0
                    else 0.0
                )

        # Partial reward if simulation hits
        # the rollout turn limit.
        sizes = [
            len(hand)
            for hand in simulation.hands
        ]

        return (
            0.25
            * (
                1 - sizes[0] / max(1, sum(sizes))
            )
        )

    # MONTE CARLO DECISION FUNCTION

    def monte_carlo_choice(
        self, game, legal, verbose=True
    ):

        evaluations = self.heuristic_scores(
            game, legal
        )

        # Candidate actions include
        # the declared color for Wild cards.
        actions = [
            (index, color)
            for _, index, color in evaluations
        ]

        heuristic_values = {
            (index, color): score
            for score, index, color in evaluations
        }

        if len(actions) == 1:
            return actions[0]

        results = {
            action: 0.0
            for action in actions
        }

        # MONTE CARLO SAMPLING

        for _ in range(self.rollouts):

            hidden_seed = self.rng.randrange(
                2**32
            )

            # Generate hypothetical opponent
            # hands and remaining draw pile.
            base = game.sample_hidden_state(
                hidden_seed
            )

            continuation_seed = self.rng.randrange(
                2**32
            )

            # Evaluate every candidate using
            # the same sampled hidden state.
            for action in actions:

                simulation = base.clone(
                    continuation_seed
                )

                index, color = action

                _, _, winner = simulation.play(
                    0, index, color
                )

                if winner == 0:
                    reward = 1.0

                elif winner is not None:
                    reward = 0.0

                else:
                    reward = self.rollout(
                        simulation
                    )

                results[action] += reward

        # SELECT HIGHEST EXPECTED WIN RATE

        ranked = sorted(
            actions,
            key=lambda action: (
                results[action] / self.rollouts,
                heuristic_values[action]
            ),
            reverse=True
        )

        if verbose:

            print(
                "  Monte Carlo candidate evaluations:"
            )

            for action in ranked:

                card = game.hands[0][action[0]]

                estimated_win_rate = (
                    results[action] / self.rollouts
                )

                heuristic = heuristic_values[
                    action
                ]

                print(
                    f"    {str(card):19s} "
                    f"-> {action[1]:6s} | "
                    f"Estimated win rate: "
                    f"{estimated_win_rate:.1%} | "
                    f"Heuristic: {heuristic:.3f}"
                )

        return ranked[0]


# RUN COMPLETE UNO GAME

def main():

    game = Game(
        seed=42,
        num_players=4
    )

    solver = UNOSolver(
        rollouts=ROLLOUTS_PER_MOVE,
        seed=2026
    )

    print(
        "START:",
        game.discard[-1],
        "| active color:",
        game.active_color
    )

    winner = None

    for turn in range(1, 2001):

        player = game.current

        name = (
            "AI" if player == 0
            else f"Random {player}"
        )

        print(
            f"\nTurn {turn}: {name} "
            f"({len(game.hands[player])} cards)"
        )

        if player == 0:

            print(
                "  Hand:",
                ", ".join(
                    map(str, game.hands[0])
                )
            )

        winner = game.turn(
            lambda g, legal:
                solver.monte_carlo_choice(
                    g, legal
                ),
            verbose=True
        )

        if winner is not None:
            print(
                f"\nWINNER: "
                f"{'AI' if winner == 0 else 'Random ' + str(winner)} "
                f"in {turn} turns"
            )
            break

    else:
        print("\nTurn limit reached.")

    print("\nFinal hand sizes:")

    for player, hand in enumerate(game.hands):

        name = (
            "AI" if player == 0
            else f"Random {player}"
        )

        print(
            f"{name}: {len(hand)} cards"
        )

    print(
        "\nWinner:",
        "None" if winner is None
        else (
            "AI" if winner == 0
            else f"Random {winner}"
        )
    )


if __name__ == "__main__":
    main()


