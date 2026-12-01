# UNO interactive desktop app - standalone file
# Python 3.10+ with Tkinter, no pip packages needed.
import random
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

# UNO Monte Carlo Solver: 1 AI versus 3 random players.
# Classic 108-card deck; no voluntary draws, stacking, Wild +4 challenges,
# or UNO-call penalties. Start on a number card.
COLORS = ('red', 'yellow', 'green', 'blue')
WILDS = ('wild', 'wild_draw_four')
SPECIAL = ('skip', 'reverse', 'draw_two')
ROLLOUTS_PER_MOVE = 40       # Raise to 100+ for more accurate (slower) estimates.
MAX_ROLLOUT_TURNS = 200
PRIORITY = {'number': 1.0, 'skip': .7, 'reverse': .7,
            'draw_two': .7, 'wild': .7, 'wild_draw_four': .7}
NORMAL = {'priority': .30, 'color': .25, 'blocking': .15,
          'inference': .10, 'future': .20}
DANGER = {'priority': .20, 'color': .20, 'blocking': .35,
          'inference': .10, 'future': .15}

@dataclass(frozen=True)
class Card:
    color: str
    kind: str
    value: int | None = None

    def __str__(self):
        if self.kind == 'number':
            return f'{self.color.upper()} {self.value}'
        return ('' if self.color == 'wild' else self.color.upper() + ' ') + self.kind.upper().replace('_', ' ')


def fresh_deck():
    cards = []
    for color in COLORS:
        cards.append(Card(color, 'number', 0))
        for value in range(1, 10):
            cards.extend([Card(color, 'number', value)] * 2)
        for kind in SPECIAL:
            cards.extend([Card(color, kind)] * 2)
    for kind in WILDS:
        cards.extend([Card('wild', kind)] * 4)
    assert len(cards) == 108
    return cards


class OpponentTracker:
    """Approximate belief that an opponent holds at least one card of a color."""
    def __init__(self, sizes):
        self.sizes = sizes.copy()
        self.beliefs = {pid: {c: self.prior(n) for c in COLORS}
                        for pid, n in sizes.items()}

    @staticmethod
    def prior(n):
        return 1 - (1 - 25 / 108) ** max(n, 0)

    def clone(self):
        other = OpponentTracker(self.sizes)
        other.beliefs = {p: probs.copy() for p, probs in self.beliefs.items()}
        return other

    def draw(self, pid, n, forced_color=None):
        if pid not in self.sizes or n == 0:
            return
        if forced_color in COLORS:
            # No voluntary draws: the player lacked this color BEFORE drawing.
            self.beliefs[pid][forced_color] = 0.0
        for color in COLORS:
            p = self.beliefs[pid][color]
            self.beliefs[pid][color] = 1 - (1 - p) * (1 - 25 / 108) ** n
        self.sizes[pid] += n

    def play(self, pid, card):
        if pid not in self.sizes:
            return
        old = self.sizes[pid]
        new = max(0, old - 1)
        self.sizes[pid] = new
        for color in COLORS:
            if new == 0:
                p = 0.0
            elif card.color == color:
                p = self.prior(new)
            else:
                p = self.beliefs[pid][color] * new / max(old, 1)
            self.beliefs[pid][color] = p


class Game:
    def __init__(self, seed=42, players=4):
        if not 2 <= players <= 10:
            raise ValueError('Players must be between 2 and 10')
        self.rng = random.Random(seed)
        self.hands = [[] for _ in range(players)]
        self.draw_pile = fresh_deck()
        self.rng.shuffle(self.draw_pile)
        for _ in range(7):
            for hand in self.hands:
                hand.append(self.draw_pile.pop())
        # Set aside starting action cards; put them at the bottom of the draw pile.
        while True:
            first = self.draw_pile.pop()
            if first.kind == 'number':
                break
            self.draw_pile.insert(0, first)
        self.discard = [first]
        self.active_color = first.color
        self.direction = 1
        self.current = 0
        self.turns = 0
        self.tracker = OpponentTracker({p: 7 for p in range(1, players)})

    def clone(self, seed):
        other = Game.__new__(Game)
        other.rng = random.Random(seed)
        other.hands = [h.copy() for h in self.hands]
        other.draw_pile = self.draw_pile.copy()
        other.discard = self.discard.copy()
        other.active_color = self.active_color
        other.direction = self.direction
        other.current = self.current
        other.turns = self.turns
        other.tracker = self.tracker.clone()
        return other

    def sampled_hidden_state(self, seed):
        """Sample only from cards unseen by AI, not actual opponent hands/deck."""
        sample = self.clone(seed)
        unknown = list((Counter(fresh_deck()) -
                        Counter(self.hands[0]) -
                        Counter(self.discard)).elements())
        sample.rng.shuffle(unknown)
        sample.hands[0] = self.hands[0].copy()
        for pid in range(1, len(self.hands)):
            n = len(self.hands[pid])  # hand SIZE is public
            sample.hands[pid] = [unknown.pop() for _ in range(n)]
        sample.draw_pile = unknown
        assert sum(map(len, sample.hands)) + len(sample.draw_pile) + len(sample.discard) == 108
        return sample

    def legal_indices(self, pid):
        hand = self.hands[pid]
        top = self.discard[-1]
        legal = []
        for i, card in enumerate(hand):
            if card.kind == 'wild':
                ok = True
            elif card.kind == 'wild_draw_four':
                ok = not any(c.color == self.active_color for c in hand)
            else:
                ok = (card.color == self.active_color or
                      (card.kind == 'number' and top.kind == 'number'
                       and card.value == top.value) or
                      (card.kind != 'number' and card.kind == top.kind))
            if ok:
                legal.append(i)
        return legal

    def next_actor(self, card, pid):
        direction = -self.direction if card.kind == 'reverse' else self.direction
        step = 2 if card.kind in ('skip', 'draw_two', 'wild_draw_four') else 1
        if card.kind == 'reverse' and len(self.hands) == 2:
            step = 2
        return (pid + direction * step) % len(self.hands)

    def draw_one(self, pid):
        if not self.draw_pile and len(self.discard) > 1:
            self.draw_pile = self.discard[:-1]
            self.discard = [self.discard[-1]]
            self.rng.shuffle(self.draw_pile)
        if not self.draw_pile:
            return None
        card = self.draw_pile.pop()
        self.hands[pid].append(card)
        return card

    def play(self, pid, index, chosen_color):
        if index not in self.legal_indices(pid):
            raise ValueError('Illegal move')
        card = self.hands[pid].pop(index)
        if card.kind in WILDS and chosen_color not in COLORS:
            raise ValueError('Wild needs a declared color')
        next_pid = self.next_actor(card, pid)
        self.discard.append(card)
        self.active_color = chosen_color if card.kind in WILDS else card.color
        self.tracker.play(pid, card)
        if card.kind == 'reverse':
            self.direction *= -1
        drawn = 0
        if card.kind in ('draw_two', 'wild_draw_four'):
            target = (pid + self.direction) % len(self.hands)
            for _ in range(2 if card.kind == 'draw_two' else 4):
                if self.draw_one(target) is not None:
                    drawn += 1
            self.tracker.draw(target, drawn)  # penalty draw, not forced draw
        self.current = next_pid
        winner = pid if not self.hands[pid] else None
        return card, drawn, winner

    def turn(self, ai_policy, verbose=False):
        """Run one turn; ai_policy returns (card_index, color)."""
        pid = self.current
        self.turns += 1
        legal = self.legal_indices(pid)
        if not legal:
            old_color = self.active_color
            card = self.draw_one(pid)
            if card is None:
                self.current = (pid + self.direction) % len(self.hands)
                return None
            self.tracker.draw(pid, 1, forced_color=old_color)
            if verbose:
                print(f'  Forced draw: {card if pid == 0 else "hidden"}')
            # Only the freshly drawn card can be played this turn.
            legal = self.legal_indices(pid)
            fresh_index = len(self.hands[pid]) - 1
            if fresh_index not in legal:
                self.current = (pid + self.direction) % len(self.hands)
                return None
            legal = [fresh_index]
        if pid == 0:
            index, color = ai_policy(self, legal)
        else:
            index = self.rng.choice(legal)
            card = self.hands[pid][index]
            color = self.rng.choice(COLORS) if card.kind in WILDS else card.color
        card, drawn, winner = self.play(pid, index, color)
        if verbose:
            name = 'AI' if pid == 0 else f'Random {pid}'
            print(f'  {name} plays {card} (active: {self.active_color})')
            if drawn:
                target = (pid + self.direction) % len(self.hands)
                print(f'  Random {target} draws {drawn} and skips' if target else f'  AI draws {drawn} and skips')
        return winner


class UNOSolver:
    def __init__(self, rollouts=ROLLOUTS_PER_MOVE, seed=2026):
        self.rollouts = rollouts
        self.rng = random.Random(seed)

    @staticmethod
    def concentration(hand, index, color):
        counts = Counter(c.color for j, c in enumerate(hand)
                         if j != index and c.color in COLORS)
        n = sum(counts.values())
        if not n:
            return 1.0
        return .3 * max(counts.values()) / n + .7 * counts[color] / n

    @staticmethod
    def future_score(hand, index, color, max_depth=5):
        """Optimistic connectivity search, not a prediction of opponents' play."""
        top = hand[index]
        rest = tuple(c for i, c in enumerate(hand) if i != index)
        if not rest:
            return 1.0
        depth = min(len(rest), max_depth)

        @lru_cache(None)
        def dfs(mask, top_kind, top_value, active, left):
            if not mask or not left:
                return 0
            best = 0
            for j, card in enumerate(rest):
                if not (mask & (1 << j)):
                    continue
                if card.kind == 'wild':
                    legal = True
                elif card.kind == 'wild_draw_four':
                    legal = not any(k != j and mask & (1 << k)
                                    and c.color == active for k, c in enumerate(rest))
                else:
                    legal = (card.color == active or
                             (card.kind == 'number' and top_kind == 'number'
                              and card.value == top_value) or
                             (card.kind != 'number' and card.kind == top_kind))
                if legal:
                    next_mask = mask & ~(1 << j)
                    colors = COLORS if card.kind in WILDS else (card.color,)
                    for new_color in colors:
                        best = max(best, 1 + dfs(next_mask, card.kind,
                                                 card.value, new_color, left - 1))
                if best >= left:
                    break
            return best

        return dfs((1 << len(rest)) - 1, top.kind, top.value, color, depth) / depth

    def heuristic_scores(self, game, legal):
        pid = game.current
        hand = game.hands[pid]
        original_next = (pid + game.direction) % len(game.hands)
        evaluations = []
        for i in legal:
            card = hand[i]
            for color in (COLORS if card.kind in WILDS else (card.color,)):
                next_pid = game.next_actor(card, pid)
                dangerous = (len(game.hands[original_next]) <= 2 or
                             (next_pid != pid and len(game.hands[next_pid]) <= 2))
                w = DANGER if dangerous else NORMAL
                p = PRIORITY[card.kind]
                c = self.concentration(hand, i, color)
                target_size = len(game.hands[original_next])
                threat = 1 / target_size if target_size else 0
                b = (threat if card.kind in ('draw_two', 'wild_draw_four')
                     else .9 * threat if card.kind == 'skip'
                     else (.9 if len(game.hands) == 2 else .6) * threat
                     if card.kind == 'reverse' else 0)
                if next_pid != pid and next_pid in game.tracker.beliefs:
                    p_color = game.tracker.beliefs[next_pid][color]
                    infer = 1 - p_color
                    # Approximate chance of winning with a one-card hand.
                    immediate_risk = (p_color + (1 - p_color) * .20)
                    risk = .85 * immediate_risk if len(game.hands[next_pid]) == 1 else 0
                else:
                    infer, risk = .5, 0
                f = self.future_score(hand, i, color)
                score = (w['priority'] * p + w['color'] * c +
                         w['blocking'] * b + w['inference'] * infer +
                         w['future'] * f - risk)
                evaluations.append((score, i, color))
        return evaluations

    def heuristic_choice(self, game, legal):
        evaluations = self.heuristic_scores(game, legal)
        maximum = max(x[0] for x in evaluations)
        best = [x for x in evaluations if abs(x[0] - maximum) < 1e-10]
        _, index, color = game.rng.choice(best)
        return index, color

    def rollout(self, sim):
        """Simulate to a winner with AI's five-heuristic policy."""
        for _ in range(MAX_ROLLOUT_TURNS):
            winner = sim.turn(self.heuristic_choice)
            if winner is not None:
                return 1.0 if winner == 0 else 0.0
        # Capped simulations aren't declared wins: small progress-based estimate.
        sizes = [len(h) for h in sim.hands]
        return .25 * (1 - sizes[0] / max(1, sum(sizes)))

    def monte_carlo_choice(self, game, legal, verbose=True):
        evaluations = self.heuristic_scores(game, legal)
        actions = [(i, color) for _, i, color in evaluations]
        prior = {(i, color): score for score, i, color in evaluations}
        if len(actions) == 1:
            return actions[0]
        sums = {action: 0.0 for action in actions}
        for _ in range(self.rollouts):
            hidden_seed = self.rng.randrange(2**32)
            base = game.sampled_hidden_state(hidden_seed)
            continuation_seed = self.rng.randrange(2**32)
            for action in actions:
                sim = base.clone(continuation_seed)
                _, _, winner = sim.play(0, action[0], action[1])
                reward = 1.0 if winner == 0 else 0.0 if winner is not None else self.rollout(sim)
                sums[action] += reward
        ranked = sorted(actions, key=lambda a: (sums[a] / self.rollouts, prior[a]), reverse=True)
        if verbose:
            print('  Monte Carlo candidate evaluations:')
            for action in ranked:
                card = game.hands[0][action[0]]
                print(f'    {str(card):19s} -> {action[1]:6s} | '
                      f'est. win rate {sums[action] / self.rollouts:.1%} '
                      f'| heuristic {prior[action]:.3f}')
        return ranked[0]


def main():
    game = Game(seed=42, players=4)
    solver = UNOSolver(rollouts=ROLLOUTS_PER_MOVE, seed=2026)
    print('START:', game.discard[-1], '| active color:', game.active_color)
    for turn in range(1, 2001):
        pid = game.current
        name = 'AI' if pid == 0 else f'Random {pid}'
        print(f'\nTurn {turn}: {name} ({len(game.hands[pid])} cards)')
        if pid == 0:
            print('  Hand:', ', '.join(map(str, game.hands[0])))
        winner = game.turn(lambda g, legal: solver.monte_carlo_choice(g, legal),
                           verbose=True)
        if winner is not None:
            print(f'\nWINNER: {"AI" if winner == 0 else "Random " + str(winner)} in {turn} turns')
            break
    else:
        print('\nTurn limit reached without winner.')
    print('\nFinal hand sizes:', [len(h) for h in game.hands])
    print('Winner:', 'None' if winner is None else ('AI' if winner == 0 else f'Random {winner}'))



"""UNO desktop front end. Put this next to 'UNO solver.py' (Version 9)."""
import contextlib
import io
import importlib.util
from pathlib import Path
import sys
import tkinter as tk
from tkinter import messagebox

from types import SimpleNamespace
engine = SimpleNamespace(Game=Game, UNOSolver=UNOSolver, COLORS=COLORS, WILDS=WILDS)

PALETTE = {'red': '#e94b4b', 'yellow': '#eac047', 'green': '#21a77a',
           'blue': '#4389e5', 'wild': '#424453'}
BG = '#121722'
PANEL = '#20293a'
TEXT = '#f5f7fc'
HUMAN = 1


def card_title(card):
    return str(card).replace('WILD DRAW FOUR', 'WILD +4').replace('DRAW TWO', '+2').replace('REVERSE', 'REV')


class UnoWindow:
    def __init__(self, root):
        self.root = root
        root.title('UNO · You vs Monte Carlo AI')
        root.geometry('1030x760')
        root.minsize(760, 650)
        root.configure(bg=BG)
        self.seed = 42
        self.rollouts = tk.IntVar(value=12)
        self.game = None
        self.solver = None
        self.pending_legal = None
        self.finished = False
        self.busy = False

        top = tk.Frame(root, bg=BG)
        top.pack(fill='x', padx=20, pady=(15, 10))
        tk.Label(top, text='UNO', fg=TEXT, bg=BG,
                 font=('Helvetica', 26, 'bold')).pack(side='left')
        tk.Button(top, text='New game', command=self.new_game,
                  bg='#3b82f6', fg='white', relief='flat', padx=15, pady=9).pack(side='right')
        tk.Label(top, text='AI simulations / move:', fg='#bbc6d9', bg=BG,
                 font=('Helvetica', 11)).pack(side='right', padx=(12, 6))
        tk.Spinbox(top, from_=4, to=80, increment=4, textvariable=self.rollouts,
                   width=5, font=('Helvetica', 12)).pack(side='right')

        board = tk.Frame(root, bg=PANEL)
        board.pack(fill='x', padx=20, pady=8)
        self.players_frame = tk.Frame(board, bg=PANEL)
        self.players_frame.pack(fill='x', padx=12, pady=(15, 5))
        self.turn_label = tk.Label(board, text='', bg=PANEL, fg=TEXT,
                                   font=('Helvetica', 16, 'bold'))
        self.turn_label.pack(pady=(13, 6))
        self.center_frame = tk.Frame(board, bg=PANEL)
        self.center_frame.pack(pady=8)
        self.status_label = tk.Label(board, text='', bg=PANEL, fg='#bfcce0',
                                     font=('Helvetica', 11), wraplength=840)
        self.status_label.pack(pady=(4, 18))

        hand_header = tk.Frame(root, bg=BG)
        hand_header.pack(fill='x', padx=20, pady=(12, 5))
        tk.Label(hand_header, text='YOUR CARDS', fg=TEXT, bg=BG,
                 font=('Helvetica', 14, 'bold')).pack(side='left')
        self.draw_button = tk.Button(hand_header, text='Draw a card', command=self.force_draw,
                                     bg='#efb84c', fg='#10141c', relief='flat', padx=14, pady=8)
        self.draw_button.pack(side='right')
        self.hand_frame = tk.Frame(root, bg=BG)
        self.hand_frame.pack(fill='x', padx=20, pady=(4, 12))
        tk.Label(root, text='GAME EVENTS', fg=TEXT, bg=BG,
                 font=('Helvetica', 12, 'bold')).pack(anchor='w', padx=20)
        self.events = tk.Text(root, height=12, bg='#1c2433', fg='#dce7f4',
                              insertbackground='white', relief='flat', wrap='word',
                              state='disabled', font=('Menlo', 10))
        self.events.pack(fill='both', expand=True, padx=20, pady=(5, 18))
        self.new_game()

    def log(self, message):
        self.events.configure(state='normal')
        self.events.insert('end', message + '\n')
        self.events.see('end')
        self.events.configure(state='disabled')

    def new_game(self):
        self.game = engine.Game(seed=self.seed, players=4)
        self.seed += 1
        self.solver = engine.UNOSolver(rollouts=max(4, min(80, self.rollouts.get())), seed=self.seed + 100)
        self.pending_legal = None
        self.finished = False
        self.busy = False
        self.events.configure(state='normal')
        self.events.delete('1.0', 'end')
        self.events.configure(state='disabled')
        self.log('New game. You are Player 1; Monte Carlo AI is Player 0.')
        self.log('No voluntary drawing. Click a highlighted card to play.')
        self.render()
        self.root.after(250, self.advance_bots)

    def make_card(self, parent, card, enabled=False, action=None, width=95):
        text = card_title(card)
        color = PALETTE[card.color]
        btn = tk.Button(parent, text=text, width=11, height=4,
                        bg=color, fg='#141a24' if card.color == 'yellow' else 'white',
                        activebackground=color, relief='raised' if enabled else 'flat',
                        font=('Helvetica', 10, 'bold'), wraplength=width,
                        command=action if enabled else None,
                        cursor='hand2' if enabled else 'arrow',
                        state='normal' if enabled else 'disabled')
        if not enabled:
            btn.configure(disabledforeground='#eeeeee' if card.color != 'yellow' else '#333333')
        return btn

    def render(self):
        g = self.game
        for item in self.players_frame.winfo_children():
            item.destroy()
        labels = ['AI solver', 'You', 'Random 2', 'Random 3']
        for pid in range(4):
            name = labels[pid]
            if pid == g.current and not self.finished:
                name = '▶ ' + name
            tk.Label(self.players_frame,
                     text=f'{name}\n{len(g.hands[pid])} cards',
                     fg='#fff' if pid == g.current else '#b4c4df', bg=PANEL,
                     font=('Helvetica', 12, 'bold' if pid == g.current else 'normal'),
                     width=20).pack(side='left', expand=True)
        self.turn_label.config(text='Winner!' if self.finished else
                               ('YOUR TURN' if g.current == HUMAN else 'AI THINKING…' if self.busy else f'Player {g.current} is playing'))
        for child in self.center_frame.winfo_children():
            child.destroy()
        tk.Label(self.center_frame, text='TOP CARD', bg=PANEL, fg='#9caecb').pack(side='left', padx=12)
        self.make_card(self.center_frame, g.discard[-1]).pack(side='left', padx=8)
        tk.Label(self.center_frame, text='ACTIVE COLOR', bg=PANEL, fg='#9caecb').pack(side='left', padx=12)
        tk.Label(self.center_frame, text=g.active_color.upper(), bg=PALETTE[g.active_color],
                 fg='#131824' if g.active_color == 'yellow' else 'white',
                 font=('Helvetica', 14, 'bold'), padx=16, pady=14).pack(side='left', padx=8)
        tk.Label(self.center_frame, text='↻' if g.direction == 1 else '↺', bg=PANEL,
                 fg='white', font=('Helvetica', 30)).pack(side='left', padx=15)
        tk.Label(self.center_frame, text=f'Draw pile: {len(g.draw_pile)}',
                 bg=PANEL, fg='#9caecb').pack(side='left', padx=8)
        for child in self.hand_frame.winfo_children():
            child.destroy()
        is_my_turn = g.current == HUMAN and not self.finished and not self.busy
        legal = (self.pending_legal if self.pending_legal is not None else
                 g.legal_indices(HUMAN)) if is_my_turn else []
        for i, card in enumerate(g.hands[HUMAN]):
            enabled = i in legal
            self.make_card(self.hand_frame, card, enabled,
                           (lambda index=i: self.play_human(index))).grid(
                               row=i // 8, column=i % 8, padx=2, pady=3)
        need_draw = is_my_turn and self.pending_legal is None and not legal
        self.draw_button.config(state='normal' if need_draw else 'disabled')
        if self.finished:
            self.status_label.config(text='Game finished. Click New game to play again.')
        elif g.current == HUMAN:
            self.status_label.config(text='No legal cards: press Draw a card.' if need_draw else
                                     'Click one of your playable cards. Wild cards let you choose a color.')
        else:
            self.status_label.config(text='The AI uses Monte Carlo simulations; other players choose randomly.')

    def force_draw(self):
        g = self.game
        if self.finished or self.busy or g.current != HUMAN or g.legal_indices(HUMAN):
            return
        old_color = g.active_color
        drawn = g.draw_one(HUMAN)
        g.turns += 1
        if drawn is None:
            self.log('You cannot draw: the draw pile is empty. Turn passes.')
            g.current = (HUMAN + g.direction) % 4
            self.finish_human_turn()
            return
        g.tracker.draw(HUMAN, 1, forced_color=old_color)
        self.log(f'You draw {drawn}.')
        last_index = len(g.hands[HUMAN]) - 1
        if last_index in g.legal_indices(HUMAN):
            self.pending_legal = [last_index]
            self.log('The card you drew is playable. Click it to play.')
            self.render()
        else:
            self.log('The drawn card is not playable. Your turn ends.')
            g.current = (HUMAN + g.direction) % 4
            self.finish_human_turn()

    def ask_wild_color(self, callback):
        dialog = tk.Toplevel(self.root)
        dialog.title('Choose a color')
        dialog.configure(bg=BG)
        dialog.transient(self.root)
        dialog.grab_set()
        tk.Label(dialog, text='Choose your Wild color', bg=BG, fg=TEXT,
                 font=('Helvetica', 14, 'bold')).pack(padx=24, pady=16)
        buttons = tk.Frame(dialog, bg=BG)
        buttons.pack(padx=15, pady=(0, 22))
        def select(color):
            dialog.destroy()
            callback(color)
        for color in engine.COLORS:
            tk.Button(buttons, text=color.upper(), bg=PALETTE[color],
                      fg='#181818' if color == 'yellow' else 'white',
                      width=9, height=3, command=lambda c=color: select(c)).pack(side='left', padx=4)
        dialog.protocol('WM_DELETE_WINDOW', dialog.destroy)

    def play_human(self, index):
        g = self.game
        if self.finished or self.busy or g.current != HUMAN:
            return
        legal = self.pending_legal if self.pending_legal is not None else g.legal_indices(HUMAN)
        if index not in legal:
            return
        card = g.hands[HUMAN][index]
        if card.kind in engine.WILDS:
            self.ask_wild_color(lambda color: self.commit_human_card(index, color))
        else:
            self.commit_human_card(index, card.color)

    def commit_human_card(self, index, color):
        g = self.game
        card = g.hands[HUMAN][index]
        forced_play = self.pending_legal is not None
        if not forced_play:
            g.turns += 1
        played, drawn, winner = g.play(HUMAN, index, color)
        self.log(f'You play {played} ({g.active_color}).')
        if drawn:
            self.log(f'Player {(HUMAN + g.direction) % 4} draws {drawn} and skips.')
        self.pending_legal = None
        if winner is not None:
            self.end_game(winner)
        else:
            self.finish_human_turn()

    def finish_human_turn(self):
        self.render()
        self.root.after(350, self.advance_bots)

    def advance_bots(self):
        if self.finished or self.busy or self.game.current == HUMAN:
            self.render()
            return
        self.busy = True
        self.render()
        self.root.after(80, self.do_bot_turn)

    def do_bot_turn(self):
        g = self.game
        pid = g.current
        captured = io.StringIO()
        played_event = []
        original_play = g.play

        def recording_play(player, index, color):
            card, drawn, winner = original_play(player, index, color)
            played_event.append((card, drawn, color))
            return card, drawn, winner

        g.play = recording_play
        try:
            if pid == 0:
                with contextlib.redirect_stdout(captured):
                    winner = g.turn(lambda state, legal:
                                    self.solver.monte_carlo_choice(state, legal, verbose=True))
            else:
                winner = g.turn(lambda state, legal: self.solver.heuristic_choice(state, legal))
        except Exception as exc:
            self.finished = True
            self.busy = False
            self.log(f'Error: {exc}')
            messagebox.showerror('UNO game error', str(exc))
            self.render()
            return
        finally:
            g.play = original_play
        self.busy = False
        name = 'Monte Carlo AI' if pid == 0 else f'Random {pid}'
        if played_event:
            card, drawn, color = played_event[0]
            self.log(f'{name} plays {card} (active: {g.active_color}).')
            if drawn:
                target = (pid + g.direction) % 4
                target_name = 'You' if target == HUMAN else 'AI' if target == 0 else f'Random {target}'
                self.log(f'{target_name} draws {drawn} and skips.')
        else:
            self.log(f'{name} draws or passes.')
        if pid == 0:
            output = captured.getvalue().strip()
            if output:
                self.log(output)
        if winner is not None:
            self.end_game(winner)
            return
        self.render()
        self.root.after(400, self.advance_bots)

    def end_game(self, winner):
        self.finished = True
        names = ['Monte Carlo AI', 'YOU', 'Random 2', 'Random 3']
        self.log(f'WINNER: {names[winner]} after {self.game.turns} turns.')
        self.render()
        messagebox.showinfo('UNO', f'{names[winner]} won!')


if __name__ == '__main__':
    root = tk.Tk()
    UnoWindow(root)
    root.mainloop()
