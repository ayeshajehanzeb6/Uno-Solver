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
        # Clockwise order on the visible table: top -> right -> bottom -> left.
        # Player IDs stay the same: AI=0, HUMAN=1, Random2=2, Random3=3.
        self.seats = (0, 2, 1, 3) if players == 4 else tuple(range(players))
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
        other.seats = self.seats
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

    def advance(self, pid, steps=1, direction=None):
        """Advance through seats as they actually appear around the table."""
        direction = self.direction if direction is None else direction
        seat_index = self.seats.index(pid)
        return self.seats[(seat_index + direction * steps) % len(self.seats)]

    def next_actor(self, card, pid):
        direction = -self.direction if card.kind == 'reverse' else self.direction
        step = 2 if card.kind in ('skip', 'draw_two', 'wild_draw_four') else 1
        if card.kind == 'reverse' and len(self.hands) == 2:
            step = 2
        return self.advance(pid, step, direction)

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
            target = self.advance(pid)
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
                self.current = self.advance(pid)
                return None
            self.tracker.draw(pid, 1, forced_color=old_color)
            if verbose:
                print(f'  Forced draw: {card if pid == 0 else "hidden"}')
            # Only the freshly drawn card can be played this turn.
            legal = self.legal_indices(pid)
            fresh_index = len(self.hands[pid]) - 1
            if fresh_index not in legal:
                self.current = self.advance(pid)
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
                target = self.advance(pid)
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
        original_next = game.advance(pid)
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
        # A capped simulation is not a win. Keep estimates as genuine
        # sampled win frequencies within the configured rollout horizon.
        return 0.0

    def monte_carlo_choice(self, game, legal, verbose=True):
        evaluations = self.heuristic_scores(game, legal)
        actions = [(i, color) for _, i, color in evaluations]
        prior = {(i, color): score for score, i, color in evaluations}
        if len(actions) == 1:
            self.last_analysis = [(actions[0], None, prior[actions[0]])]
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
        self.last_analysis = [(a, sums[a] / self.rollouts, prior[a]) for a in ranked]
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



# ==========================================
# UNO TABLETOP GUI - VERSION 2
# Built with Tkinter (no extra pip packages)
# ==========================================

import tkinter as tk
from tkinter import ttk
from threading import Thread
from queue import Queue, Empty
import io
import contextlib

BG = '#f8fafc'
TABLE_BORDER = '#dce5e3'
FELT = '#125f58'
FELT_DARK = '#0e514c'
CREAM = '#f7faf9'
MUTED = '#6b7280'
GOLD = '#f7ca59'
COLORS_HEX = {
    'red': '#ed5251', 'yellow': '#f5cf48',
    'green': '#20b67b', 'blue': '#448eea',
    'wild': '#222839'
}
HUMAN = 1
CARD_W = 78
CARD_H = 115


def pretty_card(card):
    if card.kind == 'number':
        return str(card.value)
    return {'skip': '⊘', 'reverse': '↺',
            'draw_two': '+2', 'wild': 'W',
            'wild_draw_four': '+4'}[card.kind]


def label_card(card):
    return str(card).replace('WILD DRAW FOUR', 'WILD +4').replace('DRAW TWO', '+2')


def rounded_rect(canvas, x1, y1, x2, y2, r=20, **kw):
    # Smoothly rounded outline (Canvas has no native rounded rectangle).
    p = [x1+r, y1, x2-r, y1, x2, y1, x2, y1+r,
         x2, y2-r, x2, y2, x2-r, y2,
         x1+r, y2, x1, y2, x1, y2-r,
         x1, y1+r, x1, y1]
    return canvas.create_polygon(p, smooth=True, splinesteps=12, **kw)


def draw_card(cv, x, y, card=None, face_down=False,
              w=CARD_W, h=CARD_H, selected=False, tag=''):
    """Modern stacked card; all parts share a click tag."""
    tags = (tag,) if tag else ()
    back = face_down or card is None
    bg = '#1d293b' if back else COLORS_HEX[card.color]
    stroke = '#f7cb56' if selected else '#ffffff'
    # Floating shadow and soft border
    rounded_rect(cv, x + 3, y + 6, x + w + 3, y + h + 6, r=11,
                 fill='#0a3c3b' if cv == getattr(cv, '_table_canvas', None) else '#d7dde3',
                 outline='', tags=tags)
    rounded_rect(cv, x, y, x + w, y + h, r=11,
                 fill='#ffffff', outline=stroke, width=2 if selected else 1,
                 tags=tags)
    rounded_rect(cv, x + 4, y + 4, x + w - 4, y + h - 4, r=9,
                 fill=bg, outline='', tags=tags)
    if back:
        cv.create_oval(x + w*.17, y + h*.25, x + w*.83, y + h*.75,
                      fill='#ee514c', outline='#f6c74f', width=max(2, int(w*.036)),
                      tags=tags)
        cv.create_text(x + w/2, y + h/2, text='UNO', fill='#ffffff',
                       font=('Helvetica', max(10, int(w*.22)), 'bold italic'), tags=tags)
        return
    label = pretty_card(card)
    ink = '#18323b' if card.color == 'yellow' else '#ffffff'
    if card.color == 'wild':
        cx, cy, rad = x + w/2, y + h/2, min(w, h)*.31
        for angle, color in [(0,'red'), (90,'yellow'), (180,'green'), (270,'blue')]:
            cv.create_arc(cx-rad, cy-rad, cx+rad, cy+rad, start=angle, extent=90,
                          style='pieslice', fill=COLORS_HEX[color], outline='', tags=tags)
        cv.create_oval(cx-rad, cy-rad, cx+rad, cy+rad,
                       fill='', outline='#ffffff', width=2, tags=tags)
        cv.create_text(cx, cy, text=label, fill='#ffffff',
                       font=('Helvetica', max(13,int(w*.28)), 'bold'), tags=tags)
    else:
        # Large, gently tilted-looking white medallion
        cv.create_oval(x+w*.14, y+h*.22, x+w*.86, y+h*.78,
                       fill='#fffcf3', outline='', tags=tags)
        cv.create_text(x+w/2, y+h/2, text=label,
                       fill=bg if card.color != 'yellow' else '#b28a0a',
                       font=('Helvetica', max(18,int(w*.35)), 'bold'), tags=tags)
    cv.create_text(x+w*.16, y+h*.13, text=label, fill=ink,
                   font=('Helvetica', max(10,int(w*.16)), 'bold'), tags=tags)
    cv.create_text(x+w*.84, y+h*.87, text=label, fill=ink,
                   font=('Helvetica', max(10,int(w*.16)), 'bold'), tags=tags)


class UnoTabletop:
    def __init__(self, root):
        self.root = root
        root.title('Card Table · Play the Monte Carlo AI')
        root.geometry('1220x875')
        root.minsize(1050, 740)
        root.configure(bg=BG)
        self.seed = 42
        self.rollouts = tk.IntVar(value=12)
        self.speed = tk.StringVar(value='Normal')
        self.game = None
        self.solver = None
        self.finished = False
        self.busy = False
        self.pending_legal = None
        self.winner = None
        self.move_name = 'New round'
        self.game_id = 0
        self.bot_queue = Queue()
        self.bot_thread_active = False
        self.bot_pending_card = None
        self.wild_popup = None
        self.overlays = []
        self.confetti = []
        self.confetti_frame = 0
        self.confetti_rng = random.Random()
        self.analysis_open = True
        self.analysis_text = 'The AI’s candidate move results will appear after its next turn.'
        self.end_button = None
        self.victory_layer = None
        self.victory_canvas = None
        self.victory_button = None

        header = tk.Frame(root, bg=BG)
        header.pack(fill='x', padx=24, pady=(14, 10))

        controls = tk.Frame(header, bg=BG)
        controls.pack(side='left', padx=8, pady=8)
        tk.Label(controls, text='AI simulations / move', fg=MUTED, bg=BG,
                 font=('Helvetica', 10)).pack(side='left', padx=(0, 6))
        tk.Spinbox(controls, from_=1, to=200, increment=1,
                   textvariable=self.rollouts, width=4, bd=1, relief='solid',
                   font=('Helvetica', 11)).pack(side='left', padx=(0, 18))
        tk.Label(controls, text='Pace', fg=MUTED, bg=BG,
                 font=('Helvetica', 10)).pack(side='left', padx=(0, 6))
        ttk.Combobox(controls, textvariable=self.speed, state='readonly', width=8,
                     values=('Relaxed', 'Normal', 'Fast')).pack(side='left', padx=(0, 18))
        tk.Button(controls, text='NEW GAME', command=self.new_game,
                  bg='#ffffff', fg='#142030', activebackground='#f3f4f6',
                  relief='solid', bd=1, padx=17, pady=9, cursor='hand2',
                  font=('Helvetica', 11, 'bold')).pack(side='left')


        board_row = tk.Frame(root, bg=BG)
        board_row.pack(fill='x', padx=14, pady=(0, 3))
        # The status belongs to the table column, not the entire window.
        table_column = tk.Frame(board_row, bg=BG)
        table_column.pack(side='left', fill='both', expand=True)
        self.table = tk.Canvas(table_column, bg=BG, highlightthickness=0,
                               height=445, width=760)
        self.table.pack(fill='both', expand=True)
        self.table.bind('<Configure>', lambda e: self.draw_table())
        # Bottom strip belongs to the table, not the hand or analysis panel.
        # Keep the turn message centered, with DRAW at its bottom-right.
        table_footer = tk.Frame(table_column, bg=BG, height=43)
        table_footer.pack(fill='x', pady=(4, 3))
        table_footer.pack_propagate(False)
        self.status = tk.Label(table_footer, text='', fg='#000000', bg=BG,
                               anchor='center', justify='center',
                               font=('Helvetica', 12, 'bold'))
        self.status.pack(fill='both', expand=True)
        self.draw_btn = tk.Button(table_footer, text='DRAW', command=self.force_draw,
                                  bg='#ffffff', fg='#172033', padx=16, pady=5,
                                  bd=1, activebackground='#f3f4f6',
                                  cursor='hand2', relief='flat',
                                  font=('Helvetica', 11, 'bold'))
        self.draw_btn.place(relx=1.0, rely=0.5, x=-12, anchor='e')

        analysis_section = tk.Frame(board_row, bg='#ffffff', width=315,
                                    highlightthickness=1, highlightbackground='#dbe4e3')
        analysis_section.pack(side='right', fill='y', padx=(10, 0), pady=(10, 12))
        analysis_section.pack_propagate(False)
        self.analysis_open = True
        self.analysis_toggle = tk.Button(
            analysis_section, text='▾  AI MOVE ANALYSIS  ·  Hide',
            command=self.toggle_analysis, anchor='w',
            font=('Helvetica', 11, 'bold'), fg='#173a39', bg='#ffffff',
            activebackground='#f1f5f4', relief='flat', cursor='hand2'
        )
        self.analysis_toggle.pack(fill='x', padx=8, pady=(9, 2))
        self.analysis_body = tk.Text(
            analysis_section, wrap='word', bg='#ffffff',
            fg='#20343c', relief='flat', padx=12, pady=9,
            font=('Helvetica', 11), state='disabled', spacing1=4
        )
        self.analysis_body.pack(fill='both', expand=True, padx=6, pady=(0, 8))
        human_header = tk.Frame(root, bg=BG)
        human_header.pack(fill='x', padx=24, pady=(2, 5))
        tk.Label(human_header, text='YOUR HAND', fg='#111827', bg=BG,
                 font=('Helvetica', 13, 'bold')).pack(side='left')
        hand_wrap = tk.Frame(root, bg=BG)
        hand_wrap.pack(fill='x', padx=20)
        self.hand_canvas = tk.Canvas(hand_wrap, bg=BG, height=134,
                                     highlightthickness=0)
        self.hand_canvas.pack(fill='x', expand=True)
        self.hand_canvas.bind('<Configure>', lambda e: self.draw_hand())
        self.hand_canvas.bind('<MouseWheel>', self.scroll_hand)
        self.hand_canvas.bind('<Shift-MouseWheel>', self.scroll_hand)

        log_area = tk.Frame(root, bg=BG)
        log_area.pack(fill='both', expand=True, padx=23, pady=(6, 10))
        self.events = tk.Text(log_area, bg='#ffffff', fg='#111827',
                              relief='solid', bd=1, wrap='word', height=3,
                              font=('Menlo', 10), padx=10, pady=8,
                              state='disabled')
        self.events.pack(fill='both', expand=True, pady=(4, 0))
        self.new_game()

    def log(self, msg):
        self.events.configure(state='normal')
        self.events.insert('end', msg + '\n')
        self.events.see('end')
        self.events.configure(state='disabled')

    def toggle_analysis(self):
        self.analysis_open = not self.analysis_open
        if self.analysis_open:
            self.analysis_body.pack(fill='both', expand=True, padx=6, pady=(0, 8))
            self.analysis_toggle.configure(text='▾  AI MOVE ANALYSIS  ·  Hide')
        else:
            self.analysis_body.pack_forget()
            self.analysis_toggle.configure(text='▸  AI MOVE ANALYSIS  ·  Show')

    def set_analysis(self, message):
        self.analysis_text = message
        self.analysis_body.configure(state='normal')
        self.analysis_body.delete('1.0', 'end')
        self.analysis_body.insert('1.0', message)
        self.analysis_body.configure(state='disabled')

    def show_ai_analysis(self, card, chosen_color, report):
        if not report:
            self.set_analysis(
                f'AI played {label_card(card)}.\nOnly one legal move was available, so no simulation comparison was necessary.'
            )
            return
        if len(report) == 1 or report[0][1] is None:
            self.set_analysis(
                f'AI played {label_card(card)} → {chosen_color.upper()}.\n'
                'Only one legal action was available. No Monte Carlo win-rate comparison was run.'
            )
            return
        best = report[0][1]
        second = report[1][1]
        reason = (
            f'It had the highest simulated win frequency ({best:.1%}), '
            f'{best-second:.1%} above the runner-up.' if best > second else
            'It tied for the highest simulated win frequency; the heuristic score broke the tie.'
        )
        lines = [
            f'AI chose {label_card(card)} → {chosen_color.upper()}',
            '', reason,
            f'Based on {self.solver.rollouts} simulated futures per move.',
            '', 'ALL CANDIDATE MOVES:'
        ]
        for rank, ((idx, color), estimate, heuristic) in enumerate(report, 1):
            name = label_card(self.game.hands[0][idx])
            if estimate is None:
                lines.append(f'{rank}. {name} → {color.upper()}: only choice')
            else:
                lines.append(f'{rank}. {name} → {color.upper()}: {estimate:.1%} win frequency')
        lines.extend(['', 'Estimates are approximate and depend on sampled hidden hands and simulation assumptions.'])
        self.set_analysis('\n'.join(lines))

    def pace_ms(self):
        return {'Relaxed': 2000, 'Normal': 1250, 'Fast': 650}.get(self.speed.get(), 1250)

    def later(self, delay, func):
        token = self.game_id
        def valid():
            if token == self.game_id:
                func()
        self.root.after(delay, valid)

    def new_game(self):
        self.game_id += 1
        if self.victory_layer is not None:
            self.victory_layer.destroy()
            self.victory_layer = None
            self.victory_canvas = None
            self.victory_button = None
        self.confetti = []
        self.confetti_frame = 0
        self.game = Game(seed=self.seed, players=4)
        self.seed += 1
        try:
            n = int(self.rollouts.get())
        except (ValueError, tk.TclError):
            n = 12
        self.solver = UNOSolver(rollouts=max(1, min(200, n)),
                                seed=self.seed+100)
        self.pending_legal = None
        self.finished = False
        self.busy = False
        if self.end_button is not None:
            self.end_button.destroy()
            self.end_button = None
        self.set_analysis('The AI’s candidate moves and estimated win frequencies will appear here after its next decision.\n\nYour playable cards are outlined in black; no recommendations are shown.')
        self.winner = None
        self.bot_thread_active = False
        self.move_name = 'The game begins'
        if self.wild_popup is not None:
            self.wild_popup.destroy()
            self.wild_popup = None
        self.events.configure(state='normal')
        self.events.delete('1.0', 'end')
        self.events.configure(state='disabled')
        self.log('New game! You sit at the bottom. AI is at the top.')
        self.log('Play by clicking a highlighted card; no voluntary drawing.')
        self.render()
        self.later(900, self.advance_bots)

    def player_name(self, pid):
        return ['MONTE CARLO AI', 'YOU', 'RANDOM 2', 'RANDOM 3'][pid]

    def player_badge(self, cv, x, y, pid):
        g = self.game
        active = g.current == pid and not self.finished
        name = self.player_name(pid)
        n = len(g.hands[pid])
        fill = '#ffffff' if active else '#174f4c'
        ink = '#163d3e' if active else '#f4fcf9'
        outline = '#ffcf60' if active else '#4b9183'
        rounded_rect(cv, x-88, y-19, x+88, y+24, r=14,
                     fill=fill, outline=outline, width=2)
        cv.create_text(x, y-6, text=name, fill=ink,
                       font=('Helvetica', 10, 'bold'))
        cv.create_text(x, y+12, text=f'{n} cards', fill=ink,
                       font=('Helvetica', 9))

    def card_back_fan(self, cv, cx, cy, count=4, horizontal=True):
        w, h = 35, 51
        count = min(count, 5)
        for i in range(count):
            x = cx - (count*w*.25)/2 + i*w*.25
            y = cy + (i % 2)*3
            draw_card(cv, x, y, face_down=True, w=w, h=h)

    def draw_table(self):
        if not self.game:
            return
        cv = self.table
        cv.delete('all')
        W = max(cv.winfo_width(), 700)
        H = 445
        # Clean floating tabletop with contemporary thin border
        rounded_rect(cv, 19, 12, W-19, H-12, r=50,
                     fill='#e7edec', outline='', width=1)
        rounded_rect(cv, 24, 10, W-24, H-18, r=48,
                     fill=TABLE_BORDER, outline='#d5e2e0', width=2)
        rounded_rect(cv, 32, 18, W-32, H-26, r=43,
                     fill=FELT, outline='#0d5b53', width=3)
        rounded_rect(cv, 47, 32, W-47, H-41, r=39,
                     fill='', outline='#438a7f', width=1)
        # A quiet central playing zone rather than a large logo
        cv.create_oval(W/2-151, H/2-111, W/2+151, H/2+111,
                      outline='#367e73', width=2)
        cv.create_oval(W/2-127, H/2-88, W/2+127, H/2+88,
                      outline='#2e766c', width=1)

        self.player_badge(cv, W/2, 64, 0)
        self.card_back_fan(cv, W/2-28, 100)
        self.player_badge(cv, 143, 193, 3)
        self.card_back_fan(cv, 112, 232, count=3)
        self.player_badge(cv, W-143, 193, 2)
        self.card_back_fan(cv, W-174, 232, count=3)
        self.player_badge(cv, W/2, H-59, 1)

        # Central draw and discard cards with soft card frames
        draw_card(cv, W/2-125, H/2-51, face_down=True, w=75, h=107)
        draw_card(cv, W/2+49, H/2-51, card=self.game.discard[-1], w=75, h=107)
        cv.create_text(W/2-88, H/2+81, text=f'DRAW  ·  {len(self.game.draw_pile)}',
                       fill='#e4f5ef', font=('Helvetica', 10, 'bold'))
        cv.create_text(W/2+86, H/2+81, text='DISCARD',
                       fill='#e4f5ef', font=('Helvetica', 10, 'bold'))
        active = self.game.active_color
        cv.create_oval(W/2-14, H/2-88, W/2+14, H/2-60,
                      fill=COLORS_HEX[active], outline='#f8fbf9', width=2)
        cv.create_text(W/2, H/2-106, text=active.upper(),
                       fill='#f8fbf9', font=('Helvetica', 9, 'bold'))
        cv.create_text(W/2, H/2+8,
                       text='↻' if self.game.direction == 1 else '↺',
                       fill='#f4dd9c', font=('Helvetica', 25, 'bold'))
        cv.create_text(W/2, H-120, text=self.move_name, fill='#f6fbf8',
                       font=('Helvetica', 13, 'bold'))
        # End-of-game presentation uses a separate full-window overlay.

    def show_fullscreen_winner(self):
        """Cover the entire application window, including the side panel and hand."""
        if self.victory_layer is not None:
            self.victory_layer.destroy()
        layer = tk.Frame(self.root, bg='#ffffff')
        layer.place(x=0, y=0, relwidth=1, relheight=1)
        layer.lift()
        self.victory_layer = layer

        canvas = tk.Canvas(layer, bg='#ffffff', highlightthickness=0, bd=0)
        canvas.pack(fill='both', expand=True)
        self.victory_canvas = canvas

        winner = 'YOU WIN!' if self.winner == HUMAN else f'{self.player_name(self.winner)} WINS!'
        self.victory_title = winner
        button = tk.Button(
            layer, text='PLAY AGAIN', command=self.new_game,
            bg='#f7cc5c', fg='#172b2f', activebackground='#ffdc7a',
            font=('Helvetica', 15, 'bold'), cursor='hand2', relief='flat',
            bd=0, padx=30, pady=12
        )
        self.victory_button = button
        canvas.bind('<Configure>', lambda e: self.paint_victory())
        self.paint_victory()

    def paint_victory(self):
        if self.victory_canvas is None or self.victory_layer is None:
            return
        cv = self.victory_canvas
        W = max(cv.winfo_width(), 800)
        H = max(cv.winfo_height(), 600)
        cv.delete('all')
        # Full-viewport celebratory design, not just an overlay inside the table.
        cv.create_rectangle(0, 0, W, H, fill='#ffffff', outline='')
        cv.create_oval(W/2-265, H/2-258, W/2+265, H/2+272,
                       fill='#f4faf7', outline='')
        cv.create_oval(W/2-212, H/2-205, W/2+212, H/2+219,
                       fill='#ffffff', outline='#dbeae3', width=3)
        cv.create_text(W/2, H/2-128, text='ROUND COMPLETE',
                       fill='#49776c', font=('Helvetica', 16, 'bold'))
        cv.create_text(W/2, H/2-43, text=self.victory_title,
                       fill='#123530', font=('Helvetica', 35, 'bold'))
        cv.create_text(W/2, H/2+12, text=f'{self.game.turns} turns played',
                       fill='#64748b', font=('Helvetica', 15))
        cv.create_text(W/2, H-45, text='Ready for another round?',
                       fill='#6b7280', font=('Helvetica', 12))
        self.draw_confetti(cv, W, H)
        if self.victory_button is not None:
            self.victory_button.place(x=W/2, y=H/2+100,
                                      anchor='center', width=220, height=56)
            self.victory_button.lift()

    def draw_winner_overlay(self, cv, W, H):
        # Clean light result card stays visible until the next game.
        rounded_rect(cv, 54, 30, W-54, H-42, r=34,
                     fill='#e5edeb', outline='', width=1)
        rounded_rect(cv, 61, 27, W-61, H-49, r=30,
                     fill='#ffffff', outline='#d9e5e2', width=2)
        won = self.winner == HUMAN
        title = 'YOU WIN!' if won else f'{self.player_name(self.winner)} WINS!'
        cv.create_text(W/2, 127, text='ROUND COMPLETE', fill='#667e7b',
                       font=('Helvetica', 12, 'bold'), tags=('winner_text',))
        cv.create_text(W/2, 200, text=title, fill='#122a2b',
                       font=('Helvetica', 31, 'bold'), tags=('winner_text',))
        cv.create_text(W/2, 252, text=f'{self.game.turns} turns played',
                       fill='#64748b', font=('Helvetica', 13), tags=('winner_text',))
        rounded_rect(cv, W/2-109, 297, W/2+109, 350, r=16,
                     fill='#f7cc5c', outline='#e6b441', width=2,
                     tags=('replay',))
        cv.create_text(W/2, 323, text='PLAY AGAIN',
                       fill='#172b2f', font=('Helvetica', 13, 'bold'),
                       tags=('replay',))
        # Use a real Tk button above the Canvas. Re-created Canvas drawings
        # (including confetti) cannot intercept this button's clicks.
        if self.end_button is None:
            self.end_button = tk.Button(
                self.table, text='PLAY AGAIN', command=self.new_game,
                bg='#f7cc5c', fg='#172b2f', activebackground='#ffdc7a',
                font=('Helvetica', 13, 'bold'), cursor='hand2',
                relief='flat', padx=30, pady=10
            )
        self.end_button.place(x=W/2, y=323, anchor='center', width=218, height=53)
        self.end_button.lift()

    def start_confetti(self):
        """Create falling confetti; animation stops while the result remains."""
        self.confetti_frame = 0
        width = max(self.root.winfo_width(), 860)
        palette = ['#e44555', '#f3bc3e', '#298ad7', '#20a676', '#a36add', '#ee8d48']
        self.confetti = []
        for _ in range(135):
            self.confetti.append({
                'x': self.confetti_rng.uniform(50, width-50),
                'y': self.confetti_rng.uniform(-510, -20),
                'vx': self.confetti_rng.uniform(-1.5, 1.5),
                'vy': self.confetti_rng.uniform(2.2, 5.3),
                'size': self.confetti_rng.uniform(4, 9),
                'color': self.confetti_rng.choice(palette),
                'wobble': self.confetti_rng.uniform(0, 6.28)
            })
        self.later(35, self.animate_confetti)

    def animate_confetti(self):
        if not self.finished or not self.confetti:
            return
        self.confetti_frame += 1
        for piece in self.confetti:
            piece['x'] += piece['vx']
            piece['y'] += piece['vy']
        self.paint_victory()
        # Confetti keeps falling for a few seconds; result remains indefinitely.
        if self.confetti_frame < 220:
            self.later(35, self.animate_confetti)
        else:
            self.confetti.clear()
            self.paint_victory()

    def draw_confetti(self, cv, W, H):
        import math
        for piece in self.confetti:
            x, y = piece['x'], piece['y']
            if 6 < x < W-6 and -10 < y < H-8:
                # Tiny colored rectangle with a side-to-side flutter.
                width = max(2, piece['size'] * (0.5 +
                    0.5 * abs(math.sin(self.confetti_frame * .1 + piece['wobble']))))
                cv.create_rectangle(x, y, x+width, y+piece['size']*.65,
                                    fill=piece['color'], outline='')
        # Winner text and the replay button always stay on top.
        # Replay is a real Tk button above the canvas, so confetti cannot block it.

    def draw_hand(self):
        if not self.game:
            return
        cv = self.hand_canvas
        cv.delete('all')
        cards = self.game.hands[HUMAN]
        active = not self.finished and not self.busy and self.game.current == HUMAN
        legal = (self.pending_legal if self.pending_legal is not None
                 else self.game.legal_indices(HUMAN)) if active else []
        # Fit cards to the window instead of creating a horizontal scroll track.
        available = max(cv.winfo_width() - CARD_W - 12, 100)
        step = min(88, available / max(1, len(cards) - 1))
        cv.configure(scrollregion=(0, 0, cv.winfo_width(), 134))
        for i, card in enumerate(cards):
            playable = i in legal
            x = 4 + i * step
            draw_card(cv, x, 12 if playable else 16,
                      card=card, selected=False, tag=f'hand_{i}')
            if playable:
                rounded_rect(cv, x+1, 12, x+CARD_W-1, 12+CARD_H,
                             r=10, fill='', outline='#000000', width=3,
                             tags=(f'hand_{i}',))
                cv.tag_bind(f'hand_{i}', '<Button-1>',
                            lambda e, index=i: self.play_human(index))
                cv.tag_bind(f'hand_{i}', '<Enter>',
                            lambda e: cv.configure(cursor='hand2'))
                cv.tag_bind(f'hand_{i}', '<Leave>',
                            lambda e: cv.configure(cursor=''))

    def scroll_hand(self, event):
        self.hand_canvas.xview_scroll(-1 if event.delta > 0 else 1, 'units')

    def render(self):
        if not self.game:
            return
        is_mine = (self.game.current == HUMAN and not self.busy
                   and not self.finished)
        legal = (self.pending_legal if self.pending_legal is not None
                 else self.game.legal_indices(HUMAN)) if is_mine else []
        need_draw = is_mine and self.pending_legal is None and not legal
        self.draw_btn.configure(state='normal' if need_draw else 'disabled')
        if self.finished:
            status = f'Winner: {self.player_name(self.winner)} · Play again whenever you like.'
        elif is_mine:
            status = ('No playable cards — click DRAW.' if need_draw else
                      'YOUR TURN — click any outlined card.' if self.pending_legal is None else
                      'Your new card is playable. Click it to play.')
        elif self.game.current == 0:
            status = 'Monte Carlo AI is considering its options…'
        else:
            status = f'{self.player_name(self.game.current)} is taking a turn…'
        self.status.configure(text=status)
        self.draw_table()
        self.draw_hand()

    def force_draw(self):
        g = self.game
        if self.finished or self.busy or g.current != HUMAN or g.legal_indices(HUMAN):
            return
        previous_color = g.active_color
        drawn = g.draw_one(HUMAN)
        g.turns += 1
        if drawn is None:
            self.log('Draw pile empty; your turn passes.')
            g.current = g.advance(HUMAN)
            self.after_human()
            return
        g.tracker.draw(HUMAN, 1, forced_color=previous_color)
        self.log(f'You draw {drawn}.')
        last = len(g.hands[HUMAN])-1
        if last in g.legal_indices(HUMAN):
            self.pending_legal = [last]
            self.move_name = 'You drew a playable card'
            self.render()
        else:
            self.log('Drawn card cannot be played. Turn passes.')
            g.current = g.advance(HUMAN)
            self.move_name = 'You draw and pass'
            self.after_human()

    def play_human(self, index):
        g = self.game
        if self.finished or self.busy or g.current != HUMAN:
            return
        legal = self.pending_legal if self.pending_legal is not None else g.legal_indices(HUMAN)
        if index not in legal:
            return
        card = g.hands[HUMAN][index]
        if card.kind in WILDS:
            self.choose_wild_color(index)
        else:
            self.commit_human(index, card.color)

    def choose_wild_color(self, index):
        if self.wild_popup is not None:
            return
        dialog = tk.Toplevel(self.root)
        self.wild_popup = dialog
        dialog.title('Choose Wild Color')
        dialog.configure(bg='#ffffff')
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.resizable(False, False)
        dialog.geometry('544x220')
        tk.Label(dialog, text='Choose a color', bg='#ffffff', fg='#142b32',
                 font=('Helvetica', 19, 'bold')).pack(pady=(22, 5))
        tk.Label(dialog, text='This will be the active color for the next player.',
                 bg='#ffffff', fg='#64748b', font=('Helvetica', 11)).pack()
        palette = tk.Canvas(dialog, bg='#ffffff', height=105,
                            highlightthickness=0)
        palette.pack(fill='x', padx=16, pady=(12, 4))

        def pick(chosen):
            self.wild_popup = None
            dialog.destroy()
            self.commit_human(index, chosen)

        # The SAME high-contrast dark lettering on a white inset for
        # every color; avoids macOS native button text/background issues.
        for i, color in enumerate(COLORS):
            x = 9 + i * 128
            tag = 'color_' + color
            rounded_rect(palette, x, 4, x+117, 92, r=17,
                         fill=COLORS_HEX[color], outline='#cbd5e1', width=1,
                         tags=(tag,))
            rounded_rect(palette, x+11, 29, x+106, 69, r=11,
                         fill='#ffffff', outline='', tags=(tag,))
            palette.create_text(x+58, 49, text=color.upper(), fill='#152334',
                                font=('Helvetica', 12, 'bold'), tags=(tag,))
            palette.tag_bind(tag, '<Button-1>', lambda e, c=color: pick(c))
            palette.tag_bind(tag, '<Enter>',
                             lambda e: palette.configure(cursor='hand2'))
            palette.tag_bind(tag, '<Leave>',
                             lambda e: palette.configure(cursor=''))

        def cancel():
            self.wild_popup = None
            dialog.destroy()
        dialog.protocol('WM_DELETE_WINDOW', cancel)
        dialog.bind('<Escape>', lambda e: cancel())

    def commit_human(self, index, color):
        g = self.game
        if self.finished or g.current != HUMAN:
            return
        if self.pending_legal is None:
            g.turns += 1
        card, drawn, winner = g.play(HUMAN, index, color)
        self.pending_legal = None
        self.log(f'You play {card} · active color {g.active_color}.')
        self.move_name = f'YOU played {label_card(card)}'
        if drawn:
            target = g.advance(HUMAN)
            self.log(f'{self.player_name(target)} draws {drawn} and skips.')
        if winner is not None:
            self.end_game(winner)
        else:
            self.after_human()

    def after_human(self):
        self.render()
        self.later(self.pace_ms(), self.advance_bots)

    def advance_bots(self):
        if self.finished or self.busy or self.game.current == HUMAN:
            self.render()
            return
        self.busy = True
        self.render()
        self.later(self.pace_ms(), self.prepare_bot)

    def prepare_bot(self):
        if self.finished or not self.busy or self.game.current == HUMAN:
            return
        g = self.game
        pid = g.current
        legal = g.legal_indices(pid)
        if not legal:
            g.turns += 1
            prev_color = g.active_color
            drawn = g.draw_one(pid)
            if drawn is None:
                self.log(f'{self.player_name(pid)} passes (no draw cards).')
                self.move_name = f'{self.player_name(pid)} passes'
                g.current = g.advance(pid)
                self.bot_finished(None)
                return
            g.tracker.draw(pid, 1, forced_color=prev_color)
            self.log(f'{self.player_name(pid)} draws a card.')
            self.move_name = f'{self.player_name(pid)} draws'
            newest = len(g.hands[pid])-1
            if newest not in g.legal_indices(pid):
                g.current = g.advance(pid)
                self.bot_finished(None)
                return
            legal = [newest]
        else:
            g.turns += 1

        if pid == 0 and (len(legal) > 1 or
                         any(g.hands[pid][idx].kind in WILDS for idx in legal)):
            # Simulate in a worker thread, never block Tk's event loop.
            # GUI inputs and animation remain responsive during calculations.
            snapshot = g.clone(seed=self.seed+g.turns)
            local_solver = self.solver
            token = self.game_id
            q = self.bot_queue
            def compute():
                output = io.StringIO()
                try:
                    with contextlib.redirect_stdout(output):
                        result = local_solver.monte_carlo_choice(snapshot, legal, verbose=False)
                    q.put((token, pid, result, list(local_solver.last_analysis), None))
                except Exception as exc:
                    q.put((token, pid, None, [], str(exc)))
            self.bot_thread_active = True
            Thread(target=compute, daemon=True).start()
            self.poll_bot()
        else:
            if pid == 0:
                idx, color = self.solver.heuristic_choice(g, legal)
            else:
                idx = g.rng.choice(legal)
                card = g.hands[pid][idx]
                color = g.rng.choice(COLORS) if card.kind in WILDS else card.color
            self.later(400, lambda: self.commit_bot(pid, idx, color))

    def poll_bot(self):
        try:
            token, pid, result, report, error = self.bot_queue.get_nowait()
        except Empty:
            self.later(75, self.poll_bot)
            return
        if token != self.game_id:
            self.later(75, self.poll_bot)
            return
        self.bot_thread_active = False
        if error:
            self.busy = False
            self.log('Monte Carlo evaluation failed: ' + error)
            # Fallback to a legal move without closing the game.
            legal = self.game.legal_indices(pid)
            idx = legal[0]
            card = self.game.hands[pid][idx]
            color = self.game.rng.choice(COLORS) if card.kind in WILDS else card.color
            self.later(300, lambda: self.commit_bot(pid, idx, color))
            return
        idx, color = result
        selected_card = self.game.hands[pid][idx]
        self.show_ai_analysis(selected_card, color, report)
        self.log(f'AI selected {selected_card} → {color} after {len(report)} candidate evaluations.')
        self.later(350, lambda: self.commit_bot(pid, idx, color))

    def commit_bot(self, pid, idx, color):
        if self.finished or self.game.current != pid:
            return
        g = self.game
        if pid == 0 and not self.bot_thread_active:
            # Keep the detailed multi-action report already displayed.
            if len(g.legal_indices(pid)) == 1:
                self.set_analysis(
                    f'MONTE CARLO AI chose {label_card(g.hands[pid][idx])} → {color.upper()}.\n'
                    'Only one legal card was available, so no Monte Carlo comparison was needed.'
                )
        card, drawn, winner = g.play(pid, idx, color)
        self.log(f'{self.player_name(pid)} plays {card} · {g.active_color}.')
        self.move_name = f'{self.player_name(pid)} plays {label_card(card)}'
        if drawn:
            target = g.advance(pid)
            self.log(f'{self.player_name(target)} draws {drawn} and skips.')
        self.bot_finished(winner)

    def bot_finished(self, winner):
        self.busy = False
        if winner is not None:
            self.end_game(winner)
            return
        self.render()
        if self.game.current != HUMAN:
            self.later(self.pace_ms(), self.advance_bots)

    def end_game(self, winner):
        self.finished = True
        self.busy = False
        self.winner = winner
        self.move_name = 'Round finished'
        self.log('')
        self.log('★ GAME OVER ★')
        self.log(f'WINNER: {self.player_name(winner)} after {self.game.turns} turns.')
        self.log('The result will stay visible until you choose New Game / Play Again.')
        # Preserve the AI's last move analysis after the round ends.
        self.render()
        self.show_fullscreen_winner()
        self.start_confetti()


if __name__ == '__main__':
    root = tk.Tk()
    UnoTabletop(root)
    root.mainloop()
