"""Recalculate the tables and charts from the CSV files in data/.

Python 3.9 or later, standard library only. No network and no GPU needed.

  python3 analyze.py            print all tables
  python3 analyze.py --check    also compare blocks.csv, charts and checksums
  python3 analyze.py --render   write the SVG charts again

Tables show the mean of three blocks with its 95% interval in brackets (Student t). If a value rests on fewer blocks,
the number of blocks follows. A table or chart is left out as long as its measurement isn't in data/.
"""
import csv
import hashlib
import math
import sys
from collections import namedtuple
from pathlib import Path
from statistics import fmean, median, variance
from xml.sax.saxutils import escape

BASE = Path(__file__).resolve().parent
QWEN, LLAMA = 'Qwen3.6-27B', 'Llama-3.3-70B'
LOADS = (1, 4, 8)
BLOCKS = ('B01', 'B02', 'B03')
COPIES = ('default', 'cache off', 'both off')
T_975 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764}  # Student t for a 95% interval, by degrees of freedom
IDLE_W = 100  # a card counts as almost idle below this power
LABEL = {'default': 'default settings', 'cache off': 'cache off', 'both off': 'both copies off'}
SHARED, LONG = 'shared system prompt', 'answers of 1,000 tokens'  # the two situations in variants.csv
SWITCHES = ('By default, llama-server copies model states to system memory while the GPUs wait.',
            'Cache off: --cache-ram 0. Both copies off: --cache-ram 0 --ctx-checkpoints 0.')

# One configuration at one load. Most values below are stored under this key
Setup = namedtuple('Setup', 'run layout copies clients slots model', defaults=(8, QWEN))


# --- Data -------------------------------------------------------------------

def read(name):
    path = BASE / 'data' / name
    if not path.is_file():
        return []
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def group(name, key, value):
    """The rows of a CSV file as {key: {block: [value, ...]}}."""
    result = {}
    for r in read(name):
        result.setdefault(key(r), {}).setdefault(r['block'], []).append(value(r))
    return result


def setup_of(r):
    return Setup(r['run'], r['layout'], r['copies'], int(r.get('clients', 8)), int(r['slots']), r.get('model', QWEN))


def request(r):
    admitted, first, mark, complete = (float(r[name]) / 1000 for name in ('wave_admitted_ms', 'first_ms', 'mark_ms', 'complete_ms'))
    return {'server': r['server'], 'wave': int(r['wave']), 'size': int(r['wave_size']), 'sent': float(r['sent_s']), 'admitted': admitted, 'first': first,
            'mark': mark, 'mark_tokens': int(r['mark_tokens']), 'complete': complete, 'tokens': int(r['output_tokens'])}


def summary(rows):
    """Output tokens per second of all clients together, median first token and median time to a complete answer."""
    wall = max(r['sent'] + r['complete'] for r in rows) - min(r['sent'] for r in rows)
    return {'rows': rows, 'output': sum(r['tokens'] for r in rows) / wall,
            'first': median(r['first'] for r in rows), 'complete': median(r['complete'] for r in rows)}


def measure(rows):
    """Values of one level. In the first wave, all clients send their request at the same time."""
    first_wave = [r for r in rows if r['wave'] == 1]
    return {**summary(rows), 'wave_first': median(r['first'] for r in first_wave),
            'wave_last': max(r['sent'] + r['first'] for r in first_wave) - min(r['sent'] for r in rows)}


class Data:
    """The CSV files. levels[setup][block] holds the requests of one level and the values calculated from them."""

    def __init__(self):
        self.levels = {s: {b: measure(rows) for b, rows in blocks.items()} for s, blocks in group('requests.csv', setup_of, request).items()}
        self.blocks = {(setup_of(r), r['block']): r for r in read('blocks.csv')}
        self.version = {r['run']: r['llama_cpp'] for r in self.blocks.values()}
        for (setup, block), r in self.blocks.items():
            level = self.levels[setup][block]
            level['power'] = float(r['power_w'])
            level['joules'] = level['power'] / level['output']
        self.power = group('power.csv', setup_of, lambda r: (float(r['seconds']), int(r['card_a_w']), int(r['card_b_w'])))
        self.copies = group('copies.csv', setup_of, lambda r: {k: float(r[k]) for k in ('saves', 'save_s', 'checkpoints', 'checkpoint_s', 'level_s')})
        self.chats = group('chats.csv', lambda r: (r['situation'], r['copies']), lambda r: {
            'question': int(r['question']), 'first': float(r['first_ms']) / 1000, 'complete': float(r['complete_ms']) / 1000,
            'read': int(r['read_tokens']), 'reused': int(r['reused_tokens'])})
        variants = group('variants.csv', lambda r: (r['situation'], int(r['clients']), r['copies']), lambda r: {
            'sent': float(r['sent_s']), 'first': float(r['first_ms']) / 1000, 'complete': float(r['complete_ms']) / 1000,
            'read': int(r['read_tokens']), 'reused': int(r['reused_tokens']), 'tokens': int(r['output_tokens'])})
        self.variants = {key: {b: summary(rows) for b, rows in blocks.items()} for key, blocks in variants.items()}
        self.memory = group('memory.csv', lambda r: (r['run'], r['layout'], r['copies'], r['server']), lambda r: {
            'seconds': float(r['seconds']), 'own': float(r['anonymous_mib']) + float(r['shared_mib'])})

    def find(self, layout, copies, clients, *runs):
        """The configuration in the first of these runs that measured it at this load, or None."""
        slots = 4 if layout == 'two servers' else 8
        return next((s for s in (Setup(run, layout, copies, clients, slots) for run in runs) if s in self.levels), None)


# --- Statistics -------------------------------------------------------------

def interval(values):
    """Mean, half-width of the 95% interval, number of blocks. A single block has no interval."""
    values = list(values)
    n = len(values)
    return fmean(values) if n else None, T_975[n - 1] * math.sqrt(variance(values) / n) if n > 1 else None, n


def student_t(df):
    """Interpolated in 1/df between whole degrees of freedom. With three blocks on each side, that is at most 2% too high."""
    low = min(int(df), 3)
    share = (1 / df - 1 / (low + 1)) / (1 / low - 1 / (low + 1))
    return T_975[low + 1] + share * (T_975[low] - T_975[low + 1])


def compare(new, old, paired, percent):
    """Difference between two configurations, given as {block: value}. Returns the same as interval().

    Within one run, blocks are compared in pairs. Between two runs, the blocks are independent (Welch interval).
    """
    if paired:
        blocks = sorted(new.keys() & old.keys())
        return interval([(new[b] / old[b] - 1) * 100 if percent else new[b] - old[b] for b in blocks])
    a, b, n = fmean(new.values()), fmean(old.values()), min(len(new), len(old))
    difference = (a / b - 1) * 100 if percent else a - b
    if n < 2:
        return difference, None, n
    x, y = (variance(v.values()) / len(v) for v in (new, old))
    if percent:  # the spread of the ratio a / b
        x, y = x * (100 / b) ** 2, y * (100 * a / b ** 2) ** 2
    df = (x + y) ** 2 / (x ** 2 / (len(new) - 1) + y ** 2 / (len(old) - 1))
    return difference, student_t(df) * math.sqrt(x + y), n


def show(result, digits=2, unit='', sign=''):
    mean, half, n = result
    if not n:  # no common block
        return '-'
    number = lambda x: f'{round(x, digits) + 0:{sign}.{digits}f}'  # + 0 turns -0.0 into 0.0
    text = number(mean) + unit + ('' if half is None else f' [{number(mean - half)}, {number(mean + half)}]')
    return text + (f' ({n} block{"s" if n > 1 else ""})' if n < 3 else '')


def values(level, name):
    return {block: v[name] for block, v in level.items()}


def mean_of(level, name):
    return fmean(values(level, name).values())


def cell(level, name, digits=2):
    return show(interval(values(level, name).values()), digits)


def change(d, new, old, name='output', percent=True):
    """Difference between two setups, in per cent or in seconds."""
    result = compare(values(d.levels[new], name), values(d.levels[old], name), new.run == old.run, percent)
    return show(result, 1, '%', '+') if percent else show(result, 2, ' s', '+')


def full_waves(rows, clients):
    """Requests that were sent together with all other clients. With two servers, waves are counted per server."""
    servers = len({r['server'] for r in rows})
    return [r for r in rows if r['size'] == clients // servers]


def idle_spans(readings, start, end):
    """Periods between start and end in which each card stays below IDLE_W. A reading covers half the time to its neighbours."""
    spans = []
    for (before, _, _), (t, a, b), (after, _, _) in zip(readings, readings[1:], readings[2:]):
        lo, hi = max((before + t) / 2, start), min((t + after) / 2, end)
        if hi > lo and max(a, b) < IDLE_W:
            if spans and spans[-1][1] == lo:
                spans[-1][1] = hi
            else:
                spans.append([lo, hi])
    return spans


def idle_time(d, setup):
    """Per block: seconds with both cards almost idle until all requests of the first wave have a first token."""
    return {b: sum(hi - lo for lo, hi in idle_spans(d.power[setup][b], 0, v['wave_last'])) for b, v in d.levels[setup].items()}


def pace(level, clients):
    """Per block: milliseconds per token after the progress mark. Requests that new arrivals held up before their end don't count.

    Answers that end in the same step reach their clients within milliseconds, and the first of these clients may already have sent its
    next request. A new request in the last 0.02 seconds therefore doesn't count as an arrival.
    """
    result = {}
    for block, v in level.items():
        steps = [(r['complete'] - r['mark']) / (r['tokens'] - r['mark_tokens']) * 1000 for r in full_waves(v['rows'], clients)
                 if not any(r['sent'] + r['mark'] < x['sent'] < r['sent'] + r['complete'] - 0.02
                            for x in v['rows'] if x['server'] == r['server'])]
        if steps:
            result[block] = median(steps)
    return result


def break_even(layer, tensor):
    """Answer length from which tensor split completes sooner, or None if it takes more than the 200 tokens that were measured.

    Straight lines through three measured points per split mode: first token, progress mark, last token.
    """
    def seconds(rows, n):
        points = [(1, 'first'), (median(r['mark_tokens'] for r in rows), 'mark'), (200, 'complete')]
        (a, start), (b, end) = points[:2] if n <= points[1][0] else points[1:]
        t1, t2 = (median(r[name] for r in rows) for name in (start, end))
        return t1 + (t2 - t1) * (n - a) / (b - a)
    lead = [seconds(layer, n) - seconds(tensor, n) for n in range(1, 201)]
    if lead[0] >= 0:
        return 1
    return next((n + before / (before - now) for n, (before, now) in enumerate(zip(lead, lead[1:]), 1) if now >= 0), None)


# --- Tables -----------------------------------------------------------------
# Each function prints one table. It returns False if there is nothing to print.

STEPS = (('october', 'default'), ('december-0.6.0', 'default'), ('december-0.6.0', 'both off'),
         ('december', 'default'), ('december', 'cache off'), ('december', 'both off'))


def header(*columns):
    """Print the names of the columns, given with their widths. Return a function that prints a row below them."""
    def line(*cells):
        print('   ' + '  '.join(f'{c:{width}}' for c, (_, width) in zip(cells, columns)).rstrip())
    line(*(name for name, _ in columns))
    return line


def table_steps(d):
    print('1. Eight clients, step by step (gain: output against October with the same split mode)')
    line = header(('', 12), ('version', 7), ('copies', 9), ('measured', 9), ('output tokens/s', 24), ('first token, 1st wave s', 23), ('complete answer s', 22), ('gain', 26))
    for layout in ('tensor split', 'layer split'):
        for run, copies in STEPS:
            s, base = Setup(run, layout, copies, 8), Setup('october', layout, 'default', 8)
            if s in d.levels:
                v = d.levels[s]
                line(layout, d.version[run], copies, 'October' if run == 'october' else 'December', cell(v, 'output'), cell(v, 'wave_first'), cell(v, 'complete'),
                     '' if s == base else change(d, s, base))
    line = header(('output compared', 65), *((f'{c} client' + 's' * (c > 1), 25) for c in LOADS))
    pairs = [(f'October to 1.2.0 with both copies off, {layout}', ('december', layout, 'both off'), ('october', layout, 'default')) for layout in ('tensor split', 'layer split')]
    pairs += [(f'tensor against layer split, {d.version[run]} in {"October" if run == "october" else "December"}, {LABEL[copies]}',
               (run, 'tensor split', copies), (run, 'layer split', copies)) for run, copies in STEPS if Setup(run, 'tensor split', copies, 8) in d.levels]
    for name, new, old in pairs:
        line(name, *(change(d, Setup(*new, c), Setup(*old, c)) for c in LOADS))


def table_all(d):
    print(f'2. All configurations, {QWEN}. First token: median of all requests, and of the first wave')
    line = header(('run', 14), ('layout', 12), ('copies', 9), ('slots', 5), ('clients', 7), ('output tokens/s', 24), ('first token s', 21), ('1st wave s', 20),
                  ('complete answer s', 22), ('both cards W', 18), ('J per output token', 22))
    for s, v in d.levels.items():
        if s.model == QWEN:
            line(s.run, s.layout, s.copies, s.slots, s.clients, cell(v, 'output'), cell(v, 'first'), cell(v, 'wave_first'),
                 cell(v, 'complete'), cell(v, 'power', 0), cell(v, 'joules'))


def print_changes(d, pairs):
    """One line per split mode, load and pair. A pair is a name, the new and the old run, each with its setting for the copies."""
    line = header(('', 12), ('clients', 7), ('what changes', 25), ('before', 6), ('after', 6), ('output', 25), ('first token, 1st wave', 26), ('complete answer', 26))
    for layout in ('tensor split', 'layer split'):
        for c in LOADS:
            for name, *sides in pairs:
                new, old = (Setup(run, layout, copies, c) for run, copies in sides)
                if new in d.levels and old in d.levels:
                    line(layout, c, name, *(f'{mean_of(d.levels[s], "output"):.2f}' for s in (old, new)), change(d, new, old),
                         change(d, new, old, 'wave_first', False), change(d, new, old, 'complete', False))


def table_repeat(d):
    if 'december-0.6.0' not in d.version:
        return False
    print('3. How well results repeat: version 0.6.0 with default settings in October (before) and in December (after)')
    print_changes(d, [('October to December', ('december-0.6.0', 'default'), ('october', 'default'))])


def table_changes(d):
    print('4. What the update changes and what the two flags change (in brackets: what stays the same)')
    print('   Update: 1.2.0 against 0.6.0 on the same day. Copies off: against default settings of the same version, paired by block')
    pairs = [(f'update ({LABEL[c]})', ('december', c), ('december-0.6.0', c)) for c in ('default', 'both off')]
    pairs += [(f'{LABEL[c]} ({version})', (run, c), (run, 'default')) for version, run in (('0.6.0', 'december-0.6.0'), ('1.2.0', 'december')) for c in COPIES[1:]]
    pairs.append(('update and both copies off', ('december', 'both off'), ('december-0.6.0', 'default')))
    print_changes(d, pairs)


def table_cards(d):
    print('5. One card or two, version 1.2.0 (last column: output against one card with the same settings)')
    line = header(('copies', 9), ('clients', 7), ('layout', 12), ('run', 12), ('output tokens/s', 24), ('complete answer s', 22), ('J per output token', 21), ('against one card', 32))
    for copies in ('default', 'both off'):
        for c in LOADS:
            one = d.find('one card', copies, c, 'december', 'follow-ups')
            for layout in ('one card', 'layer split', 'tensor split', 'two servers') if one else ():
                s = d.find(layout, copies, c, one.run, 'december', 'two-servers')
                if s:
                    v = d.levels[s]
                    line(copies, c, layout, s.run, cell(v, 'output'), cell(v, 'complete'), cell(v, 'joules'),
                         '' if s == one else change(d, s, one) + ('' if s.run == one.run else ', unpaired'))
        two, half = d.find('two servers', copies, 8, 'two-servers'), d.find('one card', copies, 4, 'december', 'follow-ups')
        if two and half:
            print(f'   {copies}: two servers with eight clients {mean_of(d.levels[two], "output"):.2f}, '
                  f'twice one card with four clients {2 * mean_of(d.levels[half], "output"):.2f}')
        pairs = [(c, d.find('two servers', copies, c, 'two-servers'), d.find('tensor split', copies, c, 'december')) for c in LOADS]
        pairs = [f'{c} clients {change(d, two, tensor)}' for c, two, tensor in pairs if two and tensor]
        if pairs:
            print(f'   {copies}: two servers against tensor split in the run december, ' + ', '.join(pairs) + ', unpaired')


def table_first_wave(d):
    print('6. The first eight requests arrive together: seconds until the first token')
    print(f'   Almost idle: seconds with each card below {IDLE_W} W until all eight requests have a first token')
    line = header(('run', 14), ('layout', 12), ('copies', 9), ('slots', 5), ('median', 20), ('last', 20), ('almost idle', 20), ('share', 5))
    for s, v in d.levels.items():
        if s.clients == 8 and s.model == QWEN:
            idle = idle_time(d, s)
            line(s.run, s.layout, s.copies, s.slots, cell(v, 'wave_first'), cell(v, 'wave_last'), show(interval(idle.values())),
                 f'{fmean(idle[b] / v[b]["wave_last"] for b in v):.0%}')
    waves = [sorted(r['first'] for r in v['rows'] if r['wave'] == 1) for v in d.levels[Setup('december', 'tensor split', 'default', 8, 4)].values()]
    print('   With four slots, the median lies between two groups: four first tokens after about {:.1f} s, four after about {:.1f} s'.format(
        *(fmean(fmean(w[half]) for w in waves) for half in (slice(4), slice(4, 8)))))


def table_copies(d):
    if not d.copies:
        return False
    print('7. Copies of model state according to the server log: number per level, milliseconds each, share of the level')
    line = header(('run', 14), ('layout', 12), ('copies', 9), ('slots', 5), ('clients', 7), ('saves', 5), ('ms', 4), ('checkpoints', 11), ('ms', 4),
                  ('saves %', 7), ('checkpoints %', 13), ('both %', 24))
    none = []
    for s, blocks in d.copies.items():
        cells, shares, servers = [], [], 2 if s.layout == 'two servers' else 1  # copies.csv adds up both servers
        for number, time in (('saves', 'save_s'), ('checkpoints', 'checkpoint_s')):
            count, seconds = (sum(v[0][name] for v in blocks.values()) for name in (number, time))
            cells += [f'{count / len(blocks):.1f}', f'{seconds / count * 1000:.0f}' if count else '-']
            shares.append([v[0][time] / v[0]['level_s'] / servers * 100 for v in blocks.values()])
        if any(map(any, shares)):
            line(s.run, s.layout, s.copies, s.slots, s.clients, *cells, *(f'{fmean(x):.1f}' for x in shares), show(interval(map(sum, zip(*shares))), 1))
        else:
            none.append(f'{s.copies} ({s.run})')
    print('   Neither saves nor checkpoints in the log: ' + ', '.join(dict.fromkeys(none)))


def table_pace(d):
    print('8. Pace of generation: milliseconds per token of one answer after the progress mark (full waves only)')
    line = header(('version', 7), ('run', 14), ('layout', 12), ('copies', 9), ('slots', 5), ('1 client', 22), ('4 clients', 22), ('8 clients', 22))
    for s in dict.fromkeys(s._replace(clients=0) for s in d.levels if s.model == QWEN):
        cells = [show(interval(pace(d.levels[x], x.clients).values())) if x in d.levels else '-' for x in (s._replace(clients=c) for c in LOADS)]
        line(d.version[s.run], s.run, s.layout, s.copies, s.slots, *cells)


def table_slots(d):
    print('9. Eight clients on a server with eight or with four slots (tensor split, default settings, version 1.2.0)')
    eight, four = (Setup('december', 'tensor split', 'default', 8, n) for n in (8, 4))
    line = header(('', 39), ('eight slots', 29), ('four slots', 29), ('difference', 26))
    for title, name, percent in (('output tokens/s', 'output', True), ('complete answer s', 'complete', False), ('J per output token', 'joules', True)):
        line(f'constant load, {title}', cell(d.levels[eight], name), cell(d.levels[four], name), change(d, four, eight, name, percent))
    ends = [{b: sorted(r['sent'] + r['complete'] for r in v['rows'] if r['wave'] == 1) for b, v in d.levels[s].items()} for s in (eight, four)]
    for title, pick in (('mean of eight answers s', fmean), ('fourth answer s', lambda x: x[3]), ('last answer s', max)):
        cells = [{b: pick(x) for b, x in e.items()} for e in ends]
        line(f'burst of eight, {title}', *(' '.join(f'{b} {x:.2f}' for b, x in c.items()) for c in cells), show(compare(cells[1], cells[0], True, False), 2, ' s', '+'))
    held = ', '.join(b for b, x in ends[0].items() if x[-1] - x[0] > 1)
    print(f'   With eight slots, later requests held up the second half of the burst in {held}. Otherwise all eight end shortly after the fourth.')


def table_followups(d):
    if not d.chats:
        return False
    print('10. Follow-up questions (tensor split, version 1.2.0): median of each block, slowest first token, tokens read and reused')
    line = header(('', 32), ('question', 8), ('copies', 9), ('first token s', 20), ('against default', 26), ('slowest', 7), ('complete answer s', 22),
                  ('read', 5), ('reused', 6), ('without reuse', 13))
    for situation in dict.fromkeys(s for s, _ in d.chats):
        for question in (1, 2, 3):
            first = {}
            for copies in COPIES:
                blocks = {b: [r for r in rows if r['question'] == question] for b, rows in d.chats.get((situation, copies), {}).items()}
                rows = [r for x in blocks.values() for r in x]
                if rows:
                    first[copies] = {b: median(r['first'] for r in x) for b, x in blocks.items()}
                    line(situation, question, copies, show(interval(first[copies].values())),
                         '' if copies == 'default' else show(compare(first[copies], first.get('default', {}), True, False), 2, ' s', '+'),
                         f'{fmean(max(r["first"] for r in x) for x in blocks.values()):.2f}', show(interval(median(r['complete'] for r in x) for x in blocks.values())),
                         f'{median(r["read"] for r in rows):.0f}', f'{median(r["reused"] for r in rows):.0f}', f'{sum(not r["reused"] for r in rows)} of {len(rows)}')
    for copies in COPIES:
        for name, hit in (('with', True), ('without', False)):
            first = [r['first'] for x in d.chats.get(('16 chats on 8 slots', copies), {}).values() for r in x if r['question'] == 2 and bool(r['reused']) == hit]
            if first:
                print(f'   16 chats on 8 slots, second question, {copies:9} {len(first):2} {name:7} reuse, median first token {median(first):.2f} s')


def table_memory(d):
    if not d.memory:
        return False
    print('11. Host memory of llama-server in MiB, from second 25 of a session to its last answer')
    print('   By default, saved states fill up to 8,192 MiB of prompt cache and up to 32 checkpoints per slot, and memory rises and falls with them.')
    print('   These are anonymous and shared memory, without the mapped model file. The growth only shows a trend if both copies are off')
    line = header(('run', 14), ('layout', 12), ('copies', 9), ('server', 6), ('minutes', 7), ('start', 5), ('peak', 5), ('end', 5), ('growth per minute', 22), ('growth per 1,000 output tokens', 30))
    for (run, layout, copies, server), blocks in d.memory.items():
        minutes, own, per_minute, per_token = [], [], [], []
        for b, records in blocks.items():
            records = [r for r in records if r['seconds'] >= 25]
            if len(records) < 2:
                continue
            start, end = records[0], records[-1]
            growth, answers = end['own'] - start['own'], 0  # in answers of 200 tokens
            for s, level in d.levels.items():
                if s[:3] == (run, layout, copies) and b in level:  # before each level, every client sent one more request
                    answers += sum(r['server'] == server for r in level[b]['rows']) * (1 + s.clients / len(level[b]['rows']))
            if (run, layout) == ('follow-ups', 'tensor split'):
                answers += sum(len(x.get(b, ())) for (_, c), x in d.chats.items() if c == copies)
            if run == 'variants':
                answers += sum(sum(r['tokens'] for r in x[b]['rows']) / 200 + clients for (_, clients, c), x in d.variants.items() if c == copies and b in x)
            minutes.append((end['seconds'] - start['seconds']) / 60)
            own.append((start['own'], max(r['own'] for r in records), end['own']))
            per_minute.append(growth / minutes[-1])
            per_token.append(growth / (answers * 200) * 1000)
        if minutes:
            line(run, layout, copies, server, f'{fmean(minutes):.1f}', *(f'{fmean(x):.0f}' for x in zip(*own)), show(interval(per_minute), 1), show(interval(per_token), 1))


def table_break_even(d, number='12. ', model=QWEN):
    print(f'{number}Answer length from which tensor split completes sooner than layer split (output tokens, full waves only, no mean if its interval includes zero)')
    line = header(('version', 7), ('run', 14), ('copies', 9), ('clients', 7), *((b, 14) for b in BLOCKS), ('mean', 14))
    for run in ('october', 'december-0.6.0', 'december'):
        for copies in ('default', 'both off'):
            for c in LOADS:
                layer, tensor = (d.levels.get(Setup(run, layout, copies, c, 8, model), {}) for layout in ('layer split', 'tensor split'))
                n = {b: break_even(full_waves(layer[b]['rows'], c), full_waves(tensor[b]['rows'], c)) for b in BLOCKS if b in layer and b in tensor}
                if n:
                    cells = ['-' if b not in n else 'more than 200' if n[b] is None else 'from the start' if n[b] == 1 else f'{n[b]:.0f}' for b in BLOCKS]
                    result = interval(n.values()) if None not in n.values() and min(n.values()) > 1 else None
                    line(d.version[run], run, copies, c, *cells, show(result, 0) if result and (result[1] or 0) < result[0] else '')


def table_wave_break(d):
    print('13. How requests arrived with eight clients in October (wave sizes and median first token of each block)')
    line = header(('', 14), ('', 12), *((b, 18) for b in BLOCKS))
    for model in (QWEN, LLAMA):
        for layout in ('layer split', 'tensor split'):
            cells = []
            for v in d.levels[Setup('october', layout, 'default', 8, 8, model)].values():
                size = {r['wave']: r['size'] for r in v['rows']}
                cells.append('+'.join(str(size[w]) for w in sorted(size)) + f'  {v["first"]:.2f} s')
            line(model, layout, *cells)
    rows = d.levels[Setup('october', 'tensor split', 'default', 8)]['B01']['rows']
    ends = sorted(r['sent'] + r['complete'] for r in rows if r['wave'] == 1)
    print(f'   {QWEN}, tensor split, B01: four of the first eight answers are complete after {ends[3]:.2f} s, the other four {ends[4] - ends[3]:.2f} s later')


def table_llama(d):
    print('14. Llama 3.3 70B in October, one request at a time, and Resizable BAR')
    line = header((LLAMA, 13), ('clients', 7), ('output tokens/s', 22), ('first token s', 20), ('1st wave s', 20), ('complete answer s', 22), ('both cards W', 16), ('J per output token', 18))
    for s, v in d.levels.items():
        if s.model == LLAMA:
            line(s.layout, s.clients, cell(v, 'output'), cell(v, 'first'), cell(v, 'wave_first'), cell(v, 'complete'), cell(v, 'power', 0), cell(v, 'joules', 1))
    layer, tensor = (Setup('october', x, 'default', 8, 8, LLAMA) for x in ('layer split', 'tensor split'))
    print(f'   Tensor split against layer split with eight clients: output {change(d, tensor, layer)}, first token in the first wave '
          f'{change(d, tensor, layer, "wave_first", False)}, complete answer {change(d, tensor, layer, "complete", False)}')
    table_break_even(d, '   ', LLAMA)

    print('   One request at a time, llama-bench, version 0.6.0, tokens per second')
    speeds = group('single-stream.csv', lambda r: (r['run'], r['model'], r['configuration'], r['phase'], int(r['tokens']), int(r['context_tokens'])),
                   lambda r: float(r['tokens_per_second']))
    speed = {key: fmean(x for v in blocks.values() for x in v) for key, blocks in speeds.items()}
    one, two = ('one card (A)', 'one card (B)'), ('two cards, layer', 'two cards, tensor')
    line = header(('', 14), ('', 17), ('generation', 10), ('prompt of 512', 13), ('prompt of 2048', 14))
    for model, names in ((QWEN, one + two), (LLAMA, two)):
        for name in names:
            line(model, name, f'{speed["v9", model, name, "generation", 128, 0]:.2f}', *(f'{speed["v9", model, name, "prompt", n, 0]:.1f}' for n in (512, 2048)))
    base = fmean(speed['v9', QWEN, name, 'generation', 128, 0] for name in one)
    print(f'   {QWEN}, two cards against one: ' + ', '.join(f'{name[11:]} split {speed["v9", QWEN, name, "generation", 128, 0] / base - 1:+.0%}' for name in two))
    for size in (8192, 32768):
        wait = [size / speed['v10', LLAMA, name, 'prompt', size, 0] for name in two]
        step = [1 / speed['v10', LLAMA, name, 'generation', 128, size] for name in two]
        print(f'   {LLAMA}, prompt of {size} tokens: estimated break-even {(wait[1] - wait[0]) / (step[0] - step[1]):.0f} output tokens')

    print('   Resizable BAR off and on, one card, Qwen3.6-27B Q6_K, Vulkan (median, tokens per second)')
    line, bar = header(('', 10), *((f'{state}, card {card}', 11) for state in ('off', 'on') for card in 'AB')), read('resizable-bar.csv')
    for phase in ('generation', 'prompt'):
        line(phase, *(format(median(float(r['tokens_per_second']) for r in bar if (r['phase'], r['resizable_bar'], r['card']) == (phase, state, card)), '.1f')
                      for state in ('off', 'on') for card in 'AB'))


def table_variants(d):
    if not d.variants:
        return False
    print('15. Longer answers and a shared system prompt (tensor split, version 1.2.0). First token: median of all requests')
    print('   Shared system prompt: 4,000 tokens plus a question of 100, answers of 200. Answers of 1,000 tokens: prompts of 500, reuse switched off by the client')
    line = header(('', 23), ('clients', 7), ('copies', 9), ('output tokens/s', 24), ('first token s', 26), ('complete answer s', 26), ('read', 5), ('reused', 6), ('without reuse', 13))
    order = sorted(d.variants, key=lambda key: ((SHARED, LONG).index(key[0]), key[1], COPIES.index(key[2])))
    for key in order:
        v = d.variants[key]
        rows = [r for x in v.values() for r in x['rows']]
        line(*key, cell(v, 'output'), cell(v, 'first'), cell(v, 'complete'), f'{median(r["read"] for r in rows):.0f}',
             f'{median(r["reused"] for r in rows):.0f}', f'{sum(not r["reused"] for r in rows)} of {len(rows)}')
    pairs = [(key, (*key[:2], 'default')) for key in order if key[2] != 'default' and (*key[:2], 'default') in d.variants]
    if pairs:
        print('   Difference against default settings, paired by block')
    for new, old in pairs:
        line(*new, *(show(compare(values(d.variants[new], name), values(d.variants[old], name), True, percent), digits, unit, '+')
                     for name, percent, digits, unit in (('output', True, 1, '%'), ('first', False, 2, ' s'), ('complete', False, 2, ' s'))))
    measured = {copies: d.variants[LONG, 8, copies] for copies in COPIES if (LONG, 8, copies) in d.variants}
    if measured:
        print_estimate(d, measured)


def print_estimate(d, measured):
    """Answers of 1,000 tokens, eight clients: measured values against an estimate from answers of 200 tokens."""
    print('   Answers of 1,000 tokens against an estimate from the answers of 200 tokens (unpaired, because the runs differ)')
    print('   Estimate: time to a complete answer plus 800 times the pace in table 8. Its output is 8 times 1,000 tokens in that time')
    line = header(('version', 7), ('run', 8), ('copies', 9), ('complete answer s, estimate', 27), ('measured', 22), ('difference', 24),
                  ('output tokens/s, estimate', 25), ('measured', 24), ('difference', 23))
    estimate = {}
    for run, copies in (('october', 'default'), ('december', 'default'), ('december', 'both off')):
        level = d.levels[Setup(run, 'tensor split', copies, 8)]
        seconds = {b: level[b]['complete'] + 800 * step / 1000 for b, step in pace(level, 8).items()}
        output = estimate[run, copies] = {b: 8000 / x for b, x in seconds.items()}
        v = measured.get(copies) if run == 'december' else None
        line(d.version[run], run, copies, show(interval(seconds.values())), cell(v, 'complete') if v else '-',
             show(compare(values(v, 'complete'), seconds, False, False), 2, ' s', '+') if v else '-', show(interval(output.values())),
             cell(v, 'output') if v else '-', show(compare(values(v, 'output'), output, False, True), 1, '%', '+') if v else '-')
    gain = lambda new, old, paired: show(compare(new, old, paired, True), 1, '%', '+')
    off = estimate['december', 'both off']
    print(f'   Output with both copies off against default settings: estimate {gain(off, estimate["december", "default"], True)}'
          + (f', measured {gain(*(values(measured[c], "output") for c in ("both off", "default")), True)}' if {'both off', 'default'} <= measured.keys() else ''))
    print(f'   Output of version 1.2.0 with both copies off against October: estimate {gain(off, estimate["october", "default"], False)}'
          + (f', measured in December against the estimate for October {gain(values(measured["both off"], "output"), estimate["october", "default"], False)}' if 'both off' in measured else ''))


TABLES = (table_steps, table_all, table_repeat, table_changes, table_cards, table_first_wave, table_copies,
          table_pace, table_slots, table_followups, table_memory, table_break_even, table_wave_break, table_llama, table_variants)


# --- Charts -----------------------------------------------------------------

INK, SOFT, GRID, AXIS, SURFACE = '#191919', '#5f5f5f', '#e7e7e7', '#c2c2c2', '#ffffff'
BASELINE, COLOR = '#8c8c8c', {'default': '#6a4ce2', 'cache off': '#66b873', 'both off': '#008a17'}
SAVE, PROMPT, GENERATE = '#f47230', '#00b894', '#257de0'  # phases of a request. Orange also marks idle time
W, LEFT, RIGHT = 1000, 40, 960


class Svg:
    def __init__(self, h, title, desc):
        self.a = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" role="img" aria-labelledby="title desc">',
                  f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
                  f'<rect width="{W}" height="{h}" fill="{SURFACE}"/>', '<g font-family="Helvetica Neue, Arial, sans-serif">']

    def text(self, x, y, s, size=22, color=INK, bold=False, anchor='start'):
        self.a.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" font-weight="{600 if bold else 400}" text-anchor="{anchor}">{escape(s)}</text>')

    def head(self, title, *lines):
        self.text(LEFT, 58, title, 35, INK, True)
        for i, line in enumerate(lines):
            self.text(LEFT, 96 + i * 30, line, 23, SOFT)

    def notes(self, y, *lines):
        for i, line in enumerate(lines):
            self.text(LEFT, y + i * 28, line, 20, SOFT)

    def rect(self, x, y, w, h, color, r=0, opacity=1):
        if w > 0:
            self.a.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}"' + (f' rx="{r}"' if r else '') + (f' fill-opacity="{opacity}"' if opacity < 1 else '') + '/>')

    def line(self, x1, y1, x2, y2, color, width=1, dash=''):
        self.a.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"' + (f' stroke-dasharray="{dash}"' if dash else '') + '/>')

    def path(self, points, color, width=2.5):
        self.a.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in points)}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>')

    def dot(self, x, y, color, r=9, hollow=False):
        self.a.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" stroke="{SURFACE}" stroke-width="3"/>')
        if hollow:
            self.a.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r / 2}" fill="{SURFACE}"/>')

    def legend(self, y, *items):
        x = LEFT
        for name, color in items:
            self.rect(x, y - 17, 20, 20, color, 4)
            self.text(x + 28, y, name, 22, SOFT)
            x += 28 + len(name) * 10.6 + 34

    def done(self):
        return ('\n'.join(self.a + ['</g></svg>']) + '\n').encode()


def mean_note(levels):
    blocks = {len(level) for level in levels}
    return {(1,): 'Measured once, without repetition.', (2,): 'Mean of two blocks.', (3,): 'Mean of three blocks.'}.get(tuple(blocks), 'Mean of up to three blocks.')


def chart_steps(d):
    groups = {'0.6.0': [('december-0.6.0', c) for c in ('default', 'both off')], '1.2.0': [('december', c) for c in COPIES]}
    groups = {v: [s for s in (Setup(run, 'tensor split', copies, 8) for run, copies in rows) if s in d.levels] for v, rows in groups.items()}
    first, last = d.levels[groups['0.6.0'][0]], d.levels[groups['1.2.0'][-1]]
    rate, time = ([mean_of(v, name) for v in (first, last)] for name in ('output', 'complete'))
    s = Svg(372 + 46 * sum(map(len, groups.values())), 'Throughput and time per answer with eight clients, step by step',
            f'{QWEN} with tensor split and eight clients. Throughput rises from {rate[0]:.1f} tokens per second with llama.cpp 0.6.0 and default settings '
            f'to {rate[1]:.1f} with version 1.2.0 and both copies off. The time per complete answer falls from {time[0]:.1f} to {time[1]:.1f} seconds.')
    s.head(f'Throughput with eight clients: from {rate[0]:.0f} to {rate[1]:.0f} tokens/s',
           f'{QWEN}, tensor split on two Radeon AI PRO R9700 GPUs.', 'Output tokens per second of all clients together. Every answer has 200 tokens.')
    left, y = 236, 138
    for version, setups in groups.items():
        s.text(LEFT, y + 34, f'llama.cpp {version}', 24, INK, True)
        s.line(left - 1, y + 46, left - 1, y + 50 + 46 * len(setups), AXIS)
        for x in setups:
            y += 46
            color, width = COLOR[x.copies], mean_of(d.levels[x], 'output') * 3
            s.text(LEFT, y + 29, LABEL[x.copies], 22, SOFT)
            s.rect(left, y + 8, width, 28, color, 4)
            s.rect(left, y + 8, 6, 28, color)
            value = f'{mean_of(d.levels[x], "output"):.0f}'
            s.text(left + width + 12, y + 30, value, 24, INK, True)
            s.text(left + width + 24 + 13.4 * len(value), y + 30, f'answer in {mean_of(d.levels[x], "complete"):.1f} s', 22, SOFT)
        y += 52
    s.notes(y + 36, *SWITCHES, mean_note(d.levels[x] for setups in groups.values() for x in setups) + ' All values were measured on the same day in December.')
    return s.done()


def chart_clients(d):
    series = (('0.6.0, default settings', 'december-0.6.0', 'tensor split', 'default', BASELINE), ('1.2.0, default settings', 'december', 'tensor split', 'default', COLOR['default']),
              ('1.2.0, both copies off', 'december', 'tensor split', 'both off', COLOR['both off']), ('one GPU, both copies off', 'follow-ups', 'one card', 'both off', COLOR['both off']))
    series = [(label, [d.levels[Setup(run, layout, copies, c)] for c in LOADS], color, layout == 'one card')
              for label, run, layout, copies, color in series if all(Setup(run, layout, copies, c) in d.levels for c in LOADS)]
    s = Svg(1080, 'Throughput and time per answer by number of clients', f'{QWEN} with one, four and eight clients. ' + ' '.join(
        f'{label}: ' + ', '.join(f'{mean_of(v, "output"):.0f}' for v in levels) + ' output tokens per second, a complete answer after '
        + ', '.join(f'{mean_of(v, "complete"):.1f}' for v in levels) + ' seconds.' for label, levels, _, _ in series))
    gain = [(mean_of(series[2][1][i], 'output') / mean_of(series[0][1][i], 'output') - 1) * 100 for i in (0, -1)]
    s.head(f'Throughput: {gain[0]:+.0f}% with one client, {gain[1]:+.0f}% with eight',
           f'{QWEN}, tensor split on two GPUs' + (' or one GPU alone' if series[-1][3] else '') + '. Every answer has 200 tokens.',
           'Gain from llama.cpp 0.6.0 (default settings) to 1.2.0 (both copies off).')
    left, right = 92, 600
    for y0, title, name, top, step, form in ((186, 'Output tokens per second, all clients together', 'output', 175, 50, '{:.0f}'), (590, 'Seconds until one answer is complete', 'complete', 21, 5, '{:.1f} s')):
        s.text(LEFT, y0, title, 24, INK, True)
        base, sy = y0 + 322, 292 / top
        for t in range(0, top + 1, step):
            s.line(left, base - t * sy, right, base - t * sy, GRID if t else AXIS)
            s.text(left - 14, base - t * sy + 8, str(t), 21, SOFT, anchor='end')
        xs = [left + 24 + (c - 1) / 7 * (right - left - 48) for c in LOADS]
        for x, c in zip(xs, LOADS):
            s.text(x, base + 32, f'{c} client' + ('s' if c > 1 else ''), 21, SOFT, anchor='middle')
        curves = [[base - mean_of(v, name) * sy for v in levels] for _, levels, _, _ in series]
        for ys, (_, _, color, hollow) in zip(curves, series):
            for a, b in ((0, 1), (1, 2)):
                s.line(xs[a], ys[a], xs[b], ys[b], color, 4, '1 9' if hollow else '')
            for x, y in zip(xs, ys):
                s.dot(x, y, color, hollow=hollow)
        y = -math.inf
        for end, (label, levels, _, _) in sorted(zip((ys[-1] for ys in curves), series)):
            y = max(end, y + 32)  # labels keep a distance of 32 pixels, a thin line leads to those that had to move
            if y > end:
                s.line(xs[-1] + 14, end, right + 16, y, AXIS, 1.5)
            value = form.format(mean_of(levels[-1], name))
            s.text(right + 24, y + 8, value, 24, INK, True)
            s.text(right + 24 + (56 if name == 'output' else 86), y + 8, label, 22, SOFT)
    once = series[-1][3] and {len(v) for v in series[-1][1]} == {1}
    s.notes(994, SWITCHES[0], 'Both copies off: --cache-ram 0 --ctx-checkpoints 0.', ('Mean of three blocks, one GPU measured once.' if once else mean_note(
        v for _, levels, _, _ in series for v in levels)) + ' Completion time is the median within each block.')
    return s.done()


def servers_load(d):
    """Number of clients for the chart of cards and servers: eight, or four if two servers have fewer than two blocks with eight. 0 without two servers."""
    eight, four = (min(len(d.levels.get(Setup('two-servers', 'two servers', copies, c, 4), ())) for copies in ('default', 'both off')) for c in (8, 4))
    return 8 if eight and eight >= min(2, four) else 4 if four else 0


def chart_cards(d):
    names = {'one card': ('One GPU', ''), 'layer split': ('Two GPUs', 'layer split'), 'tensor split': ('Two GPUs', 'tensor split'), 'two servers': ('Two servers', 'one GPU each')}
    settings, clients = ('default', 'both off'), servers_load(d)
    number, half = {8: ('eight', 'four'), 4: ('four', 'two')}[clients]
    setups = {(x, c): d.find(x, c, clients, 'december', 'follow-ups', 'two-servers') for x in names for c in settings}
    output = {key: mean_of(d.levels[x], 'output') for key, x in setups.items() if x}
    s = Svg(724, f'Throughput with {number} clients on one GPU, on two GPUs and on two servers', f'{QWEN} with llama.cpp 1.2.0 and {number} clients, output tokens per second. ' + ' '.join(
        f'{", ".join(filter(None, name))}: ' + ' and '.join(f'{output[x, c]:.0f} with {LABEL[c]}' for c in settings if (x, c) in output) + '.' for x, name in names.items()))
    lead = [output['two servers', c] / max(output[x, c] for x in ('layer split', 'tensor split')) for c in settings]  # against one server that uses both cards
    title = 'One GPU, two GPUs or two servers'
    if lead[0] > 1.05:
        title = 'Two servers deliver more than one' if lead[1] > 1.05 else 'Two servers or one? It depends on the copies' if lead[1] < 0.95 else 'By default, two servers deliver more than one'
    s.head(title, f'{QWEN}, llama.cpp 1.2.0, {number} clients at once. Every answer has 200 tokens.', 'Output tokens per second of all clients together.')
    s.legend(170, *((LABEL[c], COLOR[c]) for c in settings))
    left, top, scale = 226, 204, 480 / max(output.values())
    s.line(left - 1, top - 4, left - 1, top + 4 * 98 - 28, AXIS)
    for i, (x, (name, detail)) in enumerate(names.items()):
        y = top + i * 98
        s.text(LEFT, y + (30 if detail else 43), name, 23)
        s.text(LEFT, y + 57, detail, 21, SOFT)
        for lane, c in enumerate(settings):
            bar, width = y + lane * 36, output.get((x, c), 0) * scale
            if not width:
                s.text(left + 12, bar + 23, 'not measured', 22, SOFT)
                continue
            s.rect(left, bar, width, 30, COLOR[c], 4)
            s.rect(left, bar, 6, 30, COLOR[c])
            value = f'{output[x, c]:.0f}'
            s.text(left + width + 12, bar + 23, value, 24, INK, True)
            s.text(left + width + 24 + 13.4 * len(value), bar + 23, f'answer in {mean_of(d.levels[setups[x, c]], "complete"):.1f} s', 22, SOFT)
    s.notes(616, SWITCHES[0], 'Both copies off: --cache-ram 0 --ctx-checkpoints 0.', f'Two servers: one llama-server per GPU, each with {half} clients.',
            mean_note(d.levels[x] for x in setups.values() if x) + ' Completion time is the median within each block.')
    return s.done()


def chart_power(d):
    panels = [(Setup('december-0.6.0', 'tensor split', 'default', 8), '0.6.0, default settings', BASELINE)]
    panels += [(Setup('december', 'tensor split', c, 8), f'1.2.0, {LABEL[c]}', COLOR[c]) for c in COPIES]
    idle = [fmean(idle_time(d, setup).values()) for setup, _, _ in panels]
    s = Svg(1258, 'Power of both GPUs while eight requests wait for their first token',
            'Combined power of both GPUs during the first wave of eight requests with tensor split, three blocks each. ' + ' '.join(
                f'{name}: almost idle for {i:.1f} of {mean_of(d.levels[setup], "wave_last"):.1f} seconds.' for (setup, name, _), i in zip(panels, idle)))
    s.head('Without the copies, the GPUs no longer pause', f'{QWEN}, llama.cpp, tensor split. Combined power of both GPUs in watts', 'from the moment eight requests are sent. One line per block.')
    s.rect(LEFT, 151, 20, 20, SAVE, 4, 0.27)
    s.text(LEFT + 28, 168, f'almost idle: each GPU below {IDLE_W} W', 22, SOFT)
    s.line(LEFT + 432, 149, LEFT + 432, 173, INK, 2, '2 6')
    s.text(LEFT + 446, 168, 'all eight requests have a first token', 22, SOFT)
    seconds, height, left = 11, 134, 92
    sx, sy = (RIGHT - left) / seconds, height / 650
    for i, (setup, name, color) in enumerate(panels):
        base, last = 376 + i * 240, mean_of(d.levels[setup], 'wave_last')
        s.text(LEFT, base - height - 22, name, 24, INK, True)
        s.text(RIGHT, base - height - 22, f'all have a first token after {last:.1f} s, ' + (f'almost idle for {idle[i]:.1f} s' if idle[i] > 0.05 else 'never idle'), 22, INK, anchor='end')
        for b, v in d.levels[setup].items():  # one layer per block, so the shade shows how many blocks were idle
            for lo, hi in idle_spans(d.power[setup][b], 0, v['wave_last']):
                s.rect(left + lo * sx, base - height, (hi - lo) * sx, height, SAVE, 0, 0.1)
        for v in (0, 300, 600):
            s.line(left, base - v * sy, RIGHT, base - v * sy, GRID if v else AXIS)
            s.text(left - 12, base - v * sy + 7, str(v), 21, SOFT, anchor='end')
        for t in range(0, seconds + 1, 2):
            s.text(left + t * sx, base + 28, '0 s' if t == 0 else str(t), 21, SOFT, anchor='middle')
        for readings in d.power[setup].values():
            s.path([(left + t * sx, base - (x + y) * sy) for t, x, y in readings if 0 <= t <= seconds], color)
        s.line(left + last * sx, base, left + last * sx, base - height - 6, INK, 2, '2 6')
    s.notes(1174, *SWITCHES, 'About four readings per second. The darker the orange, the more of the three blocks were idle.')
    return s.done()


def chart_followups(d):
    situations = list(dict.fromkeys(s for s, _ in d.chats))
    wait = {key: fmean(median(r['first'] for r in rows if r['question'] > 1) for rows in blocks.values()) for key, blocks in d.chats.items()}
    s = Svg(358 + 84 * len(situations), 'Time to first token of follow-up questions',
            'Median time to the first token of follow-up questions with default settings, with the cache off and with both copies off. ' + ' '.join(
                f'{x}: ' + ', '.join(f'{wait[x, c]:.1f}' for c in COPIES if (x, c) in wait) + ' seconds.' for x in situations))
    title = 'How long follow-up questions wait for an answer'
    longer = {x: wait.get((x, 'both off'), math.nan) - wait.get((x, 'default'), math.nan) for x in situations}  # without the copies, in seconds
    many = [v for x, v in longer.items() if x.startswith(('8 chats', '16 chats'))]
    if many and all(v < 0 for v in many) and longer.get('1 long chat, reasoning dropped', 0) > 0:
        title = 'The copies help a long chat but delay many short ones'
    s.head(title, f'{QWEN}, tensor split, llama.cpp 1.2.0. {mean_note(d.chats.values())}', 'Seconds until the first token, median of all follow-up questions.')
    s.legend(170, *((LABEL[c], COLOR[c]) for c in COPIES))
    left, right, top = 290, 880, 204
    bottom, limit = top + 84 * len(situations), math.ceil(max(wait.values()) + 0.2)
    sx = (right - left) / limit
    for t in range(0, limit + 1, 1 if limit <= 6 else 2 if limit <= 12 else 5):
        s.line(left + t * sx, top - 4, left + t * sx, bottom, GRID if t else AXIS)
        s.text(left + t * sx, bottom + 28, '0 s' if t == 0 else str(t), 21, SOFT, anchor='middle')
    for i, name in enumerate(situations):
        y, (chats, _, history) = top + 8 + i * 84, name.partition(', ')
        s.text(LEFT, y + (27 if history else 40), chats, 23)
        s.text(LEFT, y + 53, history, 21, SOFT)
        for lane, c in enumerate(COPIES):  # one bar per setting, always in the same order, so that equal values stay visible
            width = wait.get((name, c), 0) * sx
            s.rect(left, y + lane * 22, width, 16, COLOR[c], 2)
            s.rect(left + width + 6, y + lane * 22 - 2, 46, 20, SURFACE)  # keeps grid lines out of the number
            s.text(left + width + 10, y + lane * 22 + 15, *((f'{wait[name, c]:.1f}', 20) if width else ('not measured', 20, SOFT)))
    s.notes(bottom + 68, *SWITCHES, 'Reasoning dropped: the client leaves out the reasoning, so the history no longer matches the server.')
    return s.done()


def chart_timeline(d):
    s = Svg(1150, 'Request timelines of two benchmark blocks',
            'Qwen3.6-27B with tensor split and eight clients, llama.cpp 0.6.0 in October. In block 2 all eight clients stay in step and the median first token takes 8.31 seconds. In block 1 the clients split into two groups of four after the first wave and the median drops to 4.65 seconds.')
    s.head('Same settings, different waves', 'Qwen3.6-27B, tensor split, eight clients, llama.cpp 0.6.0 in October. One row per request.')
    s.legend(144, ('Saving finished requests', SAVE), ('Prompts and checkpoints', PROMPT), ('Generation', GENERATE))
    scale = (RIGHT - LEFT) / 60
    panels = (('B02', 'Block 2: the clients stay in step', ('The eight requests finish within', '0.1 seconds of each other, so the', 'next eight start together.')),
              ('B01', 'Block 1: two groups of four', ('Four requests finish 3.3 seconds', 'after the others. From here on,', 'only four arrive at a time.')))
    for panel, (block, head, note) in enumerate(panels):
        level = d.levels[Setup('october', 'tensor split', 'default', 8)][block]
        y0, height = 226 + panel * 440, 24 * 14
        s.text(LEFT, y0 - 22, head, 24, INK, True)
        s.text(RIGHT, y0 - 22, f"median first token {level['first']:.2f} s", 23, INK, anchor='end')
        for t in range(0, 61, 10):
            s.line(LEFT + t * scale, y0 - 6, LEFT + t * scale, y0 + height, GRID)
            s.text(LEFT + t * scale, y0 + height + 28, '0 s' if t == 0 else str(t), 21, SOFT, anchor='end' if t == 60 else 'middle' if t else 'start')
        s.rect(LEFT + 34 * scale, y0 - 2, 25.8 * scale, 100, SURFACE)
        for i, line in enumerate(note):
            s.text(LEFT + 34.5 * scale, y0 + 24 + i * 29, line, 22, SOFT)
        for i, r in enumerate(sorted(level['rows'], key=lambda r: (r['wave'], r['first'], r['sent']))):
            y, x = y0 + i * 14, LEFT + r['sent'] * scale
            admitted, first, end = r['admitted'] * scale, r['first'] * scale, r['complete'] * scale
            s.rect(x, y, admitted - 2, 9, SAVE)
            s.rect(x + admitted, y, first - admitted - 2, 9, PROMPT)
            s.rect(x + first, y, end - first - 2, 9, GENERATE)
    s.notes(1086, 'Seconds since the first request of the block. Orange ends when the last request of a wave has', 'a server slot. Slot times come from the server log, which shares its clock with the client.')
    return s.done()


CHARTS = {'steps': chart_steps, 'clients': chart_clients, 'cards': chart_cards, 'power': chart_power, 'follow-ups': chart_followups, 'timeline': chart_timeline}


def charts(d):
    without = {'follow-ups': not d.chats, 'cards': not servers_load(d)}
    return {name: chart(d) for name, chart in CHARTS.items() if not without.get(name)}


# --- Main -------------------------------------------------------------------

def check(d):
    """Compare blocks.csv with the requests, the charts with the data, and every file with its checksum."""
    if d.blocks.keys() != {(s, b) for s, level in d.levels.items() for b in level}:
        raise ValueError('blocks.csv and requests.csv contain different levels')
    for (setup, block), r in d.blocks.items():
        v = d.levels[setup][block]
        for column, value, limit in (('output_tok_s', v['output'], 0.002), ('joules_per_token', v['joules'], 0.002), ('first_ms', v['first'] * 1000, 0.11),
                                     ('first_wave_ms', v['wave_first'] * 1000, 0.11), ('complete_ms', v['complete'] * 1000, 0.11)):
            if abs(value - float(r[column])) > limit:
                raise ValueError(f'blocks.csv does not match requests.csv: {setup}, {block}, {column}')
    for name, svg in charts(d).items():
        if (BASE / 'figures' / f'{name}.svg').read_bytes() != svg:
            raise ValueError(f'{name}.svg differs from the data')
    for line in (BASE / 'SHA256SUMS.txt').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if hashlib.sha256((BASE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Checksum mismatch: {name}')
    print('blocks.csv, charts and checksums match.')


def main():
    d = Data()
    print('Mean of three blocks, 95% interval in brackets. Version: llama.cpp release. Slots: requests a server handles at once.',
          'First wave: the first request of every client, all sent at the same moment.', *SWITCHES, '', sep='\n')
    missing = []
    for number, table in enumerate(TABLES, 1):
        if table(d) is False:
            missing.append(str(number))
        else:
            print()
    if missing:
        print(f'Not printed, because the measurement is not in data/: {", ".join(missing)}')
    if '--render' in sys.argv:
        (BASE / 'figures').mkdir(exist_ok=True)
        for name, svg in charts(d).items():
            (BASE / 'figures' / f'{name}.svg').write_bytes(svg)
    if '--check' in sys.argv:
        check(d)


if __name__ == '__main__':
    main()
