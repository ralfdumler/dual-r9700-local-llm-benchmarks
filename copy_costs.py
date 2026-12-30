#!/usr/bin/env python3
"""Compare what the copies of llama-server cost and what they save.

Start llama-server with default settings for the copies and the additional options -lv 4 --log-file server.log. After a
period of normal use, pass the log to this script:

    python3 copy_costs.py server.log

By default, llama-server saves finished conversations to a prompt cache in system memory. For models that cannot roll
back their state, it also creates checkpoints. The GPUs wait in the meantime. This script adds up that time and compares
it with the prompt tokens that did not have to be read again. It reads one file and sends nothing anywhere. Only its
output is suitable for sharing: the log itself can contain file paths and, in rare cases, parts of prompts or answers.

'Spent' is measured in the log. 'Saved' is an estimate: the reused tokens divided by the reading speed. Every start of the
server overwrites its log, so the file has to be copied before a restart. Several logs can be joined with cat. Tested with
llama.cpp 0.6.0 and 1.2.0, Qwen3.6-27B and two AMD GPUs. Requires Python 3.9 or later and nothing else. MIT License.
"""
import re
import sys
from statistics import median

STAMP = re.compile(r'(\d+)\.(\d\d)\.(\d{3})\.(\d{3}) [A-Z] +(.*)')
SLOT = re.compile(r'id +(\d+) \| task (-?\d+) \| +(.*)')
COLOR = re.compile(r'\x1b\[[\d;]*m')
LONG = 256  # a prompt or group of prompts with fewer new tokens says little about the reading speed


def read(path):
    """Collect saves, checkpoints and reused tokens from one log. All times are in seconds."""
    saves, loads, marks, prompts, spans, level, shared = [], [], [], [], [], None, False
    selected, running, current, loaded, saving, loading, chosen = {}, {}, {}, {}, None, None, None
    clock, shift, timed, held, off, able = 0, 0, False, 0, set(), False
    with open(path, encoding='utf-8', errors='replace') as lines:
        for line in lines:
            if not line.endswith('\n'):  # the log was cut in the middle of a line
                break
            m = STAMP.search(COLOR.sub('', line))
            if not m:
                continue
            now, text = int(m[1]) * 60 + int(m[2]) + int(m[3]) / 1e3 + int(m[4]) / 1e6, m[5]
            if now < clock - 1:  # the server was restarted, and its clock starts at zero again
                shift += clock
                selected, running, current, loaded, saving, loading, chosen, timed = {}, {}, {}, {}, None, None, None, False
            clock = now
            now += shift
            m = re.search(r'verbosity = (\d+)', text)
            if m:
                level = int(m[1])
            shared = shared or "kv_unified = 'true'" in text
            if 'prompt cache is disabled' in text:
                off.add('--cache-ram 0')
            elif 'context checkpoints disabled' in text:
                off.add('--ctx-checkpoints 0')
            elif 'context checkpoints enabled' in text:
                able = True
            # Version 0.6.0 does not print how long a save took, but the next line of the same function shows when it ended.
            if 'saving prompt with length' in text:
                saving = now
            elif 'skipping' in text:
                saving = None
            elif saving is not None and re.search('prompt cache save took|looking for better prompt|cache state:', text):
                saves.append(now - saving)
                saving = None
            m = re.search(r'looking for better prompt, base f_keep = \S+ f_sim = ([\d.]+)', text)
            if m:
                held = float(m[1])  # share of the new prompt that the slot already holds
                held += 0.0005 if held else 0  # the log rounds it to three digits
            m = re.search(r'slot (\d+): prompt cache restore took ([\d.]+) ms', text)
            if m:
                loads.append(float(m[2]) / 1e3)
                loaded[int(m[1])] = held
            # Version 0.6.0 names neither the slot nor the duration of a restore. The slot selected last gets the prompt.
            timed = timed or 'prompt cache save took' in text
            if not timed and 'found better prompt' in text:
                loading = now
            elif 'failed to restore state' in text:
                loading = None
            elif loading is not None and 'cache state:' in text:
                loads.append(now - loading)
                loaded[chosen] = held
                loading = None
            m = SLOT.search(text)
            if not m:
                continue
            slot, text = int(m[1]), m[3]
            prompt = current.get(slot)
            if text.startswith('selected slot'):
                selected[slot], chosen = now, slot
            elif text.startswith('processing task'):
                running[slot] = selected.pop(slot, now)
            elif text.startswith('new prompt'):
                size = int(re.search(r'task\.n_tokens = (\d+)', text)[1])
                current[slot] = {'size': size, 'reused': None, 'source': 'cache' if slot in loaded else 'slot', 'marks': [], 'time': 0,
                                 'held': loaded.pop(slot, 0) * size}
                prompts.append(current[slot])
            elif text.startswith('stop processing'):
                if slot in running:
                    spans.append((running.pop(slot), now))
            elif prompt is None:
                continue
            elif text.startswith('restored context checkpoint'):  # a prompt from the cache can need one of its checkpoints too
                prompt['source'] = {'slot': 'checkpoint', 'cache': 'both'}.get(prompt['source'], prompt['source'])
            elif text.startswith('cached n_tokens ='):
                if prompt['reused'] is None:
                    prompt['reused'], prompt['start'] = int(re.search(r'= (\d+)', text)[1]), now
                    if prompt['source'] == 'both' and prompt['held'] + 1 > prompt['reused']:
                        prompt['source'] = 'checkpoint'  # the slot still held the same text, so the cache saved nothing
                prompt['step'] = now
            elif text.startswith('created context checkpoint'):
                prompt['marks'].append(len(marks))
                marks.append((prompt.get('step', now), now))
            elif text.startswith('prompt eval time'):
                prompt['time'] = float(re.search(r'= *([\d.]+) ms', text)[1]) / 1e3
    # The first checkpoint after a computing step also waits for the GPUs in the log. It counts with the usual duration
    # of those that follow directly.
    follows = [i > 0 and a - marks[i - 1][1] < 0.002 for i, (a, _) in enumerate(marks)]
    lengths = [b - a for a, b in marks]
    usual = median([d for d, f in zip(lengths, follows) if f] or lengths or [0])
    lengths = [d if f else min(d, usual) for d, f in zip(lengths, follows)]
    # Reading speed: prompts that are read at the same time share the GPUs, so they count as one group. The fastest
    # group wins, because everything else in the server can only slow the reading down.
    speed, tokens, start, end, copying = 0, 0, 0, float('-inf'), 0
    for p in sorted((p for p in prompts if p['time'] and 'start' in p), key=lambda p: p['start']):
        if p['start'] >= end:
            tokens, start, end, copying = 0, p['start'], p['start'], 0
        tokens += p['size'] - p['reused']
        end = max(end, p['start'] + p['time'])
        copying += sum(lengths[i] for i in p['marks'])
        if tokens >= LONG and end - start > copying:
            speed = max(speed, tokens / (end - start - copying))
    busy, end = 0, float('-inf')
    for a, b in sorted(spans):  # the time with at least one request in the server
        busy += max(0, b - max(a, end))
        end = max(end, b)
    reused = {s: sum(p['reused'] or 0 for p in prompts if p['source'] == s) for s in ('cache', 'both', 'checkpoint', 'slot')}
    # Checkpoints on but none made: this model can continue from the text its slot still held, so the cache saved only the rest.
    kept = 0 if marks or not able else int(sum(min(p['held'], p['reused'] or 0) for p in prompts if p['source'] == 'cache'))
    reused['cache'], reused['slot'] = reused['cache'] - kept, reused['slot'] + kept
    # In joined logs, a kind of copy counts as off only if none of the servers made it.
    off -= {flag for flag, copies in (('--cache-ram 0', saves), ('--ctx-checkpoints 0', marks)) if copies}
    return {'level': level or (4 if prompts else 3), 'off': off, 'shared': shared, 'requests': len(spans), 'busy': busy, 'speed': speed, 'reused': reused,
            'cache': (len(saves), sum(saves) + sum(loads)), 'checkpoint': (len(marks), sum(lengths))}


def main():
    if len(sys.argv) != 2 or sys.argv[1] in ('-h', '--help'):
        sys.exit(__doc__)
    try:
        r = read(sys.argv[1])
    except OSError as error:
        sys.exit(f'Cannot read the log: {error.strerror}')
    except (TypeError, ValueError):
        sys.exit('This log has a line in an unknown format. The script was tested with llama.cpp 0.6.0 and 1.2.0.')
    if not r['requests'] or r['level'] < 4:
        sys.exit('This log has no finished requests or not enough detail. Start llama-server with -lv 4 --log-file server.log.')
    print(f"{r['requests']:,} requests kept the server busy for {r['busy']:.1f} s.\n")
    if not r['cache'][0] + r['checkpoint'][0]:
        print('This log shows no copies. Only a log with default settings can show whether they would save time.')
        return
    both = r['reused']['both']  # these tokens needed the cache and a checkpoint. The table counts them for the cache
    back = r['reused']['cache'] + both + r['reused']['checkpoint']
    if back and not r['speed']:
        sys.exit(f'No prompt in this log is long enough to measure the reading speed ({LONG} new tokens). Record a longer session.')
    print('                 copies      spent      saved        net')
    total, gain = 0, []
    for source, name, tokens in (('cache', 'prompt cache', r['reused']['cache'] + both), ('checkpoint', 'checkpoints', r['reused']['checkpoint'])):
        copies, spent = r[source]
        saved = tokens / r['speed'] if back else 0
        total += saved - spent
        gain.append(spent - saved)
        print(f'  {name:12} {copies:8,} {spent:8.1f} s {saved:8.1f} s {saved - spent:+8.1f} s')
    print('\nSpent is the time taken by the copies, saved the reading time they avoided.')
    if back:
        print(f"{back:,} prompt tokens did not have to be read again, at about {r['speed']:,.0f} tokens per second.")
    if r['reused']['slot']:
        print(f"Another {r['reused']['slot']:,} tokens were still in their slot. That works without copies.")
    print(f"Without either kind of copy, the same work would have taken about {r['busy'] + total:.0f} s.")
    if both:
        print(f"{both:,} of the tokens from the cache also needed a checkpoint. Without checkpoints, they would have to be read again.")
    options = {'default settings, the copies saved time.': 0, '--cache-ram 0': gain[0], '--ctx-checkpoints 0': gain[1] - (both / r['speed'] if both else 0),
               '--cache-ram 0 --ctx-checkpoints 0': gain[0] + gain[1]}
    # The log says nothing about copies that were already off, so only settings that keep them off are compared.
    options = {name: value for name, value in options.items() if all(flag in name for flag in r['off'])}
    print('\nSuggested settings for this kind of work: ' + max(options, key=options.get))
    if r['shared'] and r['reused']['cache'] + both:
        print('The slots of this server share one memory, because it runs without --parallel. With the cache on, idle chats leave\n'
              'their slots. Without it, many could have stayed. The prompt cache therefore saved less than the table shows.')


if __name__ == '__main__':
    main()
