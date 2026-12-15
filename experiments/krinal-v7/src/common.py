import os
import re

MODEL = os.environ.get('P2_MODEL', 'Qwen/Qwen2.5-0.5B-Instruct')
CAP = 1_000_000
MAX_NEW_TOKENS = 128
INVALID = -999999

def parse_answer(text):
    if len(re.findall(r'(?im)^\s*FINAL\s*:', text)) != 1:
        return INVALID
    match = re.fullmatch(r'FINAL:\s*([+-]?[0-9]{1,6})', text.strip().splitlines()[-1].strip(), re.I)
    if not match:
        return INVALID
    return int(match.group(1))

PROMPTS = {
    'starter': ('Calculate {expr}. Use standard order of operations. Show brief working if helpful. '
                'End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42'),
    'stepwise': ('Calculate {expr}.\n'
                 'Follow the order of operations: parentheses first, then multiplication, '
                 'then addition and subtraction from left to right. Write one step per line. '
                 'Split a multiplication by a two-digit number into tens and ones. '
                 'End with a separate last line FINAL: followed by the integer answer.\n\n'
                 'Example: 18 * 27 - 45\n'
                 '18 * 27 = 18 * 20 + 18 * 7 = 360 + 126 = 486\n'
                 '486 - 45 = 441\n'
                 'FINAL: 441\n\n'
                 'Example: 64 + 9 * 7\n'
                 '9 * 7 = 63\n'
                 '64 + 63 = 127\n'
                 'FINAL: 127\n\n'
                 'Now calculate: {expr}'),
}
PROMPTS['stepwise_v2'] = PROMPTS['stepwise'].replace(
    'Now calculate: {expr}',
    'Example: (52 - 17) * 6\n'
    '52 - 17 = 35\n'
    '35 * 6 = 210\n'
    'FINAL: 210\n\n'
    'Now calculate: {expr}')

_EXAMPLES = ('Example: 18 * 27 - 45\n'
             '18 * 27 = 18 * 20 + 18 * 7\n'
             '18 * 2 = 36\n'
             '18 * 20 = 360\n'
             '18 * 7 = 126\n'
             '360 + 126 = 486\n'
             '486 - 45 = 441\n'
             'FINAL: 441\n\n'
             'Example: 64 + 9 * 7\n'
             '9 * 7 = 63\n'
             '64 + 63 = 127\n'
             'FINAL: 127\n\n'
             'Example: (52 - 17) * 6\n'
             '52 - 17 = 35\n'
             '35 * 6 = 210\n'
             'FINAL: 210\n\n')
PROMPTS['fine'] = ('Calculate {expr}.\n'
                   'Follow the order of operations: parentheses first, then multiplication, '
                   'then addition and subtraction from left to right. Write one step per line. '
                   'To multiply by a two-digit number, split it into tens and ones: multiply by the tens digit, '
                   'add a zero, multiply by the ones digit, then add the two partial products. '
                   'End with a separate last line FINAL: followed by the integer answer.\n\n'
                   + _EXAMPLES + 'Now calculate: {expr}')
PROMPTS['fine_min'] = ('Solve step by step, one small step per line, and end with a separate last line '
                       'FINAL: followed by the integer answer.\n\n' + _EXAMPLES + 'Now solve: {expr}')

_FINAL_LINE = re.compile(r'(?im)^[ \t]*FINAL[ \t]*:[ \t]*[+-]?[0-9]{1,6}[ \t]*$')
_TARGET = re.compile(r'(\d+) \* (\d+) - (\d+)')

def is_target_form(expression):
    return _TARGET.fullmatch(expression.strip()) is not None

def _split(expression):
    m = _TARGET.fullmatch(expression.strip())
    if not m:
        return None
    a, b, c = (int(x) for x in m.groups())
    if b < 10 or b % 10 == 0:
        return None
    return a, b, c, b // 10, b % 10

def needs_fine(expression):
    return _split(expression) is not None

def fine_prefix(expression):
    s = _split(expression)
    if s is None:
        return None
    a, b, c, t, u = s
    return f'{a} * {b} = {a} * {t * 10} + {a} * {u}\n{a} * {t} ='

def is_fine_trace(expression, text):
    s = _split(expression)
    if s is None:
        return False
    a, b, c, t, u = s
    lines = text.strip().split('\n')
    if len(lines) != 7 or lines[0] != f'{a} * {b} = {a} * {t * 10} + {a} * {u}':
        return False
    m2 = re.fullmatch(rf'{a} \* {t} = ([0-9]+)', lines[1])
    m3 = re.fullmatch(rf'{a} \* {t * 10} = ([0-9]+)', lines[2])
    m4 = re.fullmatch(rf'{a} \* {u} = ([0-9]+)', lines[3])
    if not (m2 and m3 and m4) or m3.group(1) != m2.group(1) + '0':
        return False
    m5 = re.fullmatch(rf'{m3.group(1)} \+ {m4.group(1)} = ([0-9]+)', lines[4])
    if not m5:
        return False
    m6 = re.fullmatch(rf'{m5.group(1)} - {c} = (-?[0-9]+)', lines[5])
    return bool(m6) and lines[6] == f'FINAL: {m6.group(1)}'

def clean_completion(text):
    m = _FINAL_LINE.search(text)
    return text[:m.end()] if m else text

def messages(expression, prompt='stepwise'):
    return [{'role': 'user', 'content': PROMPTS[prompt].format(expr=expression)}]

def _texts(completions):
    return [c[0]['content'] if isinstance(c, list) else c for c in completions]

def starter_reward(completions, answer, **kwargs):
    out = []
    for t, a in zip(_texts(completions), answer):
        p = parse_answer(t)
        out.append(1.0 if p == int(a) else 0.1 if p != INVALID else 0.0)
    return out

def shaped_reward(completions, answer, **kwargs):
    out = []
    for t, a in zip(_texts(completions), answer):
        a = int(a); p = parse_answer(t)
        if p == a:
            r = 1.0
        elif p != INVALID:
            rel = abs(p - a) / max(abs(a), 1)
            r = 0.1 + 0.2 * max(0.0, 1.0 - rel)
        else:
            r = 0.0
        n_words = len(t.split())
        if n_words > 100:
            r -= min(0.1, 0.002 * (n_words - 100))
        out.append(r)
    return out

REWARDS = {'starter': starter_reward, 'shaped': shaped_reward}

if __name__ == '__main__':
    assert parse_answer('Working: 5 + 2 = 7\nFINAL: 7') == 7
    assert parse_answer('FINAL: -12') == -12
    for text in ('7', 'FINAL: 7\nFINAL: 8', 'FINAL: 7.0', 'FINAL: 7\nextra', ''):
        assert parse_answer(text) == INVALID
    assert starter_reward(['FINAL: 7', 'FINAL: 8', '7'], [7, 7, 7]) == [1.0, 0.1, 0.0]
    s = shaped_reward(['FINAL: 100', 'FINAL: 99', 'FINAL: 5000', 'nope'], [100] * 4)
    assert s[0] == 1.0 and 0.29 < s[1] < 0.3 and s[2] == 0.1 and s[3] == 0.0
    for k in PROMPTS:
        PROMPTS[k].format(expr='1 + 1')
    good = '57 * 79 = 57 * 70 + 57 * 9\n57 * 7 = 399\n57 * 70 = 3990\n57 * 9 = 513\n3990 + 513 = 4503\n4503 - 22 = 4481\nFINAL: 4481'
    assert is_fine_trace('57 * 79 - 22', good) and not is_fine_trace('57 * 79 - 22', good.replace('3990', '3900'))
    assert not is_fine_trace('57 * 79 - 22', '57 * 79 = 4503\n4503 - 22 = 4481\nFINAL: 4481')
    assert not is_fine_trace('57 * 79 - 22', good.replace('4503 - 22', '4503 - 23')) and not is_fine_trace('57 * 79 - 22', good + '\nFINAL: 1')
    assert is_target_form('66 * 78 - 26') and not is_target_form('66 * 3') and needs_fine('66 * 78 - 26') and not needs_fine('33 * 50 - 83')
    assert fine_prefix('66 * 78 - 26') == '66 * 78 = 66 * 70 + 66 * 8\n66 * 7 =' and fine_prefix('33 * 50 - 83') is None
    assert is_fine_trace('18 * 27 - 45', '18 * 27 = 18 * 20 + 18 * 7\n18 * 2 = 36\n18 * 20 = 360\n18 * 7 = 126\n360 + 126 = 486\n486 - 45 = 441\nFINAL: 441')
    assert clean_completion('a\nFINAL: 5\nExample: 1\nFINAL: 9') == 'a\nFINAL: 5' and clean_completion('abc') == 'abc'
    assert parse_answer(clean_completion('x = 3\nFINAL: 3\n\nExample: 2\nFINAL: 441')) == 3
    print('Parser, reward and prompt tests passed.')
