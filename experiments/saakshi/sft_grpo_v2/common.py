"""Shared prompt templates, answer parser and GRPO rewards (no GPU dependencies).

parse_answer() is copied unchanged from the starter kit's reward.py so that the
fixed answer parser required by the competition rules is used everywhere.
"""
import os
import re

MODEL = os.environ.get('P2_MODEL', 'Qwen/Qwen2.5-0.5B-Instruct')
CAP = 1_000_000          # trainable-parameter cap
MAX_NEW_TOKENS = 128     # competition limit for inference
INVALID = -999999


# ---------------------------------------------------------------- parser (unchanged from starter)
def parse_answer(text):
    # Require exactly one explicit final marker, on the final nonempty line.
    if len(re.findall(r'(?im)^\s*FINAL\s*:', text)) != 1:
        return INVALID
    match = re.fullmatch(r'FINAL:\s*([+-]?[0-9]{1,6})', text.strip().splitlines()[-1].strip(), re.I)
    if not match:
        return INVALID
    return int(match.group(1))


# ---------------------------------------------------------------- prompts (fixed templates)
PROMPTS = {
    # Exact prompt used by the starter kit.
    'starter': ('Calculate {expr}. Use standard order of operations. Show brief working if helpful. '
                'End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42'),
    # Step-by-step prompt with two worked examples. The examples are NOT from train/val/test.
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
# Same as 'stepwise' plus a third example of the "(a - b) * c" form. Not from train/val/test.
PROMPTS['stepwise_v2'] = PROMPTS['stepwise'].replace(
    'Now calculate: {expr}',
    'Example: (52 - 17) * 6\n'
    '52 - 17 = 35\n'
    '35 * 6 = 210\n'
    'FINAL: 210\n\n'
    'Now calculate: {expr}')


def messages(expression, prompt='stepwise'):
    return [{'role': 'user', 'content': PROMPTS[prompt].format(expr=expression)}]


# ---------------------------------------------------------------- rewards
def _texts(completions):
    # Conversational TRL datasets yield list-of-message completions.
    return [c[0]['content'] if isinstance(c, list) else c for c in completions]


def starter_reward(completions, answer, **kwargs):
    """Starter reward: 1.0 correct, 0.1 valid format but wrong, 0.0 invalid."""
    out = []
    for t, a in zip(_texts(completions), answer):
        p = parse_answer(t)
        out.append(1.0 if p == int(a) else 0.1 if p != INVALID else 0.0)
    return out


def shaped_reward(completions, answer, **kwargs):
    """Shaped reward.
    * 1.0 for the exact answer;
    * 0.1 + up to 0.2 partial credit for a well-formatted wrong answer that is
      numerically close (relative error), so all-wrong groups on hard questions
      still have reward variance and therefore a learning signal;
    * 0.0 for a missing/invalid FINAL line (includes truncated completions);
    * a small penalty (up to -0.1) for completions longer than 100 words, to keep
      outputs well inside the 128-token inference budget.
    """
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
    print('Parser, reward and prompt tests passed.')
