"""Shared prompt templates, answer parser and GRPO rewards (no GPU dependencies).

parse_answer() is copied unchanged from the starter kit's reward.py so that the
fixed answer parser required by the competition rules is used everywhere.
"""
import os
import re

MODEL = os.environ.get('P2_MODEL', 'Qwen/Qwen2.5-0.5B-Instruct')
CAP = 1_000_000          # trainable-parameter cap
MAX_NEW_TOKENS = 128     # competition limit for inference (training completions may be longer)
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
# No worked arithmetic examples in any prompt. 'starter' is the starter kit's prompt verbatim;
# 'plain' only adds instructions (the "FINAL: 42" format example is the starter's own).
PROMPTS = {
    'starter': ('Calculate {expr}. Use standard order of operations. Show brief working if helpful. '
                'End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42'),
    'plain': ('Calculate {expr}. Use standard order of operations: parentheses first, then multiplication, '
              'then addition and subtraction from left to right. Work step by step, one operation per line, '
              'writing each line as an equation. When multiplying by a two-digit number, split it into tens '
              'and ones and add the two partial products. '
              'End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42'),
}
# Short-step prompts: still no worked arithmetic examples. 'a op b = c' is a symbolic line pattern.
PROMPTS['steps'] = ('Calculate {expr}. Use standard order of operations. Solve it in short steps, one equation '
                    'per line in the form a op b = c, with no words. Then write a separate last line FINAL: '
                    'followed by the integer answer. For example: FINAL: 42')
PROMPTS['steps_split'] = ('Calculate {expr}. Use standard order of operations. Solve it in short steps, one equation '
                          'per line in the form a op b = c, with no words. To multiply by a two-digit number, '
                          'multiply by its tens and by its ones separately, then add the two results. Then write a '
                          'separate last line FINAL: followed by the integer answer. For example: FINAL: 42')

# Plain-text reasoning prompts (still no worked arithmetic examples). The base model reasons well with the
# 'plain' prompt but wraps answers in LaTeX/Markdown and runs long; these forbid that and ask for brevity.
PROMPTS['plain_text'] = ('Calculate {expr}. Use standard order of operations: parentheses first, then multiplication, '
                         'then addition and subtraction from left to right. Work step by step, one short line per '
                         'step. When multiplying by a two-digit number, split it into tens and ones and add the two '
                         'partial products. Use plain text only: no LaTeX, no Markdown, no bold, no brackets around '
                         'the answer. End with a separate last line FINAL: followed by the integer answer, and write '
                         'nothing after it. For example: FINAL: 42')
PROMPTS['plain_text_brief'] = ('Calculate {expr}. Use standard order of operations. Show your working in at most four '
                               'short plain-text lines, one calculation per line, with no LaTeX, no Markdown and no '
                               'extra explanation. When multiplying by a two-digit number, split it into tens and '
                               'ones. End with a separate last line FINAL: followed by the integer answer, and write '
                               'nothing after it. For example: FINAL: 42')


def messages(expression, prompt='plain'):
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


def n_operators(expression):
    """Number of operators in the QUESTION text (counting symbols, no arithmetic)."""
    return len(re.findall(r'(?<=\s)[-+*](?=\s)', expression))


def steps_reward(completions, answer, expression=None, **kwargs):
    """'shaped' reward plus credit for showing work, so the policy does not collapse to bare answers.
    * 1.0 exact answer; 0.1 + up to 0.2 closeness for a well-formatted wrong answer (as 'shaped');
    * +0.1 if the completion shows at least as many '=' lines as the question has operators
      (format only: the lines are NOT checked arithmetically);
    * 0.02 when 'FINAL' appears but the parser rejects the line (better than no FINAL at all);
    * 0.0 when there is no FINAL (usually cut off at the token limit)."""
    expression = expression or [''] * len(answer)
    out = []
    for t, a, e in zip(_texts(completions), answer, expression):
        a = int(a); p = parse_answer(t)
        if p == INVALID:
            out.append(0.02 if 'FINAL' in t.upper() else 0.0); continue
        r = 1.0 if p == a else 0.1 + 0.2 * max(0.0, 1.0 - abs(p - a) / max(abs(a), 1))
        lines = [l for l in t.strip().splitlines()[:-1] if '=' in l]
        if len(lines) >= max(n_operators(e), 1):
            r += 0.1
        out.append(r)
    return out


_TOK = None
def n_tokens(text):
    """Completion length in model tokens (the inference budget is 128 new tokens)."""
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(MODEL)
    return len(_TOK(text, add_special_tokens=False)['input_ids'])


def length_reward(completions, answer, **kwargs):
    """For training with completions LONGER than the 128-token inference limit ("long-to-short").
    * correct and <= 120 tokens: 1.0 (a small safety margin below 128);
    * correct but longer: 0.5, minus 0.003 per extra token (floor 0.15). Still clearly better than a wrong
      answer, so long correct reasoning is reinforced, but shorter correct reasoning is preferred;
    * well-formatted wrong answer: 0.05 + up to 0.1 for closeness;
    * FINAL present but rejected by the parser (e.g. LaTeX around it, text after it): 0.02; no FINAL: 0."""
    out = []
    for t, a in zip(_texts(completions), answer):
        a = int(a); p = parse_answer(t)
        if p == INVALID:
            out.append(0.02 if 'FINAL' in t.upper() else 0.0); continue
        if p == a:
            n = n_tokens(t)
            out.append(1.0 if n <= 120 else max(0.15, 0.5 - 0.003 * (n - 120)))
        else:
            out.append(0.05 + 0.1 * max(0.0, 1.0 - abs(p - a) / max(abs(a), 1)))
    return out


def lenient_answer(text):
    """REWARD-ONLY answer extraction (never used for predictions). Finds the answer the model meant even when
    the strict parser rejects the format: the last 'FINAL: N' anywhere (e.g. inside LaTeX '\\[ FINAL: 5042 \\]'),
    else the last '\\boxed{N}'. Returns None if neither is present."""
    m = re.findall(r'FINAL\s*:\s*\$?\s*([+-]?[0-9]{1,6})', text, re.I)
    if m:
        return int(m[-1])
    m = re.findall(r'\\boxed\{\s*([+-]?[0-9]{1,6})\s*\}', text)
    return int(m[-1]) if m else None


def format_reward(completions, answer, **kwargs):
    """Teaches the strict output format while keeping the model's own step-by-step reasoning.
    The model reasons well with the instruction-only prompt but writes the answer as '\\[ FINAL: N \\]' or
    '\\boxed{N}', which the strict parser rejects, so a strict-only reward gives it almost no signal.
    * strict format, correct, <= 120 tokens: 1.0 (exactly what inference rewards);
    * strict format, correct, longer: 0.6 - 0.003 per extra token (floor 0.3);
    * correct number but wrong format (found by lenient_answer): 0.4 if <= 120 tokens, else 0.3 - 0.002 per
      extra token (floor 0.15). Right reasoning is reinforced, and the strict format is always worth more;
    * strict format, wrong answer: 0.05 + up to 0.1 for closeness; wrong number in another format: 0.03;
    * no answer found: 0.0.
    Correctness is judged only against the provided training label, as the project allows."""
    out = []
    for t, a in zip(_texts(completions), answer):
        a = int(a); p = parse_answer(t)
        if p == a:
            n = n_tokens(t); out.append(1.0 if n <= 120 else max(0.3, 0.6 - 0.003 * (n - 120)))
        elif p != INVALID:
            out.append(0.05 + 0.1 * max(0.0, 1.0 - abs(p - a) / max(abs(a), 1)))
        else:
            q = lenient_answer(t)
            if q == a:
                n = n_tokens(t); out.append(0.4 if n <= 120 else max(0.15, 0.3 - 0.002 * (n - 120)))
            else:
                out.append(0.03 if q is not None else 0.0)
    return out


REWARDS = {'starter': starter_reward, 'shaped': shaped_reward, 'steps': steps_reward, 'length': length_reward,
           'format': format_reward}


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
    st = steps_reward(['3 + 4 = 7\n7 * 2 = 14\nFINAL: 14', 'FINAL: 14', '**FINAL: 14**', 'x'], [14] * 4,
                      expression=['(3 + 4) * 2'] * 4)
    assert abs(st[0] - 1.1) < 1e-9 and st[1] == 1.0 and st[2] == 0.02 and st[3] == 0.0, st
    assert lenient_answer('x\n\\[\nFINAL: 5042\n\\]') == 5042 and lenient_answer('\\boxed{364}') == 364
    assert lenient_answer('no answer') is None
    print('Parser, reward and prompt tests passed.')
