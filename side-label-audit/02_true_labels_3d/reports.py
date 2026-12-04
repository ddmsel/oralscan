# Per-side Class parsing of Bite2Text English reports. parse(text, tooth='') -> {'right': [...], 'left': [...]}
import re
PAT = re.compile(r'((?:full|complete|end[- ]to[- ]end|edge[- ]to[- ]edge|half[- ]cusp|cusp[- ]to[- ]cusp|weak|mild|slight|incomplete|partial)\s+)?class\s+(iii|ii|i|3|2|1)\b(?:\s+(?:division|div\.?)\s+\d)?\s*((?:full|end[- ]to[- ]end|edge[- ]to[- ]edge|half[- ]cusp)\s+)?((?:molar|canine)(?:\s+(?:and|&)\s+(?:molar|canine))?)')
def val(mod1, cls, mod2):
    c = {'i': 0, '1': 0, 'ii': 1, '2': 1, 'iii': -1, '3': -1}[cls]; m = (mod1 or '') + (mod2 or '')
    if c != 0 and re.search(r'end|edge|half|cusp|incomplete|partial', m): c *= 0.5
    return c
def val(mod1, cls, mod2):
    c = {'i': 0, '1': 0, 'ii': 1, '2': 1, 'iii': -1, '3': -1}[cls]; m = (mod1 or '') + (mod2 or '')
    if c != 0 and re.search(r'end|edge|half|cusp|incomplete|partial', m): c *= 0.5
    return c
def parse(t, tooth=''):
    t = t.lower().replace('\n', ' '); out = {'right': [], 'left': []}
    for cl in re.split(r'[.;]|,\s*(?:and|while|whereas)\s|\swhile\s|\swhereas\s', t):
        sides = [s for s in ('right', 'left') if re.search(rf'\b{s}\b', cl)]
        if len(sides) != 1 and not re.search(r'bilateral|both sides', cl): continue
        for m in PAT.finditer(cl):
            if tooth and tooth not in m.group(4): continue
            v = val(m.group(1), m.group(2), m.group(3))
            for s in (sides if len(sides) == 1 else ['right', 'left']): out[s].append(v)
    return out
