"""Matched scenes for P38: the same story with a soft or a hard object, differing in ONE token early on;
the consequence comes much later, after the material word has left the local context.

score(scene) = log p(" shattered into pieces.") - log p(" was not even scratched.") after "... and the window"
A hard object should score higher. The question is which attention heads carry the material forward.
"""

PAIRS = [("foam", "stone"), ("paper", "steel"), ("sponge", "brick"), ("cotton", "iron"),
         ("rubber", "metal"), ("wool", "marble"), ("cardboard", "concrete"), ("feather", "granite")]

TEMPLATES = [
    "The {m} ball had been lying on the kitchen table since the morning, next to a bowl of apples and an old radio. "
    "In the afternoon the boy got bored, picked the ball up, walked to the far end of the room and threw it as hard as "
    "he could at the window, and the window",
    "Among the props for the school play there was a small {m} block that the teacher had painted grey. During the "
    "rehearsal one of the actors lost his temper, grabbed the block from the stage and hurled it across the hall at the "
    "window, and the window",
    "My grandfather kept a heavy-looking {m} egg on his desk as a paperweight for years. One stormy night the cat knocked "
    "it off the desk, it rolled to the edge of the stairs, flew off the landing and hit the window, and the window",
    "The children found a {m} ball in the garden shed and took it outside. They played with it for a while near the "
    "greenhouse, and then the oldest one kicked it with all his strength straight at the window, and the window",
    "For the demonstration the instructor brought a {m} brick and set it on the bench beside the glass door. At the end "
    "of the lesson a student, trying to show off, swung his arm and threw the brick against the window, and the window",
    "The museum shop sold small {m} copies of ancient statues. A tourist who had just bought one tripped on the steps "
    "outside, and the little statue slipped from his hand and flew against the window, and the window",
]
BREAK, INTACT = " shattered into pieces.", " was not even scratched."


def build(tok):
    """Returns aligned pairs: list of dicts with soft/hard token ids for prompt+ending, q (material token
    index), start of the ending, for both endings. Pairs whose material words tokenise to different
    lengths, or that differ in more than one token, are skipped."""
    out, skipped = [], 0
    for t in TEMPLATES:
        for soft, hard in PAIRS:
            ps, ph = t.format(m=soft), t.format(m=hard)
            item = {"template": t[:40], "soft": soft, "hard": hard}
            ok = True
            for name, end in (("break", BREAK), ("intact", INTACT)):
                a = tok.encode(ps, add_special_tokens=False)
                b = tok.encode(ph, add_special_tokens=False)
                e = tok.encode(ps + end, add_special_tokens=False)[len(a):]
                e2 = tok.encode(ph + end, add_special_tokens=False)[len(b):]
                diff = [i for i in range(min(len(a), len(b))) if a[i] != b[i]]
                if len(a) != len(b) or len(diff) != 1 or e != e2 or tok.encode(ps + end, add_special_tokens=False)[:len(a)] != a:
                    ok = False
                    break
                item[name] = (a + e, b + e, len(a))
                item["q"] = diff[0]
            if ok:
                out.append(item)
            else:
                skipped += 1
    return out, skipped
