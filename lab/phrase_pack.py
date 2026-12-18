"""Represent the best disjoint saving with one lookup by the last two scalars."""

from collections import defaultdict

SLOTS = 1 << 17
TAG = (1 << 15) - 1
MULTIPLE = 1 << 54
COLLISION = 1 << 55


def folded(features):
    # A shared price for all optimal discounts. Remove the separate
    # overlap and pair-hit weights as well as the three differences.
    score = features.copy()
    score[:, 3] += score[:, 12:15].sum(axis=1)
    score[:, [2, 4, 12, 13, 14]] = 0
    return score


def pair_costs(data, words, pack):
    import numpy as np

    count = 0xA000 - 0x4E00
    ranks = np.frombuffer(data, "<u2", count=count) & 4095
    ids = np.zeros(4096, dtype=np.uint64)
    ids[ranks] = np.arange(1, count + 1)
    ids[0] = 0
    indexes = np.flatnonzero(
        np.unpackbits(np.frombuffer(data, "u1", offset=count * 2), bitorder="little")
    )
    packed = (ids[indexes // 4096] << 15) | ids[indexes % 4096]
    assert len(np.unique(packed)) == len(indexes)
    costs = {int(k): 1 for k in packed}
    for phrase, value in words.items():
        if len(phrase) == 2:
            k = pack(phrase)
            assert value > costs.get(k, 0)
            costs[k] = value
    return costs


def extensions(words, pairs, pack):
    result = defaultdict(list)
    for phrase, value in words.items():
        if len(phrase) == 2:
            continue
        # Any proper tiling of a four-scalar span consists of a triple,
        # a middle pair or at most the two disjoint outer pairs.
        outer = pairs.get(pack(phrase[:2]), 0)
        inner = pairs.get(pack(phrase[1:3]), 0)
        if len(phrase) == 4:
            outer += pairs.get(pack(phrase[2:]), 0)
            inner = max(inner, words.get(phrase[:3], 0), words.get(phrase[1:], 0))
        if value > max(outer, inner):
            result[pack(phrase[-2:])].append((pack(phrase[:-2]), value))
    return result


def table(data, words, pack, keys, freq):
    import numpy as np

    pairs = pair_costs(data, words, pack)
    longer = extensions(words, pairs, pack)
    result = [0] * SLOTS
    # Prefer the most frequent two-character ending on an index conflict.
    # Every displaced case still takes the full lookup path.
    end = int(np.searchsorted(keys, 1 << 30))
    order = dict(zip(keys[:end].tolist(), freq[:end].tolist(), strict=True))
    for key in sorted(
        pairs.keys() | longer.keys(), key=lambda k: (-order.get(k, 0), k)
    ):
        slot, tag = divmod((key * 0x9E3779B9) & 0xFFFFFFFF, 1 << 15)
        if result[slot]:
            result[slot] |= COLLISION
            continue
        value = tag | (pairs.get(key, 0) << 15)
        hits = longer.get(key, ())
        if len(hits) > 1:
            value |= MULTIPLE
        elif hits:
            prefix, reward = hits[0]
            value |= (prefix << 19) | (reward << 49) | (int(prefix > TAG) << 53)
        assert 0 < value < COLLISION
        result[slot] = value
    return np.asarray(result, dtype="<u8").tobytes()
