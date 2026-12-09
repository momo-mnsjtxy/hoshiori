"""固定种子用原算法做逐 token 对照，覆盖新长段路径，不仅验证 decode。"""

import json
import random
from concurrent.futures import ThreadPoolExecutor

from features.tokenizer import BYTE_TEXT, SPECIAL_ID, SPLIT, Vocab


def _scan_reference(vocab, ids):
    """冻结此前的一次一对、从左到右规则，独立于生产路径。"""
    ids = list(ids)
    while True:
        found = []
        for pos, (left, right) in enumerate(zip(ids, ids[1:])):
            rank = vocab.ranks.get((left, right))
            if rank is not None:
                found.append((rank, pos, left, right))
        if not found:
            return ids
        _, pos, left, right = min(found)
        ids[pos : pos + 2] = [vocab.new[left, right]]


def _encode_reference(vocab, text):
    result = []
    for piece in SPLIT.split(text):
        if piece in SPECIAL_ID:
            result.append(SPECIAL_ID[piece])
        elif piece:
            ids = [vocab.byte_id[BYTE_TEXT[byte]] for byte in piece.encode("utf-8")]
            result.extend(_scan_reference(vocab, ids))
    return result


def test_overlap_keeps_leftmost_and_split_does_not_merge_control_tokens():
    vocab = Vocab([("a", "a")])
    merged, plain = vocab.new[vocab.byte_id["a"], vocab.byte_id["a"]], vocab.byte_id["a"]
    for n in (0, 1, 47, 48, 49, 65, 256):
        text = "a" * n + "<pad>a<s>a</s>"
        expected = [merged] * (n // 2) + [plain] * (n % 2) + [2, plain, 0, plain, 1]
        assert vocab.encode(text) == expected
        assert vocab.decode(expected) == text


def test_changed_neighbors_are_enqueued_and_old_positions_ignored():
    # 直接合成内部映射，让新邻居 rank 更小、且已入堆的旧邻接位置失效。
    vocab = Vocab([])
    vocab.ranks = {(3, 4): 2, (4, 5): 3, (10, 5): 0, (3, 10): 1, (5, 3): 4}
    vocab.new = {(3, 4): 10, (4, 5): 11, (10, 5): 12, (3, 10): 13, (5, 3): 14}
    vector = [3, 4, 5, 3] * 19 + [3, 4, 5]
    expected = _scan_reference(vocab, vector)
    assert vocab._merge(vector) is vector
    assert vector == expected
    assert 12 in vector and 11 not in vector


def test_long_no_merge_and_vocabulary_without_merges():
    text = "星😺e\u0301" * 129 + "\0"
    for vocab in (Vocab([]), Vocab([("a", "b")])):
        assert vocab.encode(text) == _encode_reference(vocab, text)
        assert vocab.decode(vocab.encode(text)) == text


def test_generated_rank_tables_and_utf8_segments_match_previous_tokens():
    rng = random.Random(20261209)
    alphabet = "aabbccxyz üé中😺\n\t"
    for _ in range(6):
        symbols = [BYTE_TEXT[char] for char in sorted(set(alphabet.encode("utf-8")))]
        merges = []
        for _ in range(75):
            left, right = rng.choices(symbols, k=2)
            if len(left) + len(right) <= 12:
                merges.append((left, right))  # 连续 rank、重复 pair 和同字节不同切分都可能出现
                symbols.append(left + right)
        vocab = Vocab(merges)
        for _ in range(24):
            text = "".join(rng.choices(alphabet, k=rng.randrange(51, 405)))
            if rng.random() < 0.4:
                at = rng.randrange(len(text))
                text = text[:at] + rng.choice(tuple(SPECIAL_ID)) + text[at:]
            expected = _encode_reference(vocab, text)
            assert vocab.encode(text) == expected
            assert vocab.decode(expected) == text


def test_saved_vocabulary_and_parallel_batch_train_ids(tmp_path):
    corpus = tmp_path / "synthetic-corpus.jsonl"
    phrases = ["天空 abba café 🌌", "校对 e\u0301 abba", "ascii aaaaa abba", "路径\t样本"]
    corpus.write_text(
        "".join(json.dumps({"text": x}, ensure_ascii=False) + "\n" for x in phrases * 12),
        encoding="utf-8",
    )
    source = Vocab.train([corpus], 330)
    path = tmp_path / "vocab.json"
    source.save(path)
    vocab = Vocab.load(path)
    assert vocab.kv() == source.kv()

    inputs = [(text * n, max_len) for text in phrases for n in (1, 9, 47) for max_len in (1, 16, 256)]
    expected = []
    for text, max_len in inputs:
        with_eos = _encode_reference(vocab, text)[:max_len - 1] + [1]
        expected.append(with_eos + [2] * (max_len - len(with_eos)))
    with ThreadPoolExecutor(max_workers=4) as workers:
        result = list(workers.map(lambda args: vocab.ids_of(*args), inputs))
    assert result == expected
