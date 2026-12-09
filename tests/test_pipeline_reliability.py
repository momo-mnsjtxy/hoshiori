"""All inputs in this file are generated in the test directory."""
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from features import dataset, dataset_publish, fingerprint, lm_eval, report, scorer
from features.dataset_publish import Publication, pin
from features.index import Index
from utils.fail import Failure


PRODUCTS = ("bolt.jsonl", "rejects.jsonl", "fingerprint.json", "card.json")


def source(path, prefix):
    path.write_text(
        json.dumps({"text": prefix + " 是这次测试生成的一小段文本。"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return str(path)


def snapshot(out):
    return {name: (out / name).read_bytes() for name in PRODUCTS}


def test_failed_build_keeps_the_last_complete_publication(tmp_path, monkeypatch):
    out = tmp_path / "out"
    old = source(tmp_path / "old.jsonl", "第一份独立样本")
    new = source(tmp_path / "new.jsonl", "第二份测试输入")
    dataset.Dataset(dataset.Choice(out=out)).make([old])
    before = snapshot(out)

    def fail_finish(self):
        raise RuntimeError("synthetic interrupted finish")

    monkeypatch.setattr(dataset.Dataset, "_finish", fail_finish)
    with pytest.raises(RuntimeError, match="synthetic"):
        dataset.Dataset(dataset.Choice(out=out)).make([new])
    assert snapshot(out) == before


def test_new_build_does_not_deduplicate_against_a_previous_generation(tmp_path):
    out, store = tmp_path / "out", tmp_path / "index-store"
    src = source(tmp_path / "one.jsonl", "单独生成的样本文字")
    first = dataset.Choice(out=out, store_dir=store, name="first")
    second = dataset.Choice(out=out, store_dir=store, name="second")
    assert dataset.Dataset(first).make([src]).kept == 1
    assert dataset.Dataset(second).make([src]).kept == 1
    assert json.loads((out / "card.json").read_text(encoding="utf-8"))["name"] == "second"


def test_fingerprint_seal_is_a_nonmutating_snapshot():
    stamp = fingerprint.Stamp()
    stamp.feed("合成样本甲")
    first = stamp.seal()
    second = stamp.seal()
    assert first == second
    assert len(first["chunks"]) == 1
    stamp.feed("合成样本乙")
    reference = fingerprint.Stamp()
    reference.feed("合成样本甲")
    reference.feed("合成样本乙")
    assert stamp.seal() == reference.seal()
    assert len(first["chunks"]) == 1


def test_report_averages_decimal_scores_at_the_rounding_boundary(monkeypatch):
    monkeypatch.setattr(report, "hardware", lambda: {})
    rows = [{"score": 0.0002}, {"score": 0.0003}]
    forward = report.make("fixture", "echo", "tiny", "none", rows)
    reverse = report.make("fixture", "echo", "tiny", "none", rows[::-1])
    assert forward["total"] == reverse["total"] == 0.0002


ROOT = Path(__file__).resolve().parents[1]


def mark(out):
    return json.loads((out / ".weave-state" / "pending.json").read_text(encoding="utf-8"))


def check_bundle(out, expected_name, expected_text, store=None):
    paths = pin(out)
    assert snapshot(out) == snapshot(paths)
    card = json.loads((paths / "card.json").read_text(encoding="utf-8"))
    records = [json.loads(row) for row in (paths / "bolt.jsonl").read_text(encoding="utf-8").splitlines()]
    assert card["name"] == expected_name and card["counts"]["kept"] == len(records) == 1
    assert expected_text in records[0]["text"]
    verifier = fingerprint.Stamp()
    for record in records:
        verifier.feed(record["text"])
    assert json.loads((paths / "fingerprint.json").read_text(encoding="utf-8")) == verifier.seal()
    assert card["fingerprint"] == verifier.seal()["content"]
    if store is not None:
        assert (paths / "index").resolve() == (store / "index").resolve()
        db = paths / "index" / "prefix.sqlite3"
        with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
            assert conn.execute("SELECT sub FROM positions").fetchall() == [(0,)]
    return paths


def interrupt_publish_with_error(publication, pending):
    raise RuntimeError("synthetic after durable prepare")


def no_ingest(*args, **kwargs):
    pytest.fail("a matching verified checkpoint should not rerun ingestion")


def test_retry_reuses_verified_checkpoint_and_keeps_reader_pinned(tmp_path, monkeypatch):
    out, store = tmp_path / "out", tmp_path / "disk-index"
    old = source(tmp_path / "first", "旧版独立样本")
    new = source(tmp_path / "second", "新版独立样本")
    dataset.Dataset(dataset.Choice(out=out, store_dir=store, name="old")).make([old])
    active = check_bundle(out, "old", "旧版独立样本", store)
    saved_index = (store / "index" / "prefix.sqlite3").read_bytes()
    choice = dataset.Choice(out=out, store_dir=store, name="new")
    with monkeypatch.context() as m:
        m.setattr(Publication, "publish", interrupt_publish_with_error)
        with pytest.raises(RuntimeError, match="durable prepare"):
            dataset.Dataset(choice).make([new])
    assert pin(out) == active
    assert (store / "index" / "prefix.sqlite3").read_bytes() == saved_index
    prepared = mark(out)
    assert "card.json" in prepared["files"]
    assert "index/prefix.sqlite3" in prepared["files"]
    monkeypatch.setattr(dataset.Dataset, "_records", no_ingest)
    assert dataset.Dataset(choice).make([new]).kept == 1
    assert check_bundle(out, "new", "新版独立样本", store).name == prepared["generation"]
    assert "旧版独立样本" in (active / "bolt.jsonl").read_text(encoding="utf-8")
    assert (active / "index" / "prefix.sqlite3").read_bytes() == saved_index


@pytest.mark.parametrize("damage", ["input", "artifact", "index"])
def test_retry_discards_checkpoint_when_inputs_or_artifacts_change(tmp_path, monkeypatch, damage):
    out, store = tmp_path / "out", tmp_path / "disk-index"
    src = tmp_path / "input"
    new = source(src, "首次样本内容")
    choice = dataset.Choice(out=out, store_dir=store, name="check")
    with monkeypatch.context() as m:
        m.setattr(Publication, "publish", interrupt_publish_with_error)
        with pytest.raises(RuntimeError):
            dataset.Dataset(choice).make([new])
    old_stage = out / ".weave-state" / mark(out)["generation"]
    old_index = (old_stage / "index").resolve()
    if damage == "input":
        before = src.stat()
        source(src, "己改样本内容")
        assert src.stat().st_size == before.st_size
        os.utime(src, ns=(before.st_atime_ns, before.st_mtime_ns))
    elif damage == "artifact":
        (old_stage / "bolt.jsonl").write_text("corrupted fixture", encoding="utf-8")
    else:
        (old_index / "prefix.sqlite3").write_bytes(b"corrupted fixture")
    result = dataset.Dataset(choice).make([new])
    assert result.kept == 1 and not old_stage.exists() and not old_index.exists()
    assert check_bundle(out, "check", "己改样本内容" if damage == "input" else "首次样本内容", store) != old_stage


def test_input_changed_during_weave_does_not_publish(tmp_path, monkeypatch):
    out = tmp_path / "out"
    src = tmp_path / "input"
    spec = source(src, "起始内容样本")
    job = dataset.Dataset(dataset.Choice(out=out))
    job.make([spec])
    before = pin(out)
    source(src, "第一处变化的样本")
    records = dataset.Dataset._records

    def changing(self, specs, is_fake):
        yield from records(self, specs, is_fake)
        source(src, "构建完成前再次改写的合成样本")

    monkeypatch.setattr(dataset.Dataset, "_records", changing)
    with pytest.raises(Failure, match="构建期间改变"):
        job.make([spec])
    assert pin(out) == before


def test_old_regular_products_and_index_can_be_adopted_and_recovered(tmp_path, monkeypatch):
    out, store = tmp_path / "out", tmp_path / "disk-index"
    out.mkdir()
    store.mkdir()
    old = {}
    for name in PRODUCTS:
        old[name] = ("ordinary synthetic legacy " + name).encode()
        (out / name).write_bytes(old[name])
    legacy = Index(store / "index")
    legacy.save()
    legacy.close()
    old_index = (store / "index" / "prefix.sqlite3").read_bytes()
    new = source(tmp_path / "second", "新版独立样本")
    choice = dataset.Choice(out=out, store_dir=store, name="new")
    real_link = dataset_publish._atomic_link

    def interrupt_alias(path, target):
        if path == store / "index":
            raise RuntimeError("synthetic legacy adoption interruption")
        real_link(path, target)

    with monkeypatch.context() as m:
        m.setattr(dataset_publish, "_atomic_link", interrupt_alias)
        with pytest.raises(RuntimeError, match="legacy adoption"):
            dataset.Dataset(choice).make([new])
    archived = pin(out)
    assert snapshot(out) == old
    assert (archived / "index" / "prefix.sqlite3").read_bytes() == old_index
    assert dataset.Dataset(choice).make([new]).kept == 1
    check_bundle(out, "new", "新版独立样本", store)
    assert snapshot(archived) == old
    assert (archived / "index" / "prefix.sqlite3").read_bytes() == old_index


def test_another_output_cannot_take_over_an_existing_store(tmp_path):
    store = tmp_path / "store"
    one, two = tmp_path / "one", tmp_path / "two"
    item = source(tmp_path / "input", "单独生成的样本文字")
    dataset.Dataset(dataset.Choice(out=one, store_dir=store, name="one")).make([item])
    with pytest.raises(Failure, match="不属于该 weave"):
        dataset.Dataset(dataset.Choice(out=two, store_dir=store, name="two")).make([item])
    check_bundle(one, "one", "单独生成的样本文字", store)
    assert not (two / "bolt.jsonl").exists()


def test_recursive_input_may_not_include_output_or_store(tmp_path):
    source(tmp_path / "input", "内容完全合成")
    with pytest.raises(Failure, match="路径重叠"):
        dataset.Dataset(dataset.Choice(out=tmp_path / "out")).make([str(tmp_path)])
    assert not (tmp_path / "out" / "bolt.jsonl").exists()


def test_http_and_stdin_are_not_marked_reusable(tmp_path):
    with Publication(tmp_path / "out", None) as pub:
        assert pub.key(["-"], {}) is None
        assert pub.key(["https://example.invalid/synthetic"], {}) is None  # Only checks the URI; never opens it.


def test_fingerprints_preserve_full_chunk_boundaries_and_isolate_result(monkeypatch):
    monkeypatch.setattr(fingerprint, "CHUNK", 2)
    stamp = fingerprint.Stamp()
    assert stamp.seal()["chunks"] == []
    stamp.feed("甲")
    stamp.feed("乙")
    assert len(stamp.seal()["chunks"]) == 1
    victim = stamp.seal()
    victim["chunks"].clear()
    stamp.feed("丙")
    assert len(stamp.seal()["chunks"]) == 2
    assert victim["chunks"] == []


def test_lm_eval_uses_same_deterministic_scores(monkeypatch):
    monkeypatch.setattr(scorer, "grade", lambda task, text: scorer.Verdict(task.fixture_score, "fixture"))
    tasks = [
        SimpleNamespace(id="a", prompt="A", fixture_score=0.0002),
        SimpleNamespace(id="b", prompt="B", fixture_score=0.0003),
    ]
    assert lm_eval.run_backend("", SimpleNamespace(name="tiny", tasks=tasks), 0)["total"] == 0.0002
    assert lm_eval.run_backend("", SimpleNamespace(name="tiny", tasks=tasks[::-1]), 0)["total"] == 0.0002
    assert scorer.mean_score([]) == 0.0


def wait_for(path, process):
    limit = time.monotonic() + 10
    while not path.exists():
        assert process.poll() is None, process.communicate()
        assert time.monotonic() < limit, f"timeout waiting for {path}"
        time.sleep(0.02)


def test_concurrent_cli_writers_publish_complete_generations(tmp_path):
    out, store = tmp_path / "out", tmp_path / "store"
    old = source(tmp_path / "old", "最早的合成样本")
    first = source(tmp_path / "one", "第一写手的内容")
    second = source(tmp_path / "two", "第二写手的内容")
    dataset.Dataset(dataset.Choice(out=out, store_dir=store, name="old")).make([old])
    pinned = pin(out)
    staged, gate, starting = (tmp_path / label for label in ("staged", "gate", "starting"))
    writer = """
import sys, time
from pathlib import Path
import main
from features.dataset_publish import Publication
phase, mark, gate, *args = sys.argv[1:]
if phase == 'first':
    publish = Publication.publish
    def paused(self, pending):
        Path(mark).touch()
        until = time.monotonic() + 12
        while not Path(gate).exists():
            if time.monotonic() > until:
                raise RuntimeError('waiting for fixture gate')
            time.sleep(0.01)
        publish(self, pending)
    Publication.publish = paused
else:
    Path(mark).touch()
raise SystemExit(main.run(args))
"""

    def args(which, marker, name, spec):
        return [sys.executable, "-c", writer, which, str(marker), str(gate), "weave",
                "--in", spec, "--out", str(out), "--store", str(store), "--name", name]

    def launch(arguments):
        return subprocess.Popen(arguments, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    with launch(args("first", staged, "first", first)) as p1:
        try:
            wait_for(staged, p1)
            check_bundle(out, "old", "最早的合成样本", store)
            with launch(args("second", starting, "second", second)) as p2:
                try:
                    wait_for(starting, p2)
                    assert p2.poll() is None
                    assert pin(out) == pinned
                    gate.touch()
                    result2 = p2.communicate(timeout=12)
                    assert p2.returncode == 0, result2
                finally:
                    if p2.poll() is None:
                        p2.kill()
            result1 = p1.communicate(timeout=12)
            assert p1.returncode == 0, result1
        finally:
            gate.touch(exist_ok=True)
            if p1.poll() is None:
                p1.kill()
    check_bundle(out, "second", "第二写手的内容", store)
    assert "最早的合成样本" in (pinned / "bolt.jsonl").read_text(encoding="utf-8")


@pytest.mark.parametrize("phase", ["building", "prepared"])
def test_process_exit_releases_the_lock_and_recovers(tmp_path, phase):
    out, store = tmp_path / "out", tmp_path / "store"
    old = source(tmp_path / "old", "上一代使用合成样本")
    new = source(tmp_path / "new", "下一代使用合成样本")
    dataset.Dataset(dataset.Choice(out=out, store_dir=store, name="old")).make([old])
    stopped = """
import os, sys
from pathlib import Path
from features.dataset import Dataset, Choice
from features.dataset_publish import Publication
phase, out, store, item = sys.argv[1:]
def hard_stop(*args):
    os._exit(77)
if phase == 'building':
    Dataset._finish = hard_stop
else:
    Publication.publish = hard_stop
Dataset(Choice(out=Path(out), store_dir=Path(store), name='new')).make([item])
"""
    exited = subprocess.run([sys.executable, "-c", stopped, phase, str(out), str(store), new],
                            cwd=ROOT, capture_output=True, text=True, timeout=12)
    assert exited.returncode == 77, exited
    check_bundle(out, "old", "上一代使用合成样本", store)
    previous = mark(out)["generation"]
    subprocess_script = """
import sys
from contextlib import nullcontext
from pathlib import Path
from features.dataset import Dataset, Choice
from features.dataset_publish import pin
from unittest.mock import patch
phase, out, store, item = sys.argv[1:]
with patch.object(Dataset, "_records", side_effect=AssertionError("must reuse")) if phase == "prepared" else nullcontext():
    Dataset(Choice(out=Path(out), store_dir=Path(store), name='new')).make([item])
print(pin(Path(out)).name)
"""
    recovered = subprocess.run([sys.executable, "-c", subprocess_script, phase, str(out), str(store), new],
                               cwd=ROOT, capture_output=True, text=True, timeout=12)
    assert recovered.returncode == 0, recovered.stderr
    final = check_bundle(out, "new", "下一代使用合成样本", store)
    assert (final.name == previous) == (phase == "prepared")
    if phase == "building":
        assert not (out / ".weave-state" / previous).exists()

@pytest.mark.parametrize("nested", ["out", "store"])
def test_output_and_store_must_not_overlap_managed_paths(tmp_path, nested):
    normal, deep = tmp_path / "normal", tmp_path / "normal" / ("index" if nested == "out" else "card.json") / "sub"
    out, store = (deep, normal) if nested == "out" else (normal, deep)
    spec = source(tmp_path / "fixture", "完全合成边界样本")
    with pytest.raises(Failure, match="受管产物路径不能重叠"):
        dataset.Dataset(dataset.Choice(out=out, store_dir=store)).make([spec])
    assert not normal.exists()


def test_first_failed_publish_has_no_readable_snapshot(tmp_path, monkeypatch):
    out = tmp_path / "out"
    spec = source(tmp_path / "input", "这个样本不会先发布")
    with monkeypatch.context() as m:
        m.setattr(Publication, "publish", interrupt_publish_with_error)
        with pytest.raises(RuntimeError):
            dataset.Dataset(dataset.Choice(out=out)).make([spec])
    with pytest.raises(FileNotFoundError):
        pin(out)
    assert not any((out / name).exists() for name in PRODUCTS)
    dataset.Dataset(dataset.Choice(out=out)).make([spec])
    check_bundle(out, "weave", "这个样本不会先发布")


def test_cli_stdin_rebuilds_and_supports_index_inside_output(tmp_path):
    out = tmp_path / "out"
    argv = [sys.executable, str(ROOT / "main.py"), "weave", "--in", "-", "--out", str(out),
            "--store", str(out), "--name", "pipe", "--license", "cc0"]
    first = subprocess.run(argv, cwd=ROOT, input="合成管道里的第一条正文\n",
                           capture_output=True, text=True, timeout=12)
    assert first.returncode == 0, first.stderr
    before = check_bundle(out, "pipe", "合成管道里的第一条正文", out)
    second = subprocess.run(argv, cwd=ROOT, input="合成管道里的第二条正文\n",
                            capture_output=True, text=True, timeout=12)
    assert second.returncode == 0, second.stderr
    assert check_bundle(out, "pipe", "合成管道里的第二条正文", out) != before
    assert "合成管道里的第一条正文" in (before / "bolt.jsonl").read_text(encoding="utf-8")
    assert mark(out)["key"] is None


def test_store_change_does_not_send_old_alias_to_wrong_index(tmp_path):
    out, old_store, new_store = (tmp_path / name for name in ("out", "oldstore", "newstore"))
    spec = source(tmp_path / "input", "独立合成内容")
    dataset.Dataset(dataset.Choice(out=out, store_dir=old_store, name="old")).make([spec])
    pinned = check_bundle(out, "old", "独立合成内容", old_store)
    dataset.Dataset(dataset.Choice(out=out, store_dir=new_store, name="new")).make([spec])
    check_bundle(out, "new", "独立合成内容", new_store)
    assert not (old_store / "index").exists()
    assert (pinned / "index" / "prefix.sqlite3").is_file()
