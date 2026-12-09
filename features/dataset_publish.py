"""为 weave 发布正文、拒收、卡、指纹和可选索引，保证它们共享一个代次。"""

import hashlib
import json
import os
import re
import shutil
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

from utils.fail import fail


PRODUCTS = ("bolt.jsonl", "rejects.jsonl", "fingerprint.json", "card.json")
STATE = ".weave-state"
INDEX_STATE = ".weave-index"
LOCK = ".weave.lock"
GENERATION = re.compile(r"g-[0-9a-f]{32}")
FORMAT = 1
OUTPUT_VERSION = 1  # 产物语义变更时升版本，让旧断点失效，但仍能保留上一代。


def _token(path: Path) -> str:
    return hashlib.sha256(os.fsencode(path)).hexdigest()


def _digest(path: Path, *, sync: bool = False) -> list:
    with path.open("rb") as handle:
        stamp = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            stamp.update(block)
        if sync:
            os.fsync(handle.fileno())
        return [os.fstat(handle.fileno()).st_size, stamp.hexdigest()]


def _sync_dir(path: Path) -> None:
    handle = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def _atomic_link(path: Path, target) -> None:
    pending = path.with_name(f".weave-link-{uuid4().hex}")
    try:
        pending.symlink_to(target)
        os.replace(pending, path)
        _sync_dir(path.parent)
    finally:
        pending.unlink(missing_ok=True)


def _marked_link(path: Path, target) -> bool:
    return path.is_symlink() and path.readlink() == Path(target)


def pin(out: Path) -> Path:
    """固定一个已发布代次，多文件读者用返回路径读取，不再跟随 current。"""
    state = Path(out).resolve() / STATE
    target = (state / "current").readlink()
    if target != Path("legacy") and not GENERATION.fullmatch(str(target)):
        fail("input", "不认识的 weave 代次指针")
    if not (state / target).is_dir() or (state / target).is_symlink():
        fail("input", "weave 代次指针未指向完整目录")
    return state / target


class Publication:
    """按目录序加锁，准备并校验完整代次，最后只切换一个文件系统指针。"""

    def __init__(self, out: Path, store: Path | None) -> None:
        self.out = out.resolve()
        self.store = store.resolve() if store is not None else None
        self.state = self.out / STATE
        if self.store is not None and (
            any(self.store.is_relative_to(self.out / name) for name in (*PRODUCTS, STATE))
            or any(self.out.is_relative_to(self.store / name) for name in ("index", INDEX_STATE))
        ):
            fail("input", "--out 与 --store 的受管产物路径不能重叠")
        self.marker = self.state / "pending.json"
        self.bucket = self.store / INDEX_STATE / _token(self.out) if self.store is not None else None
        self.index_alias = "index-" + _token(self.store) if self.store is not None else None
        self.roots = {self.out, self.store} - {None}
        self._locks = ExitStack()

    def __enter__(self):
        try:
            from fcntl import LOCK_EX, flock
        except ImportError:
            fail("missing", "weave 的事务发布需要 POSIX 文件锁和符号链接")
        with ExitStack() as held:
            # 跨进程共享稳定锁文件；达到不同目录的写者用同一排序，防止互等。
            for root in sorted(self.roots):
                existed = root.is_dir()
                root.mkdir(parents=True, exist_ok=True)
                if not existed:
                    _sync_dir(root.parent)
                lock = root / LOCK
                if lock.is_symlink() or (lock.exists() and not lock.is_file()):
                    fail("input", f"weave 锁需要普通文件: {lock}")
                guard = held.enter_context(lock.open("a+b"))
                flock(guard.fileno(), LOCK_EX)
            if self.state.is_symlink():
                fail("input", "weave 状态目录不能是符号链接")
            self.state.mkdir(exist_ok=True)
            _sync_dir(self.out)
            self._aliases()  # 目录已锁；拒绝会踩别处的布局，不先读一遍语料才失败。
            if self.bucket is not None:
                if self.bucket.parent.is_symlink() or self.bucket.is_symlink():
                    fail("input", "weave 索引状态目录不能是符号链接")
                self.bucket.mkdir(parents=True, exist_ok=True)
            self._locks = held.pop_all()
        return self

    def __exit__(self, *exc):
        return self._locks.__exit__(*exc)

    def key(self, specs: list, choice: dict) -> str | None:
        """本地文件用路径和字节确认断点；stdin/HTTP 重新读取，不声称能重放。"""
        protected = [self.state, *(self.out / key for key in PRODUCTS), self.out / "loom.jsonl"]
        protected.extend(root / LOCK for root in self.roots)
        if self.store is not None:
            protected.extend((self.store / INDEX_STATE, self.store / "index"))

        def check(path: Path) -> None:
            resolved = path.resolve()
            if any(
                resolved.is_relative_to(dest) or (path.is_dir() and dest.is_relative_to(resolved))
                for dest in protected
            ):
                fail("input", f"输入与 weave 写入路径重叠: {path}", hint="把输入、产物和索引放到不重叠的位置")

        replayable = all(spec != "-" and not spec.startswith(("http://", "https://")) for spec in specs)
        signature = hashlib.sha256()
        signature.update(json.dumps([OUTPUT_VERSION, choice, specs], sort_keys=True, ensure_ascii=True).encode())
        for spec in specs:
            if spec == "-" or spec.startswith(("http://", "https://")):
                continue
            path = Path(spec)
            check(path)
            if not path.exists():
                fail("input", f"找不到 {path}", hint="核对路径，或用 - 走标准输入")
            if not (path.is_dir() or path.is_file()):
                fail("input", f"不是普通文件或目录: {path}")
            children = sorted(child for child in path.rglob("*") if child.is_file()) if path.is_dir() else [path]
            for child in children:
                check(child)
                if replayable:
                    signature.update(json.dumps([spec, str(child), _digest(child)]).encode())
        return signature.hexdigest() if replayable else None

    def load(self, key: str | None) -> dict | None:
        if self.marker.is_symlink():
            fail("input", "weave 断点不能是符号链接")
        if not self.marker.exists():
            return None
        try:
            pending = json.loads(self.marker.read_text(encoding="utf-8"))
            if not isinstance(pending, dict) or pending.get("format") != FORMAT:
                fail("input", "不支持的 weave 断点版本")
            if not isinstance(pending.get("generation"), str) or not GENERATION.fullmatch(pending["generation"]):
                fail("input", "无效的 weave 断点代次")
            if key is not None and pending.get("key") == key and pending.get("store") == self._store_name():
                try:
                    if isinstance(pending.get("files"), dict) and pending["files"] == self._files(pending["generation"]):
                        return pending
                except (FileNotFoundError, NotADirectoryError):
                    pass  # 内容不完整，丢弃尚未发布的断点，重新读输入。
            active = self.state / "current"
            if not active.is_symlink() or active.readlink() != Path(pending["generation"]):
                self._discard(pending)
            return None
        except (json.JSONDecodeError, UnicodeDecodeError) as bad:
            fail("input", f"损坏的 weave 断点: {bad}")

    def _store_name(self) -> str | None:
        return str(self.store) if self.store is not None else None

    def _write_marker(self, pending: dict) -> None:
        stage = self.state / "pending.json.next"
        try:
            with stage.open("w", encoding="utf-8") as handle:
                json.dump(pending, handle, ensure_ascii=False, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(stage, self.marker)
            _sync_dir(self.state)
        finally:
            stage.unlink(missing_ok=True)

    def _discard(self, pending: dict) -> None:
        # 只删这份 marker 所登记的未发布代次，不跟随符号链接或清理别的 --store。
        paths = [self.state / pending["generation"]]
        if self.bucket is not None and pending.get("store") == self._store_name():
            paths.append(self.bucket / pending["generation"])
        for path in paths:
            if path.exists() and path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
                _sync_dir(path.parent)

    def new(self, key: str | None) -> tuple[dict, Path, Path | None]:
        name = "g-" + uuid4().hex
        stage = self.state / name
        pending = {"format": FORMAT, "generation": name, "store": self._store_name(), "key": key}
        # 先记代次再写；硬中断时，下一个写进程知道哪个目录是未完成的私有产物。
        self._write_marker(pending)
        stage.mkdir()
        index = self.bucket / name if self.bucket is not None else None
        if index is not None:
            index.mkdir()
            (stage / "index").symlink_to(index)
            (stage / self.index_alias).symlink_to("index")
        return pending, stage, index

    def _files(self, name: str, *, sync: bool = False) -> dict:
        stage = self.state / name
        if stage.is_symlink() or any((stage / product).is_symlink() for product in PRODUCTS):
            fail("input", "weave 代次和正文必须是本地目录与普通文件")
        files = {product: _digest(stage / product, sync=sync) for product in PRODUCTS}
        if self.bucket is not None:
            index = self.bucket / name
            if (
                index.is_symlink()
                or not _marked_link(stage / "index", index)
                or not _marked_link(stage / self.index_alias, "index")
            ):
                raise FileNotFoundError("断点索引链接缺失")
            for path in sorted(index.iterdir()):
                if not path.is_file() or path.is_symlink():
                    fail("input", f"断点索引包含非文件项: {path}")
                files["index/" + path.name] = _digest(path, sync=sync)
            if sync:
                for directory in (index, self.bucket, self.bucket.parent, self.store):
                    _sync_dir(directory)
        if sync:
            _sync_dir(stage)
        return files

    def finish(self, pending: dict) -> None:
        pending["files"] = self._files(pending["generation"], sync=True)
        self._write_marker(pending)  # 先持久化正文/索引，再留下可复验的完整断点。

    def _aliases(self) -> dict:
        current = self.state / "current"
        aliases = {self.out / name: Path(STATE) / "current" / name for name in PRODUCTS}
        if self.store is not None:
            aliases[self.store / "index"] = Path(os.path.relpath(current / self.index_alias, self.store))
        for path, link in aliases.items():
            if path.is_symlink() and not _marked_link(path, link):
                fail("input", f"不会覆盖不属于该 weave 的符号链接: {path}")
            if path.is_symlink() or not path.exists():
                continue
            if path.name == "index":
                if not path.is_dir() or (
                    any(path.iterdir()) and not (path / "index.json").is_file()
                ):
                    fail("input", f"不会覆盖不是 weave 索引的数据: {path}")
            elif not path.is_file() or current.is_symlink() and current.readlink() != Path("legacy"):
                fail("input", f"不会覆盖不是 weave 产物的路径: {path}")
        return aliases

    def publish(self, pending: dict) -> None:
        current = self.state / "current"
        aliases = self._aliases()
        legacy = self.state / "legacy"
        if current.is_symlink():
            active = pin(self.out)
        elif current.exists():
            fail("input", "weave 代次指针不能覆盖普通文件")
        else:
            active = legacy if legacy.exists() or any(
                path.exists() and not path.is_symlink() for path in aliases
            ) else None

        # 首次采用旧版非链接产物时，先保留原内容，再把常用名字接到指针上。
        if active == legacy:
            if legacy.is_symlink():
                fail("input", "weave 旧产物目录不能是符号链接")
            legacy.mkdir(exist_ok=True)
            for name in PRODUCTS:
                direct, old = self.out / name, legacy / name
                if direct.is_file() and not direct.is_symlink() and not old.exists():
                    os.link(direct, old)
            _sync_dir(legacy)
            if not current.is_symlink():
                _atomic_link(current, "legacy")
        if self.store is not None:
            direct, backup = self.store / "index", self.bucket / "legacy"
            if active == legacy and not direct.is_symlink() and (direct.is_dir() or backup.is_dir()):
                # 旧目录不能原子换成链接。先保留它；若在更换途中中断，下一次从备份接回。
                if not (active / "index").is_symlink():
                    _atomic_link(active / "index", backup)
                _atomic_link(active / self.index_alias, backup)
            if not direct.is_symlink() and direct.is_dir():
                if backup.exists():
                    fail("input", f"旧索引备份与源同时存在，不会覆盖: {backup}")
                os.replace(direct, backup)
                _sync_dir(backup.parent)
                _sync_dir(direct.parent)
        for path, target in aliases.items():
            if not _marked_link(path, target):
                _atomic_link(path, target)
        if active != self.state / pending["generation"]:
            _atomic_link(current, pending["generation"])  # 这一处是发布线，四件产物与索引一起切换。
