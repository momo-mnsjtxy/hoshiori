"""数据集：一趟 weave 的产物目录由它建、由它写，别的文件不碰这些产物。

调用示例：
  from features.dataset import Dataset, Choice
  choice = Choice(out=Path("bolt"), name="zh-mix", license="cc0", fake_files=["made.jsonl"])
  job = Dataset(choice)
  counts = job.make(["data/a.jsonl", "data/b.jsonl"])
  counts.summary()      # {"read": 207, "kept": 182, "kept_fake": 18, …}

产物固定四样，全在 out 目录里：
  bolt.jsonl       收下的正文，一行一条，训练只吃这个
  rejects.jsonl    拒收的，带原因码和出处，方便回头查数据
  fingerprint.json 整份数据的指纹
  card.json        数据集卡：来源、许可、条数、指纹、去重参数

为什么产物写盘只放在这个文件：改产物格式时只改一处，接手者也知道产物谁负责。
"""

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from features import clean, duplicate, fingerprint, source
from features.dataset_publish import Publication
from features.sample import Policy, Refused, read as read_sample
from utils import logs
from utils.fail import fail


@dataclass
class Choice:
    """这一趟怎么跑。由命令行填，ui 层不另存一份。"""

    out: Path = Path("bolt")  # 产物目录
    name: str = "weave"  # 数据集名，进卡片
    license: str = "unknown"  # 来源许可，进卡片；留 unknown 会被后续校验拦
    policy: Policy = field(default_factory=Policy)  # 收样本的规矩
    rule: duplicate.Rule = field(default_factory=duplicate.Rule)  # 判重的规矩
    algo: str = "sha256"  # 指纹算法
    keep_duplicates: bool = False  # 判掉的要不要也留进 bolt
    dry_run: bool = False  # 只跑流程，产物照样写，卡片里标注
    store_dir: Path = None  # 去重索引落盘的目录，给了就落在 <store_dir>/index；None 只在内存
    fake_files: list = field(default_factory=list)  # 合成样本来源；不给就保持原来的流式路径
    fake_ratio: float = 0.1  # 混合结果里合成样本的目标占比


@dataclass
class Counts:
    """这一趟的账。"""

    read: int = 0
    kept: int = 0
    kept_fake: int = 0
    duplicated: int = 0
    refused: dict = field(default_factory=dict)  # 原因码 → 条数

    def refuse(self, code: str) -> None:
        self.refused[code] = self.refused.get(code, 0) + 1

    def summary(self) -> dict:
        total = self.read or 1  # 防除零，读 0 条时按 1 算比例
        return {
            "read": self.read,
            "kept": self.kept,
            "kept_fake": self.kept_fake,
            "duplicated": self.duplicated,
            "refused": dict(self.refused),
            "keep_rate": round(self.kept / total, 4),
            "dup_rate": round(self.duplicated / total, 4),
        }


class Dataset:
    """一趟 weave。一次 job 用一个实例。"""

    def __init__(self, choice: Choice) -> None:
        self.choice = choice
        self.counts = Counts()

    def make(self, specs: list) -> Counts:
        """先准备完整代次，再发布；中途失败不会覆盖上一趟的正文、卡或索引。"""
        real_files = [str(spec) for spec in specs]
        fake_files = [str(spec) for spec in self.choice.fake_files]
        self._specs = real_files + fake_files
        if not self._specs:
            fail("input", "没有任何来源，卡片出不来")
        choice = asdict(self.choice)
        choice.pop("out")  # 路径由发布器负责，剩下是影响结果的选项。
        choice.pop("store_dir")
        choice["fake_files"] = fake_files

        with Publication(self.choice.out, self.choice.store_dir) as bundle:
            key = bundle.key(self._specs, choice)
            pending = bundle.load(key)
            if pending is not None:
                card = bundle.state / pending["generation"] / "card.json"
                counts = json.loads(card.read_text(encoding="utf-8"))["counts"]
                self.counts = Counts(**{one.name: counts[one.name] for one in fields(Counts)})
                logs.done("weave", "使用校验通过的检查点", generation=pending["generation"])
            else:
                # 旧索引只服务旧版正文，不能拿其行号给新的从零构建去重。
                pending, self._stage, index = bundle.new(key)
                self._build(real_files, fake_files, index)
                if key is not None and bundle.key(self._specs, choice) != key:
                    fail("input", "输入在 weave 构建期间改变", hint="等输入写完后再运行")
                bundle.finish(pending)
            bundle.publish(pending)
            return self.counts

    def _build(self, real_files: list, fake_files: list, index: Path | None) -> None:
        self.counts = Counts()
        self._stamp = fingerprint.Stamp(self.choice.algo)
        self._dup = duplicate.Duplicate(replace(self.choice.rule), store=index)
        try:
            with (
                (self._stage / "bolt.jsonl").open("w", encoding="utf-8") as kept,
                (self._stage / "rejects.jsonl").open("w", encoding="utf-8") as refused,
            ):
                if fake_files:
                    real = list(self._records(real_files, is_fake=False))
                    fake = list(self._records(fake_files, is_fake=True))
                    records = clean.blend(real, fake, self.choice.fake_ratio)
                else:
                    records = self._records(real_files, is_fake=False)
                for record, where, is_fake in records:
                    self._one(record, where, kept, refused, is_fake)
            self._finish()
            self._dup.save()  # 正文、清单和冷索引都写完，才允许提交准备断点。
        finally:
            self._dup.close()

    def _records(self, specs: list, is_fake: bool):
        """依次读取一组来源，并给每条记录带上真实/合成类别。"""
        for spec in specs:                                                      # 一个来源一趟，来源之间互不影响
            logs.step("weave", "开始读", source=spec)                           # 面板显示当前读到哪里
            for record, where in source.read(spec):                             # 来源层统一处理文件、目录和链接
                yield record, where, is_fake                                    # 类别只在数据集内部随记录走
            logs.done("weave", "读完", source=spec)                            # 一份来源完整读完才报完成

    def _one(self, record: dict, where: str, kept, refused, is_fake: bool) -> None:
        """处理一条：收不下的进拒收档，收得下但重复的按开关处理。"""
        self.counts.read += 1
        try:
            sample = read_sample(record, self.choice.policy)  # 规范化，不合格抛 Refused
        except Refused as bad:
            self.counts.refuse(bad.code)  # 记原因码
            _put(refused, {"reason": bad.code, "detail": bad.detail, "origin": where})
            return
        hit = self._dup.check(sample["text"])  # 跟已收的比，重复返回对谁的下标
        if hit is not None:
            self.counts.duplicated += 1
            if not self.choice.keep_duplicates:  # 默认判掉就不留
                _put(refused, {"reason": "duplicate", "detail": str(hit), "origin": where})
                return
            sample["dup_of"] = hit  # 留的时候标上跟谁重，训练可以后处理
        sample["origin"] = where  # 出处跟着正文走，方便回查
        self._stamp.feed(sample["text"])  # 只有真正收下的才进指纹
        _put(kept, sample)
        self.counts.kept += 1
        if is_fake:  # 合成样本是总收下数的子集，单列给数据卡看
            self.counts.kept_fake += 1
        if self.counts.kept % 1000 == 0:  # 每千条报一次进度，别静默太久
            logs.step("weave", "已收", kept=self.counts.kept, read=self.counts.read)

    def _finish(self) -> None:
        """写指纹和卡片。卡片缺字段会当场报错，不留半张。"""
        stamp = self._stamp.seal()
        (self._stage / "fingerprint.json").write_text(json.dumps(stamp, ensure_ascii=False, indent=2), encoding="utf-8")
        card = {
            "schema": "itoguchi/1",  # 卡片格式版本
            "name": self.choice.name,
            "license": self.choice.license,
            "sources": [{"uri": spec, "license": self.choice.license} for spec in self._specs],
            "counts": self.counts.summary(),
            "fingerprint": stamp["content"],
            "dedup": f"阈值 {self.choice.rule.threshold} / 窗口 {self.choice.rule.size} / 指纹 {self.choice.rule.count}",
            "dry_run": self.choice.dry_run,
        }
        (self._stage / "card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")


def _put(handle, payload: dict) -> None:
    """往打开的档里写一行 JSON。"""
    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
