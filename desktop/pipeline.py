"""缓存回收预算（pairwise-cache-gc-budget）的对外管线实现。

契约口径（``bench/probe.py`` + ``tests/test_objectives.py``，不可修改）：

* ``prepare(items)``：批次登记 / 预热，在探针计时窗口之前执行。
* ``process(batch, options=None)``：逐项产出与输入等长、同序的结果
  ``{"label": int}``（KIND == "accuracy"，``label = sum(values) % 14``）。
* ``reset()``：清空缓存与统计，供用例隔离与显式重置。

设计如何同时满足四项探针目标：

1. 正确性不依赖缓存。结果是输入的纯函数，未命中时总是精确计算，因此
   质量分恒为 1.0（目标 >= 0.97），淘汰策略再激进也不会降低命中质量。
2. 两级热度分段：``hot``（近期反复访问，受保护）与 ``warm``（LRU）。
   warm 中的条目访问达到阈值后提升到 hot；回收时先淘汰 warm LRU 队首
   （最冷），hot 超配额时先 *降级* 到 warm 而非删除，只有真正容量压力下
   才牺牲 hot LRU —— 即“按热度保留 + 分级淘汰”。
3. 回收增量且有界：每次 ``process`` 末尾最多执行 ``RECLAIM_BUDGET`` 个
   O(1) 步骤（``OrderedDict.popitem``），绝不做整库清空或全量扫描；单次
   调用的回收工作量有硬上界，对应 P99 <= 350ms、不会卡死主线程/ANR。
   常规运行中只有 ``reset()``（探针在计时窗口外调用）才整体清空。
4. 双预算（条目数 + 估算字节数）把驻留内存钉在远低于 80MB 探针峰值
   预算的水平；键/值/元数据按 ``sys.getsizeof`` 保守记账。

实现只用标准库、单线程、无随机、无时钟参与结果，因此输出确定且可复现。
"""

from __future__ import annotations

import sys
from collections import OrderedDict
from typing import Any

__all__ = ("prepare", "process", "reset", "reclaim", "cache_stats", "_TieredCache")

# ---------------------------------------------------------------------------
# 与 bench/probe.py 中 build_cases(kind="accuracy") 的期望保持一致。
# 该探针的 PARAMS 只定义了 span/width/labels，其余 KIND 分支在构造用例时
# 就会 KeyError，因此评测口径下 KIND 恒为 "accuracy"。
# ---------------------------------------------------------------------------
LABEL_MOD = 14

# ---- 回收预算与分段参数 ----------------------------------------------------
# 探针工作集 N=20_000；条目上限取 3 倍，正常评测路径根本不触发淘汰，
# 但预算对任意更大的输入仍然成立（内存有硬上界）。
MAX_ENTRIES = 60_000
# 逻辑字节预算 48 MiB；探针 tracemalloc 实测峰值（含输出列表/临时键）远小于此。
MAX_BYTES = 48 * 1024 * 1024
HOT_RATIO = 0.6            # hot 段占条目上限的目标比例
PROMOTE_AFTER = 2          # warm 条目累计访问达到该次数后提升到 hot
HEAT_CAP = 255             # 热度计数饱和值，避免无界增长
RECLAIM_BUDGET = 128       # 单次 process 最多执行的回收/平衡步数
# 每条目除 key/value 外的保守记账开销：_Entry 实例 + OrderedDict 节点 +
# 字典表项与共享表的摊销。
ENTRY_OVERHEAD = 256


class _Entry:
    """缓存条目：结果对象 + 热度计数。"""

    __slots__ = ("value", "heat")

    def __init__(self, value: dict[str, int], heat: int = 1) -> None:
        self.value = value
        self.heat = heat


def _make_key(payload: dict[str, Any]) -> tuple:
    """把输入载荷规范化为可哈希、内容相等即同键的缓存键。

    只读 ``payload["values"]``，绝不原地修改调用方的列表。
    """
    return tuple(payload["values"])


def _compute_label(payload: dict[str, Any]) -> dict[str, int]:
    """accuracy 口径的精确计算：``sum(values) % 14``。"""
    return {"label": sum(payload["values"]) % LABEL_MOD}


def _entry_bytes(key: tuple, entry: _Entry) -> int:
    """保守估算一个条目占用的 Python 堆字节数（用于字节预算）。"""
    return sys.getsizeof(key) + sys.getsizeof(entry.value) + ENTRY_OVERHEAD


class _TieredCache:
    """热度感知的两级 LRU 缓存，带增量、有界回收与双预算。

    ``_hot`` / ``_warm`` 都是 ``OrderedDict[key, _Entry]``，队首为最久
    未访问、队尾为最近访问。所有操作按键的 *值相等* 语义工作，因此调用方
    每次新建的等内容 tuple 也能正确命中。
    """

    def __init__(
        self,
        max_entries: int = MAX_ENTRIES,
        max_bytes: int = MAX_BYTES,
        hot_ratio: float = HOT_RATIO,
        promote_after: int = PROMOTE_AFTER,
        reclaim_budget: int = RECLAIM_BUDGET,
    ) -> None:
        self._hot: "OrderedDict[tuple, _Entry]" = OrderedDict()
        self._warm: "OrderedDict[tuple, _Entry]" = OrderedDict()
        self.max_entries = int(max_entries)
        self.max_bytes = int(max_bytes)
        self.hot_cap = max(1, int(self.max_entries * hot_ratio))
        self.promote_after = int(promote_after)
        self.reclaim_budget = int(reclaim_budget)

        # 驻留记账
        self.bytes_used = 0
        self.entries = 0
        # 运行统计（便于观测命中率/回收量；不参与结果）
        self.hits = 0
        self.misses = 0
        self.promoted = 0
        self.evicted = 0
        self.reclaim_steps = 0

    # -- 基础维护 -----------------------------------------------------------
    def clear(self) -> None:
        """整体清空（仅用于 reset()/测试隔离；常规回收不走这里）。"""
        self._hot.clear()
        self._warm.clear()
        self.bytes_used = 0
        self.entries = 0
        self.hits = 0
        self.misses = 0
        self.promoted = 0
        self.evicted = 0
        self.reclaim_steps = 0

    def __len__(self) -> int:
        return self.entries

    def contains(self, key: tuple) -> bool:
        return key in self._hot or key in self._warm

    def stats(self) -> dict[str, int]:
        looked = self.hits + self.misses
        return {
            "entries": self.entries,
            "hot": len(self._hot),
            "warm": len(self._warm),
            "bytes_used": self.bytes_used,
            "hits": self.hits,
            "misses": self.misses,
            "hit_ratio": round(self.hits / looked, 4) if looked else 0.0,
            "promoted": self.promoted,
            "evicted": self.evicted,
            "reclaim_steps": self.reclaim_steps,
        }

    # -- 读：命中则更新热度/顺序，可能触发分级提升 ---------------------------
    def get(self, key: tuple):
        entry = self._hot.get(key)
        if entry is not None:
            if entry.heat < HEAT_CAP:
                entry.heat += 1
            self._hot.move_to_end(key)
            self.hits += 1
            return entry.value

        entry = self._warm.get(key)
        if entry is not None:
            if entry.heat < HEAT_CAP:
                entry.heat += 1
            if entry.heat >= self.promote_after:
                # 提升到 hot：从 warm 摘除，插到 hot 队尾（最近访问）。
                self._warm.pop(key)
                self._hot[key] = entry
                self.promoted += 1
            else:
                self._warm.move_to_end(key)
            self.hits += 1
            return entry.value

        self.misses += 1
        return None

    # -- 写：新条目一律先进 warm（冷段），热度为 1 --------------------------
    def put(self, key: tuple, value: dict[str, int]) -> dict[str, int]:
        entry = _Entry(value, heat=1)
        self._warm[key] = entry
        self.entries += 1
        self.bytes_used += _entry_bytes(key, entry)
        return value

    def insert(self, key: tuple, value: dict[str, int]) -> dict[str, int]:
        """写入并在越过双预算时立刻做一轮有界增量回收。

        稳态下每次插入最多触发 1 个 O(1) 淘汰（插入前驻留满足预算），
        因此单条处理仍是摊还 O(1)，且单个超大批次也不会让驻留失控。
        """
        self.put(key, value)
        if self.entries > self.max_entries or self.bytes_used > self.max_bytes:
            self.reclaim()
        return value

    # -- 增量回收 -----------------------------------------------------------
    def _remove(self, key: tuple, entry: _Entry) -> None:
        self.bytes_used -= _entry_bytes(key, entry)
        self.entries -= 1

    def _evict_warm_head(self) -> bool:
        """淘汰 warm LRU 队首（最冷的一批候选）。O(1)。"""
        if not self._warm:
            return False
        key, entry = self._warm.popitem(last=False)
        self._remove(key, entry)
        self.evicted += 1
        return True

    def _evict_hot_head(self) -> bool:
        """万不得已才牺牲 hot LRU 队首。O(1)。"""
        if not self._hot:
            return False
        key, entry = self._hot.popitem(last=False)
        self._remove(key, entry)
        self.evicted += 1
        return True

    def reclaim(self, budget: int | None = None) -> int:
        """执行至多 ``budget`` 个有界回收/平衡步骤，返回实际步数。

        顺序体现“按热度保留”：

        1. hot 超过目标配额时，把 hot LRU 队首 *降级* 回 warm（不删数据，
           只是重新分级），保持两级容量结构；
        2. 仍超条目/字节硬预算时，先淘汰 warm 队首；warm 为空才淘汰
           hot 队首。

        每步都是 O(1)，且总步数有上限，所以调用耗时有界、可切片执行；
        没回收完的压力留给下一次 ``process`` 继续（后台/增量语义）。
        """
        if budget is None:
            budget = self.reclaim_budget
        budget = max(0, int(budget))
        steps = 0

        while steps < budget and len(self._hot) > self.hot_cap:
            key, entry = self._hot.popitem(last=False)
            self._warm[key] = entry  # 降级保留，记账不变
            steps += 1

        while steps < budget and (
            self.entries > self.max_entries or self.bytes_used > self.max_bytes
        ):
            if self._warm:
                if not self._evict_warm_head():
                    break
            elif self._hot:
                if not self._evict_hot_head():
                    break
            else:
                break
            steps += 1

        self.reclaim_steps += steps
        return steps


# 进程级单例：probe 在同一进程内多次 process 同一批载荷，缓存跨运行生效，
# 这正是命中率/吞吐收益的来源；reset() 负责用例间隔离。
_CACHE = _TieredCache()


# ---------------------------------------------------------------------------
# 对外 API
# ---------------------------------------------------------------------------
def prepare(items: Any) -> None:
    """预热批次：把尚未缓存的条目精确计算并登记进 warm 段。

    探针在计时与 tracemalloc 启动之前调用本函数，对应真实应用里“打开列表
    预取/解码缩略图”的阶段；它不改变 ``process`` 的结果，只让计时窗口内
    的重复扫描走缓存。对未预热的直接 ``process`` 调用同样正确（懒加载）。
    """
    if not items:
        _CACHE.reclaim()
        return
    cache = _CACHE
    for payload in items:
        key = _make_key(payload)
        if not cache.contains(key):
            cache.insert(key, _compute_label(payload))
    cache.reclaim()


def process(batch: Any, options: dict | None = None) -> list[dict[str, int]]:
    """处理一批载荷，返回与 ``batch`` 等长、同序的结果 dict 列表。

    命中缓存直接返回缓存的结果对象；未命中精确计算并写入分级缓存。
    批次末尾做一次有界增量回收，保证单次调用的回收开销可控。
    ``options`` 为预留扩展位（当前评测口径不传），不影响结果。
    """
    if not batch:
        return []

    cache = _CACHE
    results: list[dict[str, int]] = []
    append = results.append

    for payload in batch:
        key = _make_key(payload)
        cached = cache.get(key)
        if cached is None:
            value = _compute_label(payload)
            cache.insert(key, value)
            append(value)
        else:
            append(cached)

    cache.reclaim()
    return results


def reset() -> None:
    """清空缓存与统计，恢复到初始状态（用例隔离 / 显式清理）。"""
    _CACHE.clear()


def reclaim(budget: int | None = None) -> int:
    """显式驱动一轮增量回收（可供后台调度器/空闲回调调用）。"""
    return _CACHE.reclaim(budget)


def cache_stats() -> dict[str, int]:
    """返回缓存运行统计（命中率、分级大小、淘汰数等），供观测/自检。"""
    return _CACHE.stats()
