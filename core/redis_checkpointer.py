"""
Redis Checkpointer — 基于 Redis + JSON 的 LangGraph 状态持久化

替代默认的 MemorySaver(pickle)，实现：
1. 进程重启后 Agent 多轮对话状态不丢失
2. JSON 明文存储（可调试、安全审计、无反序列化风险）
3. Redis TTL 自动过期（默认 24 小时）
"""
import json
import logging
from typing import Optional, Any

from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    CheckpointTuple,
    Checkpoint,
    CheckpointMetadata,
)
from langchain_core.messages import messages_to_dict, messages_from_dict
from langchain_core.messages.base import BaseMessage
from langchain_core.runnables import RunnableConfig

from config.settings import settings

logger = logging.getLogger(__name__)

_SER_MSGS = "__msgs__"


class AsyncRedisSaver(BaseCheckpointSaver):
    """
    Redis Checkpointer — JSON 序列化，支持异步并发

    Redis Key 结构：
      agent:storage:{thread_id}  → JSON blob（完整状态快照）
      agent:writes:{thread_id}   → JSON blob（待处理写入）

    每个 thread 最多保留 50 个 checkpoint 快照，防止内存膨胀。
    """

    def __init__(self, redis_client):
        super().__init__()
        self._redis = redis_client

    # ==================== JSON 序列化 ====================

    @staticmethod
    def _default_encoder(obj):
        """json.dumps default handler：将 BaseMessage 转为可序列化 dict"""
        if isinstance(obj, BaseMessage):
            return {_SER_MSGS: messages_to_dict([obj])}
        # 兜底：未知类型存为 metadata（如 Send 对象等，通常为空列表）
        logger.debug("Non-JSON-serializable type in checkpoint: %s", type(obj).__name__)
        return {"__unserializable__": str(type(obj).__name__), "repr": repr(obj)[:500]}

    @staticmethod
    def _object_hook(dct):
        """json.loads object_hook：还原 BaseMessage"""
        if _SER_MSGS in dct:
            return messages_from_dict(dct[_SER_MSGS])[0]
        return dct

    def _dumps(self, obj) -> str:
        return json.dumps(obj, default=self._default_encoder, ensure_ascii=False)

    def _loads(self, data: str):
        return json.loads(data, object_hook=self._object_hook)

    # ==================== Redis I/O ====================

    def _storage_key(self, thread_id: str) -> str:
        return f"agent:storage:{thread_id}"

    def _writes_key(self, thread_id: str) -> str:
        return f"agent:writes:{thread_id}"

    async def _read_storage(self, thread_id: str) -> dict:
        if self._redis is None:
            return {}
        try:
            raw = await self._redis.get(self._storage_key(thread_id))
            return self._loads(raw) if raw else {}
        except Exception as e:
            logger.warning("Redis read storage failed for %s: %s", thread_id, e)
            return {}

    async def _write_storage(self, thread_id: str, data: dict) -> None:
        if self._redis is None:
            return
        try:
            key = self._storage_key(thread_id)
            await self._redis.setex(
                key, settings.REDIS_AGENT_TTL, self._dumps(data)
            )
        except Exception as e:
            logger.error("Redis write storage failed for %s: %s", thread_id, e)

    async def _read_writes(self, thread_id: str) -> dict:
        if self._redis is None:
            return {}
        try:
            raw = await self._redis.get(self._writes_key(thread_id))
            return self._loads(raw) if raw else {}
        except Exception as e:
            logger.warning("Redis read writes failed for %s: %s", thread_id, e)
            return {}

    async def _write_writes(self, thread_id: str, data: dict) -> None:
        if self._redis is None:
            return
        try:
            key = self._writes_key(thread_id)
            await self._redis.setex(
                key, settings.REDIS_AGENT_TTL, self._dumps(data)
            )
        except Exception as e:
            logger.error("Redis write writes failed for %s: %s", thread_id, e)

    # ==================== Checkpointer 接口 ====================

    async def aget_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        """获取指定 thread 的最新 checkpoint"""
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config.get("configurable", {}).get("checkpoint_ns", "")
        checkpoint_id = config.get("configurable", {}).get("checkpoint_id")

        storage = await self._read_storage(thread_id)
        ns_data = storage.get(checkpoint_ns, {})
        if not ns_data:
            return None

        if checkpoint_id:
            entry = ns_data.get(checkpoint_id)
        else:
            checkpoint_id = max(ns_data.keys())
            entry = ns_data[checkpoint_id]

        if not entry:
            return None

        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            },
            checkpoint=entry["checkpoint"],
            metadata=entry.get("metadata", {}),
            parent_config=entry.get("parent_config"),
            pending_writes=entry.get("pending_writes", []),
        )

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: dict,
    ) -> RunnableConfig:
        """保存 checkpoint"""
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config.get("configurable", {}).get("checkpoint_ns", "")
        checkpoint_id = checkpoint["id"]

        storage = await self._read_storage(thread_id)
        ns_data = storage.setdefault(checkpoint_ns, {})

        ns_data[checkpoint_id] = {
            "checkpoint": checkpoint,
            "metadata": metadata,
            "parent_config": config.get("configurable", {}).get("checkpoint_id"),
            "pending_writes": [],
        }

        # 每个 namespace 上限 50 个快照，防止内存膨胀
        if len(ns_data) > 50:
            oldest = min(ns_data.keys())
            del ns_data[oldest]

        await self._write_storage(thread_id, storage)

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: list,
        task_id: str,
    ) -> None:
        """保存待处理写入"""
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config.get("configurable", {}).get("checkpoint_ns", "")
        checkpoint_id = config.get("configurable", {}).get("checkpoint_id", "")

        all_writes = await self._read_writes(thread_id)
        ns_writes = all_writes.setdefault(checkpoint_ns, {})
        cp_writes = ns_writes.setdefault(checkpoint_id, {})
        cp_writes[task_id] = writes

        await self._write_writes(thread_id, all_writes)

    async def aget_writes(self, config: RunnableConfig) -> list:
        """获取待处理写入"""
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config.get("configurable", {}).get("checkpoint_ns", "")
        checkpoint_id = config.get("configurable", {}).get("checkpoint_id", "")

        all_writes = await self._read_writes(thread_id)
        ns_writes = all_writes.get(checkpoint_ns, {})
        cp_writes = ns_writes.get(checkpoint_id, {})

        result = []
        for writes in cp_writes.values():
            result.extend(writes)
        return result

    async def adelete_thread(self, thread_id: str) -> None:
        """清除指定 thread 的所有数据"""
        if self._redis is None:
            return
        try:
            await self._redis.delete(self._storage_key(thread_id))
            await self._redis.delete(self._writes_key(thread_id))
            logger.debug("Redis checkpointer deleted thread %s", thread_id)
        except Exception as e:
            logger.warning("Redis delete thread failed for %s: %s", thread_id, e)
