#!/usr/bin/env bash
# Let a DSA DCP decode take PD transfers on ROCm with Mooncake, as sgl-project/sglang's
# "Allow DSA DCP with PD disaggregation on ROCm Mooncake" does, and send that decode its
# whole indexer K, as "Send the whole DSA index-K to a DCP decode that replicates it"
# does: the image sends each decode rank only its own tokens' indexer K, which GLM-5.2's
# decode keeps whole on every rank, so answers break past the DSA top-k (2048 tokens).
set -eo pipefail
SGLANG=/sgl-workspace/sglang
python3 - $SGLANG/python/sglang/srt/arg_groups/model_overrides/deepseek_v2.py <<'PY'
import sys

path = sys.argv[1]
old = """    if cfg.disaggregation_mode != "null" and not platform.is_npu:
        raise ValueError("DSA DCP does not support PD disaggregation.")
"""
new = """    if (
        cfg.disaggregation_mode != "null"
        and not platform.is_npu
        and not (platform.is_hip and cfg.disaggregation_transfer_backend == "mooncake")
    ):
        raise ValueError(
            "DSA DCP supports PD disaggregation only on NPU and on ROCm with Mooncake."
        )
"""
source = open(path).read()
if new not in source:
    if source.count(old) != 1:
        sys.exit(f"{path}: the DSA DCP PD guard is not the one this patch replaces")
    open(path, "w").write(source.replace(old, new))
    print(f"{path}: DSA DCP allows PD disaggregation on ROCm with Mooncake")
PY

# Every worker applies it: the decode registers its indexer-K layout, the prefill reads it.
index_k=$(mktemp)
cat > "$index_k" <<'DIFF'
diff --git a/python/sglang/srt/disaggregation/ascend/conn.py b/python/sglang/srt/disaggregation/ascend/conn.py
index ce0eb59e59..5bb8c806fe 100644
--- a/python/sglang/srt/disaggregation/ascend/conn.py
@@ -398,6 +398,7 @@ class AscendKVManager(MooncakeKVManager):
         dst_attn_tp_size: Optional[int] = None,
         draft_rows_collapsed: bool = False,
         dsa_index_k: Optional[_DcpIndexK] = None,
+        dsa_index_k_replicated: bool = False,
     ) -> int:
         if not self._uses_page_interleaved_dcp():
             return super().send_kvcache_dcp(
@@ -419,6 +420,7 @@ class AscendKVManager(MooncakeKVManager):
                 dst_attn_tp_size=dst_attn_tp_size,
                 draft_rows_collapsed=draft_rows_collapsed,
                 dsa_index_k=dsa_index_k,
+                dsa_index_k_replicated=dsa_index_k_replicated,
             )
 
         src_kv_ptrs = self.kv_args.kv_data_ptrs
diff --git a/python/sglang/srt/disaggregation/base/conn.py b/python/sglang/srt/disaggregation/base/conn.py
index 8ed12a94bd..f4b73eb559 100644
--- a/python/sglang/srt/disaggregation/base/conn.py
@@ -123,6 +123,9 @@ class KVArgs:
     draft_window_pages: int = 0
     page_size: int
     draft_rows_dcp_collapsed: bool = False
+    # A DCP decode's DSA index-K holds every widened slot on every rank instead
+    # of only the rank's own tokens.
+    dsa_index_k_replicated: bool = False
     draft_kv_ring_paged: bool = False
     # for system dp
     system_dp_rank: int
diff --git a/python/sglang/srt/disaggregation/decode.py b/python/sglang/srt/disaggregation/decode.py
index a84d6b4717..91ece569a4 100644
--- a/python/sglang/srt/disaggregation/decode.py
@@ -96,7 +96,7 @@ from sglang.srt.disaggregation.utils import (
 )
 from sglang.srt.environ import envs
 from sglang.srt.layers.attention.linear.utils import pp_spec_stable_rows_enabled
-from sglang.srt.layers.dcp.layout import dsa_index_k_page_tokens
+from sglang.srt.layers.dcp.layout import dsa_index_k_page_tokens, dsa_shards_index_k
 from sglang.srt.managers.req_types import FINISH_ABORT
 from sglang.srt.managers.schedule_batch import NextBatchPlan, ScheduleBatch
 from sglang.srt.managers.scheduler_components.pool_stats_observer import (
@@ -942,6 +942,13 @@ class DecodePreallocQueue(DecodeHiCachePreallocMixin):
             draft_kv_ring=self.draft_kv_ring,
             empty_draft_kv_ring=get_spec().speculative_dflash_draft_kv_ring,
         )
+        # NPU decodes lay out a DCP index-K by their own page-interleaved rule.
+        kv_args.dsa_index_k_replicated = (
+            not _is_npu
+            and get_parallel().attn_dcp_size > 1
+            and StateType.DSA in (kv_args.state_types or [])
+            and not dsa_shards_index_k()
+        )
         if get_disagg().disaggregation_decode_host_receive_threshold < 1:
             pool = self.token_to_kv_pool
             group = self.tree_cache.host_pool_group
diff --git a/python/sglang/srt/disaggregation/mooncake/conn.py b/python/sglang/srt/disaggregation/mooncake/conn.py
index d044f373a1..43ebaf7f44 100644
--- a/python/sglang/srt/disaggregation/mooncake/conn.py
@@ -216,6 +216,8 @@ class KVArgsRegisterInfo:
     # Decode with a radix cache reuses draft KV beyond the sliding window;
     # a decode that does not say otherwise gets every draft page.
     dst_needs_full_draft_kv: bool = True
+    # A decode that does not say otherwise token-shards its DCP DSA index-K.
+    dst_dsa_index_k_replicated: bool = False
 
     @classmethod
     def from_zmq(cls, msg: List[bytes]):
@@ -275,6 +277,7 @@ class KVArgsRegisterInfo:
                 else None
             ),
             dst_needs_full_draft_kv=len(msg) <= 23 or msg[23] != b"0",
+            dst_dsa_index_k_replicated=len(msg) > 24 and msg[24] == b"1",
             # Note: always put the staging field at the final
             staging=StagingRegisterInfo.from_zmq_fields(msg, 15, slot_ids_index=19),
         )
@@ -328,6 +331,32 @@ class _DcpIndexK(msgspec.Struct, frozen=True):
     page_bytes: int
 
 
+def dcp_replicated_index_k_pages(
+    src_pages: npt.NDArray[np.int32],
+    dst_pages: npt.NDArray[np.int32],
+    *,
+    src_page_offset: int,
+    num_kv_tokens: int,
+    physical_page_size: int,
+    dcp_size: int,
+) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
+    """Prefill index-K pages and the decode pages they fill when the decode
+    replicates index-K over its widened slots.
+
+    A decode virtual page spans ``dcp_size`` index-K pages of the prefill's
+    size, so every prefill page maps whole onto one of them and the copy keeps
+    whatever layout the page holds (AITER preshuffles its keys).
+    """
+    num_pages = -(-num_kv_tokens // physical_page_size)
+    local = src_page_offset + np.arange(num_pages, dtype=np.int64)
+    src = np.asarray(src_pages, dtype=np.int64)[:num_pages]
+    dst = (
+        np.asarray(dst_pages, dtype=np.int64)[local // dcp_size] * dcp_size
+        + local % dcp_size
+    )
+    return src, dst
+
+
 def _dcp_draft_slice_copies(
     slices: Sequence[_DcpDraftSlice],
     *,
@@ -1860,6 +1889,7 @@ class MooncakeKVManager(StagingManagerMixin, CommonKVManager):
         dst_attn_tp_size: Optional[int] = None,
         draft_rows_collapsed: bool = False,
         dsa_index_k: Optional[_DcpIndexK] = None,
+        dsa_index_k_replicated: bool = False,
     ) -> int:
         if num_kv_tokens is None:
             raise ValueError("PD DCP transfer requires num_kv_tokens")
@@ -1906,18 +1936,56 @@ class MooncakeKVManager(StagingManagerMixin, CommonKVManager):
             num_kv_tokens=num_kv_tokens,
             draft_rows_collapsed=draft_rows_collapsed,
         )
+        index_k_copies: List[_DcpEntryCopy] = []
+        if dsa_index_k is not None and dsa_index_k_replicated and num_kv_tokens:
+            # Every decode rank scores all of index-K, so each one gets every
+            # token, not only the ones it owns.
+            units = group_units(
+                *group_concurrent_contiguous(
+                    *dcp_replicated_index_k_pages(
+                        prefill_kv_indices,
+                        dst_kv_indices,
+                        src_page_offset=src_page_offset,
+                        num_kv_tokens=num_kv_tokens,
+                        physical_page_size=physical_page_size,
+                        dcp_size=dst_dcp_size,
+                    )
+                )
+            )
+            index_k_copies = [
+                _DcpEntryCopy(
+                    src=src,
+                    src_offset=0,
+                    dst=dst,
+                    dst_offset=0,
+                    token_bytes=dsa_index_k.page_bytes,
+                    units=units,
+                )
+                for src, dst in zip(dsa_index_k.src_keys, dsa_index_k.dst_keys)
+            ]
         if plan.empty():
-            return 0
+            if not index_k_copies:
+                return 0
+            return self._transfer_copies(
+                mooncake_session_id, [c.to_copy() for c in index_k_copies]
+            )
 
-        entry_copies = self._dcp_target_copies(
-            plan=plan,
-            pack_buffer=pack_buffer,
-            src_ptrs=src_kv_ptrs[:num_target],
-            token_bytes=dcp_token_item_lens[:num_target],
-            src_keys=src_keys[:num_target],
-            dst_keys=dst_keys[:num_target],
+        entry_copies = (
+            self._dcp_target_copies(
+                plan=plan,
+                pack_buffer=pack_buffer,
+                src_ptrs=src_kv_ptrs[:num_target],
+                token_bytes=dcp_token_item_lens[:num_target],
+                src_keys=src_keys[:num_target],
+                dst_keys=dst_keys[:num_target],
+            )
+            + index_k_copies
         )
-        if dsa_index_k is not None and plan.target_src_token_indices.size:
+        if (
+            dsa_index_k is not None
+            and not dsa_index_k_replicated
+            and plan.target_src_token_indices.size
+        ):
             entry_copies += self._dsa_index_k_dcp_copies(
                 dsa_index_k,
                 plan.target_src_token_indices,
@@ -3545,6 +3613,7 @@ class MooncakeKVManager(StagingManagerMixin, CommonKVManager):
                                 dsa_index_k=self.dsa_index_k_dcp_entries(
                                     target_rank_registration_info
                                 ),
+                                dsa_index_k_replicated=target_rank_registration_info.dst_dsa_index_k_replicated,
                             )
                         elif (
                             self.is_mla_backend
@@ -4200,6 +4269,7 @@ class MooncakeKVManager(StagingManagerMixin, CommonKVManager):
             b"1" if self.kv_args.draft_rows_dcp_collapsed else b"0",
             str(self.kv_args.num_draft_entries).encode("ascii"),
             b"1" if self.decode_enable_radix_cache else b"0",
+            b"1" if self.kv_args.dsa_index_k_replicated else b"0",
         ]
 
     def build_receiver_metadata_message(
DIFF
if patch -p1 -d "$SGLANG" --dry-run --reverse --force --silent < "$index_k" >/dev/null 2>&1; then
  echo "$SGLANG: DSA DCP indexer K already replicated to the decode"
else
  patch -p1 -d "$SGLANG" --forward < "$index_k"
fi
rm -f "$index_k"
