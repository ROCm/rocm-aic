# SPDX-License-Identifier: Apache-2.0
"""OffloadingConnector, declaring that the KV cache is exported as fds.

vLLM decides how to allocate its extensible KV cache from what the KV
connector says it does with the memory. OffloadingConnector says it only
touches it in process, so the cache's allocations are created without an
export handle type and no dma-buf can be had for them. This subclass says the
memory is exported through POSIX fds, which makes them exportable, and one
allocation per segment. Nothing else differs::

    "kv_connector": "NvmeOffloadingConnector",
    "kv_connector_module_path": "kv_nvme_offload.connector"

With vLLM's plain KV cache (``--no-enable-extensible-kv-cache``) the stock
OffloadingConnector is enough.
"""

from vllm.config.kv_transfer import KVCacheAccess, KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)


class NvmeOffloadingConnector(OffloadingConnector):
    @classmethod
    def kv_cache_access(cls, kv_transfer_config: KVTransferConfig) -> KVCacheAccess:
        return KVCacheAccess.EXPORTS_FD
