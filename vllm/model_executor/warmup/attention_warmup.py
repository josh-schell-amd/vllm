# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.worker.gpu.warmup import (
    run_context_prefill_warmup,
    run_mixed_prefill_decode_warmup,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

# Below the 4096-token KV length at which AITER's MQA-logits kernels switch
# configs, so the two context steps reach both.
_SHORT_CONTEXT_TOKENS = 1024


def mixed_batch_attention_warmup(worker: "Worker", num_tokens: int = 16) -> None:
    """Run a mixed prefill+decode batch to warm up both attention paths."""
    num_tokens = min(
        num_tokens,
        worker.scheduler_config.max_num_batched_tokens,
        worker.model_config.max_model_len,
    )
    if not run_mixed_prefill_decode_warmup(
        worker.model_runner,
        worker.execute_model,
        worker.sample_tokens,
        num_tokens,
    ):
        logger.info_once(
            "Skipping mixed prefill+decode attention warmup; attention kernels "
            "will be loaded on the first request."
        )


def context_attention_warmup(worker: "Worker") -> None:
    """Run a full-budget prefill, then prefills over short and long cached
    context.

    Chunked prefill continuations and prefix cache hits launch kernels that
    steps starting from an empty prefix never reach: paged KV and indexer
    gathers, extend and ragged sparse prefill, and prefix-cache state
    checkpoints. Every rank must make the same calls: the steps run through
    `worker.execute_model`, which takes part in pipeline-parallel send/recv.
    """
    if worker.model_runner.is_encoder_decoder or worker.vllm_config.is_mm_encoder_only:
        return
    max_num_tokens = worker.scheduler_config.max_num_batched_tokens
    ran = run_mixed_prefill_decode_warmup(
        worker.model_runner,
        worker.execute_model,
        worker.sample_tokens,
        max_num_tokens,
    )
    for num_context_tokens in sorted(
        {min(_SHORT_CONTEXT_TOKENS, max_num_tokens), max_num_tokens}
    ):
        ran |= run_context_prefill_warmup(
            worker.model_runner,
            worker.execute_model,
            worker.sample_tokens,
            num_context_tokens,
        )
    if not ran:
        logger.info_once(
            "Skipping context attention warmup; chunked-prefill and prefix-hit "
            "kernels will be compiled on the first request that needs them."
        )
