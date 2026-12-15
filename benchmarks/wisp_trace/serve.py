# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OpenAI server with request timing for the local trace benchmark."""

import dataclasses
import json
import os
from pathlib import Path
from time import monotonic_ns

import uvloop

import vllm
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.openai.api_server import run_server
from vllm.entrypoints.openai.cli_args import make_arg_parser, validate_parsed_serve_args
from vllm.entrypoints.utils import cli_env_setup
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.engine.output_processor import OutputProcessor

from .observer import log


def main():
    cli_env_setup()
    args = make_arg_parser(FlexibleArgumentParser()).parse_args()
    validate_parsed_serve_args(args)
    path = Path(os.environ["WISP_TRACE_DIR"])
    config = AsyncEngineArgs.from_cli_args(args)
    (path / "effective-config.json").write_text(
        json.dumps(
            {
                "vllm_source": vllm.__file__,
                "version": vllm.__version__,
                "engine_args": vars(config),
            },
            default=str,
            indent=2,
        )
    )
    update = OutputProcessor._update_stats_from_output

    def timed(processor, state, output, timestamp, iteration):
        update(processor, state, output, timestamp, iteration)
        if state.is_prefilling or output.finish_reason is not None:
            log(
                "engine_requests",
                rid=state.external_req_id,
                internal_id=state.request_id,
                first=state.is_prefilling,
                finished=output.finish_reason is not None,
                total_cached=output.num_cached_tokens,
                external=output.num_external_computed_tokens,
                prompt=state.prompt_len,
                mono_ns=monotonic_ns(),
                metrics=dataclasses.asdict(state.stats),
            )

    OutputProcessor._update_stats_from_output = timed
    uvloop.run(run_server(args))


if __name__ == "__main__":
    main()
