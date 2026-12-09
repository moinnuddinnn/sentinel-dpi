"""Authenticated loopback-only CORTEX shadow service."""

import argparse
import hmac
import os

from concurrent.futures import ThreadPoolExecutor

import grpc
import torch

from risk.cortex.runtime.journal import JournaledEngine

from risk.cortex.runtime.engine import (
    load_engine,
    valid_digest,
)

from risk.cortex.runtime import cortex_shadow_pb2_grpc as rpc


class CortexShadow(rpc.CortexShadowServicer):

    def __init__(self, engine, token):
        if not valid_digest(token):
            raise ValueError("Invalid shadow service token")

        self.engine = engine
        self.token = token

    def Observe(self, request, context):
        credentials = [
            item.value
            for item in context.invocation_metadata()
            if item.key == "authorization"
        ]

        if (
            len(credentials) != 1
            or not hmac.compare_digest(
                credentials[0], self.token
            )
        ):
            context.abort(
                grpc.StatusCode.UNAUTHENTICATED,
                "Shadow service credential required",
            )

        if not context.is_active():
            context.abort(
                grpc.StatusCode.CANCELLED,
                "Request cancelled",
            )

        try:
            return self.engine.observe(request)

        except ValueError:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "Invalid shadow observation",
            )

        except Exception:
            context.abort(
                grpc.StatusCode.INTERNAL,
                "Shadow inference failed",
            )


def build_server(engine, token):
    server = grpc.server(
        ThreadPoolExecutor(max_workers=2),
        maximum_concurrent_rpcs=4,
        options=[
            ("grpc.max_receive_message_length", 4096),
            ("grpc.max_send_message_length", 4096),
            ("grpc.so_reuseport", 0),
        ],
    )

    rpc.add_CortexShadowServicer_to_server(
        CortexShadow(engine, token),
        server,
    )

    return server


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    parser.add_argument("--journal")

    args = parser.parse_args()

    torch.set_num_threads(2)

    token = os.environ["CORTEX_SHADOW_TOKEN"]
    digest = os.environ["CORTEX_SHADOW_DIGEST"]

    engine = load_engine(
        args.checkpoint,
        digest,
    )

    if args.journal:
        engine = JournaledEngine(
            engine, args.journal
        )

    server = build_server(engine, token)

    if not server.add_insecure_port(
        "127.0.0.1:50053"
    ):
        raise RuntimeError(
            "CORTEX shadow listener unavailable"
        )

    server.start()

    print(
        "SENTINEL CORTEX shadow service ready",
        flush=True,
    )

    try:
        server.wait_for_termination()

    except KeyboardInterrupt:
        server.stop(0).wait()


if __name__ == "__main__":
    main()
