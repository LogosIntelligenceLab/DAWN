# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License"); 
# Implemented by [Jinhui YE / HKUST University] in [2025].

import logging
import argparse
from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
from starVLA.model.framework.base_framework import baseframework
import torch


def main(args) -> None:
    if args.wam_checkpoint:
        from wam.runtime import build, predict

        class WAMPolicy:
            def __init__(self):
                self.model = build("wam", args.wam_checkpoint).to(device=args.device, dtype=torch.bfloat16).eval()

            def predict_action(self, examples, **kwargs):
                return predict(self.model, examples, args.benchmark)

        vla = WAMPolicy()
    else:
        vla = baseframework.from_pretrained(args.ckpt_path)
        if args.use_bf16:
            vla = vla.to(torch.bfloat16)
        vla = vla.to(args.device).eval()

    server = WebsocketPolicyServer(
        policy=vla,
        host="127.0.0.1",
        port=args.port,
        idle_timeout=args.idle_timeout,
        metadata={"env": "DAWN simulation"},
    )
    logging.info("server running ...")
    server.serve_forever()


def build_argparser():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ckpt_path")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--idle_timeout" , type=int, default=1800, help="Idle timeout in seconds, -1 means never close")
    group.add_argument("--wam_checkpoint", help="Fine-tuned LTXQformerFM state dict")
    parser.add_argument("--benchmark", choices=["libero", "robotwin"], default="libero")
    return parser


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(build_argparser().parse_args())
