"""Write one half of a GRAFT adapter: inference gets RETAIN and FORGET side by side as one adapter of rank 2r
(``GraftLoRALinear.served_adapter``). ``retain`` is the deployed model; ``forget`` alone shows what FORGET absorbed.

Usage: uv run python tools/graft_split_adapter.py <broadcast_dir> <out_dir> {retain,forget}
"""

import argparse
import json
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("adapter_dir", type=Path, help="dir with adapter_model.safetensors + adapter_config.json")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("half", choices=["retain", "forget"])
    args = parser.parse_args()

    config = json.loads((args.adapter_dir / "adapter_config.json").read_text())
    served_rank = config["r"]
    if served_rank % 2:
        raise ValueError(f"rank {served_rank} is odd: not a GRAFT adapter")
    rank = served_rank // 2
    rows = slice(0, rank) if args.half == "retain" else slice(rank, served_rank)

    tensors = load_file(args.adapter_dir / "adapter_model.safetensors")
    half = {}
    for key, value in tensors.items():
        if "lora_A" in key:
            half[key] = value[rows].contiguous()
        elif "lora_B" in key:
            half[key] = value[:, rows].contiguous()
        else:
            half[key] = value
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_file(half, args.out_dir / "adapter_model.safetensors")
    config["r"] = rank
    config["lora_alpha"] = config["lora_alpha"] / 2
    (args.out_dir / "adapter_config.json").write_text(json.dumps(config, indent=2))
    for extra in args.adapter_dir.iterdir():
        if extra.name not in ("adapter_model.safetensors", "adapter_config.json") and extra.is_file():
            shutil.copy(extra, args.out_dir / extra.name)
    print(f"wrote {args.half} adapter (rank {rank}) to {args.out_dir}")


if __name__ == "__main__":
    main()
