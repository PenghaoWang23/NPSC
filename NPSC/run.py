"""CLI: encode payloads, simulate IDS reads, and decode with a trained checkpoint."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np

from settings import load_settings
from codec import encode_bits


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"[saved] {path}")


def encode(args):
    cfg = load_settings(args.config)
    ldpc, wm = cfg["ldpc_cfg"], cfg["wm_cfg"]
    if args.bits is not None:
        if not args.bits or set(args.bits) - set("01"):
            raise ValueError("--bits must be a nonempty binary string.")
        bits = np.array([int(b) for b in args.bits], dtype=np.uint8)
    else:
        bits = np.unpackbits(np.frombuffer(Path(args.input).read_bytes(), dtype=np.uint8))
    count = len(bits)
    if not count:
        raise ValueError("The input payload is empty.")
    step = ldpc.k_payload - wm.header_bits
    block_count = (count + step - 1) // step
    if block_count > 2 ** wm.header_bits:
        raise ValueError("Payload exceeds the unique-header capacity.")
    padded = np.pad(bits, (0, (-count) % step))
    blocks = [encode_bits(padded[i:i+step], i//step, ldpc, wm) for i in range(0, len(padded), step)]
    write_json(args.out, {"format": "npsc-encoded-v1", "source_bit_length": count,
                         "ldpc_cfg": asdict(ldpc), "wm_cfg": asdict(wm),
                         "ch_cfg": asdict(cfg["ch_cfg"]), "blocks": blocks})


def simulate(args):
    from channel import ids_channel
    data = read_json(args.input)
    if args.copies < 1 or not 0 <= args.p_ins < 1 or not 0 <= args.p_del < 1 or not 0 <= args.p_sub <= 1:
        raise ValueError("Invalid copy count or IDS probability.")
    rng = np.random.default_rng(args.seed)
    output = []
    for block in data["blocks"]:
        reads = [ids_channel(block["dna"], args.p_ins, args.p_del, args.p_sub, rng).noisy_seq
                 for _ in range(args.copies)]
        output.append({"reads": reads, "codeword_bits": block["codeword_bits"]})
    write_json(args.out, {"format": "npsc-reads-v1", "source_bit_length": data["source_bit_length"],
                         "ldpc_cfg": data["ldpc_cfg"], "wm_cfg": data["wm_cfg"],
                         "channel": {"seed": args.seed, "copies": args.copies,
                                     "p_ins": args.p_ins, "p_del": args.p_del, "p_sub": args.p_sub},
                         "blocks": output})


def decode(args):
    import torch
    torch.set_num_threads(1)
    from checkpoint_utils import load_checkpoint
    from codec import decode_reads
    data = read_json(args.input)
    if not data.get("blocks"):
        raise ValueError("Input must contain at least one read cluster.")
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    _, model, ldpc, wm, _, model_cfg, _ = load_checkpoint(args.checkpoint, device)
    for key, config in [("ldpc_cfg", ldpc), ("wm_cfg", wm)]:
        if key in data and data[key] != asdict(config):
            raise ValueError(f"Input {key} differs from checkpoint; use configs/default.json for encoding.")
    decoded = [decode_reads(block["reads"], model, device, ldpc, wm, model_cfg) for block in data["blocks"]]
    bits = np.concatenate([np.array(b["user_bits"], dtype=np.uint8) for b in decoded])
    bit_count = data.get("source_bit_length", len(bits))
    bits = bits[:bit_count]
    write_json(args.out, {"source_bit_length": len(bits), "blocks": decoded,
                         "user_bit_string": "".join(map(str, bits.tolist()))})
    if args.output_file:
        if len(bits) % 8:
            raise ValueError("The payload is not byte-aligned; use the JSON bit string instead.")
        output_file = Path(args.output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_bytes(np.packbits(bits).tobytes())
        print(f"[saved] {output_file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    enc = sub.add_parser("encode", help="Encode bytes or a binary string.")
    source = enc.add_mutually_exclusive_group(required=True)
    source.add_argument("--bits")
    source.add_argument("--input", help="Source file to encode.")
    enc.add_argument("--config", default=None)
    enc.add_argument("--out", required=True)
    enc.set_defaults(func=encode)
    sim = sub.add_parser("simulate", help="Generate pre-grouped noisy reads.")
    sim.add_argument("--input", required=True)
    sim.add_argument("--out", required=True)
    sim.add_argument("--copies", type=int, default=8)
    sim.add_argument("--seed", type=int, default=123)
    for name in ["ins", "del", "sub"]:
        sim.add_argument(f"--p-{name}", type=float, default=0.01)
    sim.set_defaults(func=simulate)
    dec = sub.add_parser("decode", help="Neural reconstruction and watermark-conditioned NMS.")
    dec.add_argument("--input", required=True)
    dec.add_argument("--checkpoint", default=str(Path(__file__).parent / "weights" / "npsc.pt"))
    dec.add_argument("--out", required=True)
    dec.add_argument("--output-file")
    dec.add_argument("--device", default="cuda")
    dec.set_defaults(func=decode)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
