"""Evaluate pretrained NPSC on synthetic blocks or existing Experiment 1 reads."""
import argparse
from dataclasses import asdict
import numpy as np
import torch
from torch.utils.data import DataLoader
from checkpoint_utils import load_checkpoint, DEFAULT_CHECKPOINT
from codec import decode_posterior
from dataset import DNAWatermarkDataset
from benchmark_data import ExistingReadDataset
from ldpc import make_systematic_ldpc, bp_decode_llr
from watermark_code import base_probs_to_data_llr
from run import write_json


@torch.inference_mode()
def evaluate_dataset(model, loader, device, ldpc_cfg, wm_cfg, with_reference=False):
    model.eval()
    code = make_systematic_ldpc(ldpc_cfg.k_payload, ldpc_cfg.parity_bits, seed=ldpc_cfg.seed)
    errors = blocks_failed = success = total = reference_errors = user_errors = 0
    for batch_idx, batch in enumerate(loader, 1):
        output = model(batch["input_feat"].to(device), batch["input_mask"].to(device))
        posterior = output["base_logits"].softmax(dim=-1).cpu().numpy()
        targets = batch["codeword_bits"].numpy()
        for probs, target in zip(posterior, targets):
            result = decode_posterior(probs, ldpc_cfg, wm_cfg)
            bits = np.asarray(result["codeword_bits"], dtype=np.uint8)
            errors += int(np.sum(bits != target))
            blocks_failed += int(np.any(bits != target))
            success += int(result["parity_check_satisfied"])
            user_errors += int(np.sum(bits[wm_cfg.header_bits:ldpc_cfg.k_payload] !=
                                      target[wm_cfg.header_bits:ldpc_cfg.k_payload]))
            if with_reference:
                reference, _, _ = bp_decode_llr(code.H, base_probs_to_data_llr(probs), max_iter=20)
                reference_errors += int(np.sum(reference != target))
            total += 1
        if batch_idx == 1 or batch_idx % 10 == 0 or batch_idx == len(loader):
            print(f"[eval] {total}/{len(loader.dataset)} blocks; code-bit BER={errors/(total*code.n):.8f}")
    metrics = {"num_blocks": total, "num_copies": loader.dataset.num_copies,
               "code_bit_errors": errors, "code_bits": total*code.n,
               "final_code_bit_ber": errors/(total*code.n), "final_efb": 1-blocks_failed/total,
               "user_bit_ber": user_errors/(total*(ldpc_cfg.k_payload-wm_cfg.header_bits)),
               "ldpc2_ber": errors/(total*code.n), "ldpc2_bler": blocks_failed/total,
               "ldpc2_success": success/total, "final_iteration_limit": 40}
    if with_reference:
        metrics.update({"ldpc1_ber": reference_errors/(total*code.n), "reference_iteration_limit": 20})
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--reads", help="Grouped test_reads.txt from Experiment 1.")
    parser.add_argument("--reference", help="One clean DNA reference per cluster.")
    parser.add_argument("--samples", type=int, default=0, help="0: all existing blocks, or 2000 synthetic blocks.")
    parser.add_argument("--copies", type=int, default=None, help="Infer from existing reads, or use 8 for synthetic data.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--with-reference", action="store_true", help="Also measure the independent 20-iteration unconditioned reference.")
    parser.add_argument("--out", default="outputs/evaluation/metrics.json")
    for name in ["ins", "del", "sub"]:
        parser.add_argument(f"--p-{name}", type=float, default=0.01)
    args = parser.parse_args()
    if bool(args.reads) != bool(args.reference):
        parser.error("--reads and --reference must be supplied together.")
    if args.samples < 0 or args.batch_size < 1 or (args.copies is not None and args.copies < 1):
        parser.error("Invalid sample count, batch size or copy count.")
    if not (0 <= args.p_ins < 1 and 0 <= args.p_del < 1 and 0 <= args.p_sub <= 1):
        parser.error("Invalid IDS probabilities.")
    torch.set_num_threads(1)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    _, model, ldpc, wm, ch, model_cfg, _ = load_checkpoint(args.checkpoint, device)
    if args.reads:
        dataset = ExistingReadDataset(args.reads, args.reference, model_cfg.max_read_len,
                                      ldpc.n_code, args.copies, args.samples)
    else:
        ch.p_ins, ch.p_del, ch.p_sub = args.p_ins, args.p_del, args.p_sub
        dataset = DNAWatermarkDataset(args.samples or 2000, ldpc, wm, ch, model_cfg.max_read_len,
                                      num_copies=args.copies or 8, seed=args.seed)
    metrics = evaluate_dataset(model, DataLoader(dataset, batch_size=args.batch_size),
                               device, ldpc, wm, args.with_reference)
    metrics.update({"mode": "existing_reads" if args.reads else "synthetic",
                    "seed": None if args.reads else args.seed,
                    "channel": None if args.reads else asdict(ch)})
    write_json(args.out, metrics)
    print(f"Final code-bit BER: {metrics['final_code_bit_ber']:.8f}; EFB: {metrics['final_efb']:.8f}")


if __name__ == "__main__":
    main()
