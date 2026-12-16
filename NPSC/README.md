# NPSC

**A Soft-Decision Codec with Neural Reconstruction Posteriors for DNA Storage**

Pretrained inference, systematic LDPC encoding, shared positional-watermark
mapping, IDS simulation, and BER evaluation. The Experiment 1 checkpoint is
included in `weights/npsc.pt`. No training is required.

## Installation

Use Python 3.10 or 3.11. Run the commands from this directory.

```bash
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux/macOS, or
`.venv\Scripts\Activate.ps1` on Windows PowerShell, then run:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

For GPU execution, install a PyTorch build matching your CUDA runtime. The default
`cuda` option falls back to CPU if CUDA is unavailable. Local checks used Python
3.10.19, PyTorch 2.5.1, and NumPy 2.0.1 on CPU.

## Quick evaluation

The supplied checkpoint is loaded automatically:

```bash
python evaluate.py --samples 10 --copies 3 --device cpu --out outputs/smoke/metrics.json
```

For a larger synthetic test at approximately 3% total IDS error:

```bash
python evaluate.py --samples 2000 --copies 3 --seed 123 --p-ins 0.01 --p-del 0.01 --p-sub 0.01 --out outputs/evaluation/copies3_seed123.json
```

Repeat with seeds 456 and 789 to measure variation across channel realizations.
The probabilities are per error type; their sum is the nominal total IDS
parameter. The sampled edit fraction can differ. The checkpoint remains frozen.
These commands evaluate random information blocks. The original source images
and read sets from the file-based comparison are not bundled.

## Evaluate Experiment 1 read files

Use the original grouped reads and clean references to evaluate the file-based
comparison without regenerating noise:

```bash
python evaluate.py --reads /path/to/test_reads.txt --reference /path/to/test_reference.txt --copies 3 --batch-size 32 --out outputs/exp01/metrics.json
```

`test_reads.txt` separates clusters with lines of `=` characters.
`test_reference.txt` contains one clean DNA strand per cluster in the same order.
References are used only to compute error metrics, not as model inputs.
Use `--samples 100` for a short check; the default evaluates every supplied block.

Experiment 1 uses copy counts 3 through 8, per-type probabilities 0.0033, 0.0066,
and 0.01, and seeds 123, 456, and 789. Select the corresponding input files for
each condition. Matching the checkpoint, source blocks, noisy reads, and copy
count is necessary for checking the original BER values.

### Metrics

Error rates are fractions, not percentages:

- `final_code_bit_ber` / `ldpc2_ber`: post-LDPC BER over all 96 code bits.
- `final_efb`: fraction of blocks with no residual code-bit errors.
- `user_bit_ber`: BER over 48 user positions, including final-block padding if present.
- `ldpc2_success`: parity-check satisfaction rate, not necessarily error-free recovery.

Add `--with-reference` to measure an independent unconditioned LDPC reference
with a 20-iteration limit. Its result does not affect final demapping. By default,
evaluation and file decoding execute only the final watermark-conditioned NMS
call, with a 40-iteration limit and parity-check early stopping.

## Encoding

```text
16 header bits followed by 48 user bits
    -> 64-bit systematic information vector
    -> append 32 LDPC parity bits
    -> 96-bit codeword
    -> generate one shared positional watermark bit per code position
    -> map (watermark bit, code bit): 00=A, 01=C, 10=G, 11=T
    -> 96-nt DNA strand
```

The parity-check matrix is `H=[A|I]`. Each initial entry of `A` is one with
probability 0.18. Connections are added until each information bit participates in
at least two checks and each check involves at least two information bits.
The net user density, including header overhead, is 0.5 bit/nt.

The positional watermark is reproduced from the shared seed, periodic position,
and prefix salt. BLAKE2b produces an eight-byte digest; the least significant bit
of its first byte gives the watermark bit. Defaults are seed 12345, period
parameter `q=7`, and prefix-salt length 16. The prefix salt is
`0x9E3779B1 XOR i` at position `i` and zero outside the prefix.

## Decoding

```text
Pre-grouped noisy reads
    -> base one-hot features and normalized read positions
    -> Conformer features
    -> position cross-attention onto 96 code coordinates
    -> cross-copy attention
    -> per-copy nucleotide posteriors
    -> mean posterior fusion
    -> shared-watermark-conditioned demapping
    -> bit LLRs
    -> NMS LDPC decoding: at most 40 iterations
    -> extract systematic bits and remove the header
    -> recovered user bits
```

Inconsistent base probabilities are attenuated by `1/gamma`, with `gamma=4096`,
then normalized. Bit probabilities are `P(A)+P(G)` for zero and `P(C)+P(T)` for
one. Positive LLRs favor zero. Numerical safeguards use `1e-8`; NMS uses a scale
factor of 0.8 and stops when parity checks are satisfied.

The model has four Conformer blocks, hidden dimension 128, four attention heads,
feed-forward multiplier 4, convolution kernel size 15, and dropout 0.1. Reads are
padded or truncated to 160 positions with a padding mask. The model has 96
position queries. Encoder and decoder configurations must match.

## Encode a file, simulate reads, and decode

Replace `example.bin` with your source file:

```bash
python run.py encode --input example.bin --out outputs/example/encoded.json
python run.py simulate --input outputs/example/encoded.json --copies 8 --seed 123 --p-ins 0.01 --p-del 0.01 --p-sub 0.01 --out outputs/example/reads.json
python run.py decode --input outputs/example/reads.json --out outputs/example/decoded.json --output-file outputs/example/recovered.bin
```

The checkpoint defaults to `weights/npsc.pt`; use `--checkpoint` to specify
another compatible checkpoint. Encoding does not use neural weights. The last
block is zero-padded, and decoding trims it to the recorded original bit length.
Binary strings are also supported:

```bash
python run.py encode --bits 010101010101010101010101010101010101010101010101 --out outputs/example/encoded.json
```

The default header supports 65,536 uniquely addressed blocks per input file,
or 393,216 source bytes. Encoded JSON contains source bits and codewords for
inspection. Keep files with sensitive payloads private. Removing reference
codewords from simulated-read JSON does not affect inference.

### Real read clusters

The minimum JSON format is:

```json
{"blocks": [{"reads": ["ACGTACGT", "ACGTTACGT", "ACGTACGT"]}]}
```

This is a format example. Actual reads must use the supplied model's encoding
configuration and contain nonempty uppercase A/C/G/T sequences, grouped by source
strand. Clustering and unknown-base preprocessing are not included. For whole-file
recovery, preserve block order and include `source_bit_length`; the decoder does
not reorder blocks using recovered headers. Satisfying parity checks does not
guarantee a correct payload.

## Checkpoint and configuration records

- `weights/npsc.pt`: unchanged copy of the Experiment 1 checkpoint.
- `weights/manifest.json`: checksum, file size, and checkpoint-selection metadata.
- `configs/default.json`: encoding and inference settings.
- `configs/training_parameters.json`: archived training metadata and optimizer defaults.

The loader checks the bundled checkpoint before adapting its stored configuration
schema to the inference interface. Model weights are unchanged. Retraining code
is not included.

## Repository layout

```text
weights/                Pretrained checkpoint and checksum record
configs/                Inference settings and parameter records
config.py / settings.py Configuration definitions and loading
watermark_code.py       Shared watermark, DNA mapping, and LLR operations
ldpc.py                 Systematic LDPC encoding and NMS
channel.py              IDS simulation
model.py                Neural alignment and cross-copy attention
codec.py / run.py       File encoding, simulation, and pretrained decoding
checkpoint_utils.py     Model loading and configuration adaptation
dataset.py              Synthetic evaluation data
benchmark_data.py       Experiment 1 read/reference loading
evaluate.py             BER and error-free-block evaluation
decode.py               Posterior utilities and diagnostic decoding
tests/test_core.py      Codec and model tests
SOURCE_MANIFEST.json    Source provenance and checksums
requirements.txt       Runtime dependencies
```

## Publishing

Initialize the repository in this directory, not the parent research workspace:

```bash
git init
git add .
git status --short
git commit -m "Release pretrained NPSC inference and evaluation"
```

`.gitignore` explicitly includes `weights/npsc.pt`; other checkpoints and generated
outputs remain excluded. Do not publish private payloads or credentials. Choose
an appropriate code and model license before public release.
