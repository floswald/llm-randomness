# Supplementary data: MLX models

Archival copies of the open-weight models, in Apple MLX format, used by the replication
package for "Randomness in large language models: what researchers need to know (and
report)" (Coqueret, Llull, Oswald, Pérignon, Scheuch and Vilhuber).

| File | Hugging Face repository @ revision | Used for | License |
|---|---|---|---|
| `gemma-4-26b-a4b-it-UD-MLX-4bit.zip` | `unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit` @ `6b06e97d84a334c3ec934d61d4f5c80fb2b889d6` | Gemma 4 sentiment protocol (MLX backend) | Apache License 2.0 |
| `gemma-2-2b-it-4bit.zip` | `mlx-community/gemma-2-2b-it-4bit` @ `2c715097ff9c081a6ac1e5cd239e2ac756b5bd99` | next-token figure | Gemma Terms of Use |
| `Qwen3-0.6B-4bit.zip` | `mlx-community/Qwen3-0.6B-4bit` @ `73e3e38d981303bc594367cd910ea6eb48349da8` | tokenizer for token counts | Apache License 2.0 |

The replication package downloads these models from Hugging Face at the pinned revisions
(`python scripts/download_models.py`). This deposit is a fallback in case an upstream
repository is renamed, gated or removed.

## Use

Unzip each file into `data/models/` of the replication package:

```bash
for z in gemma-4-26b-a4b-it-UD-MLX-4bit gemma-2-2b-it-4bit Qwen3-0.6B-4bit; do
  unzip -d data/models "$z.zip"
done
cat data/models/*/REVISION
```

Each folder holds a `REVISION` file with the Hugging Face commit; the code refuses a
folder that holds other weights. The zips are uncompressed (the weights do not compress).

## License

The models are deposited unchanged. Each keeps its own license, included in its folder
(`LICENSE`, or `NOTICE` and the Gemma Terms of Use); that license applies, not the one
shown on this Zenodo record.
