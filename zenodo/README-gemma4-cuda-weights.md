# Supplementary data: CUDA model weights (Gemma 4 26B-A4B-it, full precision)

Archival copy of `unsloth/gemma-4-26B-A4B-it` at Hugging Face revision
`60941ad6341d0b7af91277ff25c4175f08b56819`, used by the Linux/NVIDIA CUDA backend
(`scripts/run_protocol_gemma.py --backend cuda`) of the replication package for
"Randomness in large language models: what researchers need to know (and report)"
(Coqueret, Llull, Oswald, Pérignon, Scheuch and Vilhuber).

The replication package downloads these weights from Hugging Face at the pinned revision
(`python scripts/download_models.py --with-cuda`). This deposit is a fallback in case the
upstream repository is renamed, gated or removed.

## Use

Put every file of this deposit except this README into
`data/models/gemma-4-26B-A4B-it/` of the replication package, rename `MODEL_CARD.md`
back to `README.md` (the Hugging Face model card) and unzip `dry_run_logs.zip` there:

```bash
D=data/models/gemma-4-26B-A4B-it
mkdir -p $D
# download the files of this deposit into $D, then
mv $D/MODEL_CARD.md $D/README.md
unzip -d $D $D/dry_run_logs.zip && rm $D/dry_run_logs.zip
cat $D/REVISION   # 60941ad6341d0b7af91277ff25c4175f08b56819
```

The `dry_run_*` files are Unsloth's GGUF quantization logs, part of the upstream
snapshot; the replication package does not use them. Zenodo has no folders, so the
`dry_run_logs/` folder is deposited as a zip.

The code checks `REVISION` and refuses a folder that holds other weights.

## License

The weights are by Google DeepMind (Gemma 4), redistributed by Unsloth AI, under the
Apache License 2.0 (file `LICENSE`). They are deposited unchanged.
