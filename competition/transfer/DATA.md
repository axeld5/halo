# Rebuilding the matched transfer splits

The reconstruction starts from released decisions. It needs no game, model weights, training job or private traces. Preparing a fresh student source from new gameplay would require a separately licensed installation, the original student and the teacher.

## Inputs

* From [Ascension Ironclad 180k at cbd1ae2](https://huggingface.co/datasets/axel-darmouni/ascension-ironclad-180k/tree/cbd1ae235b0f56dfcec80571cea4e71c7d8b8b5d) put `train_kl_distill.jsonl` and `eval_decisions.jsonl` in one directory.
* From `axel-darmouni/ascension-transfer-512` use `source/students.jsonl.gz`. The uncompressed file's SHA-256 is `05956b0ab0577333d51f35784dab7bdf9864823b5c257e0c751da769208a4eae`. This is a reconstruction input. Mixing it into training or validation would duplicate examples.

Run from the Halo checkout with Python 3.12. Choose a new output directory.

```bash
python -m competition.transfer.rebuild "$RELEASE_180K" "$TRANSFER/source/students.jsonl.gz" "$REBUILT"
cmp "$REBUILT/train.jsonl" "$TRANSFER/train.jsonl"
cmp "$REBUILT/dev.jsonl" "$TRANSFER/dev.jsonl"
```

The standard-library replay verifies the selected records by SHA-256. Add `--verify-tokenizers` on a fresh output directory to recompute the full eligibility mask with the project's Python dependencies and locally cached tokenizers. The pinned revisions are [Gemma 4 E2B IT](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) and [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9).

## Collection and selection

[AlphaDefect](https://github.com/hmty-CHEN/AlphaDefect-Public) Ironclad EMA v24782 supplied the distribution over legal actions in Slay the Spire 2 v0.114.0 at Ascension 10. The full-game G1 Gemma 4 E2B student reached the additional states on the same 976 training seeds as the demonstration collection. Its LoRA weights had SHA-256 `9ed465f4e49c875aa8991657ca3ebe2cedb2ace65ba0bc3b881acad808dd5171`. Two independently replayed collections of 120 and 856 games were combined. Upstream screening excluded matches against development, demonstrations and prior student data using prompt and state signatures, then retained the earliest seed and step for each surviving state. The resulting 176,091 rows were ordered by seed and step.

The file in `source/` preserves the first 576 rows after a Python shuffle of those screened indices with seed 42. For an authorized copy of the complete screened KL file, replace the compressed source argument with that file and pass `--screened` to recreate this sample. Its original collection and the upstream exclusion indexes are outside this reconstruction.

1. Shuffle the 180k demonstration indices with seed 4371. The first 192 survived the upstream development and duplicate checks unchanged. Interleave each with three successive student rows, producing 768 training candidates.
2. Sort the 3,480 released validation rows by SHA-256 of their UTF-8 decision IDs. Keep the first 512 development candidates in that order.
3. Require distinct single-token action replies and a prompt plus best reply of at most 1,024 tokens on both pinned tokenizers. For these fixed inputs every menu with ten or fewer actions passes and every wider menu fails. The optional tokenizer check verifies this identity on every candidate. It is specific to these snapshots and menus.
4. Keep the first 512 of 716 eligible training decisions and the first 256 of 468 eligible development decisions. Preserve original JSON field order, using compact separators, ASCII escapes and one LF per row.

| File | Games | Decisions | SHA-256 |
| --- | ---: | ---: | --- |
| train.jsonl | 381 | 127 demonstrations + 385 student decisions | `76fb4730dc06b882b521e0320747ef55ff11a542564322a197ebe847b743ce99` |
| dev.jsonl | 8 | 256 teacher decisions | `a7e8006605f2ee598376560f7efcff0c3d9888712d0ff8aa4b63b7bd17e06579` |

The reconstruction rejects shared seeds and matching normalized user observations across training candidates and all 3,480 released development rows. It folds case and whitespace and replaces digit sequences. Similar states may still occur across games. Development was used in model selection. No reserved final games are included. Treat the results as small-menu imitation diagnostics and account for repeated decisions from the same game.
