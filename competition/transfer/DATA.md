# Decision reconstruction

Run `python competition/transfer/rebuild.py /tmp/ascension-split` with Python 3.12 and huggingface_hub. The reconstruction downloads pinned public sources anonymously. It selects 15,000 demonstrations from Ascension Ironclad 180k and adds 45,000 screened Gemma student decisions labelled by AlphaDefect Ironclad EMA v24782. Seed 42 fixes their order. The shared 256 decisions are from eight distinct held-out games. We check disjoint game seeds and normalized observations before writing the exact release bytes. Repeated use for development limits generalization claims.

Source files overlap the training set. Do not concatenate them. Generating new decisions requires a licensed copy of Mega Crit's Slay the Spire 2 v0.114.0, the student policy and the specialist teacher. No game installation is needed for reconstruction or scoring.
