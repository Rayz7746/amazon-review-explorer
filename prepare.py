"""Verify the bundled LDA artifact and prepare the pinned local RoBERTa snapshot."""

import argparse
import shutil
from pathlib import Path

from pipelines import (
    LDA_MAPPING, LDA_MODEL, MODEL_ID, MODEL_REVISION,
    ROBERTA_PATH, ROBERTA_SHA256, TopicPipeline, sha256,
)


def prepare_lda():
    if not LDA_MODEL.is_file() or not LDA_MAPPING.is_file():
        raise FileNotFoundError("Restore models/lda_gibbs_model.bin and models/lda_mapping.json from the project.")
    topics = TopicPipeline()
    print(f"Verified the bundled LDA model, {len(topics.labels)} labels, "
          f"and {len(topics.vocabulary):,} vocabulary terms.", flush=True)


def prepare_roberta():
    from huggingface_hub import hf_hub_download

    ROBERTA_PATH.mkdir(parents=True, exist_ok=True)
    for name, expected_hash in ROBERTA_SHA256.items():
        target = ROBERTA_PATH / name
        if target.is_file() and sha256(target) == expected_hash:
            continue
        print(f"Preparing RoBERTa file {name} ...", flush=True)
        try:
            cached = hf_hub_download(MODEL_ID, name, revision=MODEL_REVISION, local_files_only=True)
        except FileNotFoundError:
            cached = hf_hub_download(MODEL_ID, name, revision=MODEL_REVISION)
        cached = Path(cached)
        if sha256(cached) != expected_hash:
            raise ValueError(f"SHA-256 mismatch for the pinned RoBERTa file {name}.")
        staging = target.with_suffix(target.suffix + ".tmp")
        shutil.copyfile(cached, staging)
        staging.replace(target)
    print(f"Verified offline RoBERTa snapshot {MODEL_REVISION}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lda-only", action="store_true", help="Verify the bundled LDA model only.")
    args = parser.parse_args()
    prepare_lda()
    if not args.lda_only:
        prepare_roberta()


if __name__ == "__main__":
    main()
