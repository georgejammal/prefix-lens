"""Recovery path for slow storage. Share the same decoder between two checks."""

import sys
import torch
import verify_reader, innovation
from experiment import prep
from source_data import OUT


@torch.inference_mode()
def main(m):
    params = prep(m)

    def reuse(model):
        assert m == model
        return params

    verify_reader.prep = reuse
    innovation.prep = reuse
    if not (OUT / m / "replay/replay.json").is_file():
        verify_reader.main(m, "replay")
    torch.cuda.empty_cache()
    if not (OUT / m / "innovation/complete.json").is_file():
        innovation.main(m, "innovation")


if __name__ == "__main__":
    main(sys.argv[1])
