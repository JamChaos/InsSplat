"""Resume AnySplat while extending its completed cosine schedule.

This is a runtime-only launcher: it preserves the checkpoint optimizer state
and changes only the restored inner CosineAnnealingLR horizon.  The AnySplat
repository itself is left untouched.
"""

import os
import runpy

import torch


_original_load_state_dict = torch.optim.lr_scheduler.SequentialLR.load_state_dict


def _load_state_dict_with_extended_cosine(self, state_dict):
    _original_load_state_dict(self, state_dict)
    if not self._schedulers:
        return

    cosine = self._schedulers[-1]
    if isinstance(cosine, torch.optim.lr_scheduler.CosineAnnealingLR):
        old_t_max = cosine.T_max
        cosine.T_max = 24_000
        if int(os.environ.get("RANK", "0")) == 0:
            print(
                "Extended restored cosine scheduler: "
                f"T_max {old_t_max} -> {cosine.T_max}; "
                f"last_epoch={cosine.last_epoch}",
                flush=True,
            )


torch.optim.lr_scheduler.SequentialLR.load_state_dict = (
    _load_state_dict_with_extended_cosine
)

if __name__ == "__main__":
    runpy.run_path("/code/AnySplat/src/main.py", run_name="__main__")
