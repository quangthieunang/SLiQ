#!/usr/bin/env python
"""Fetch the ViT-B/16 IN21K (augreg) checkpoint ONCE, before parallel jobs start.

Order: $PRETRAIN_DIR / --search-dir (e.g. an attached Kaggle dataset) -> download.
The file ends up in ``$TORCH_HOME/hub/checkpoints`` where ``_resolve_checkpoint``
finds it.  Running this before forking avoids two processes writing one cache file.
"""
import argparse
import os
import shutil
import sys
import urllib.request

NAME = "B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0.npz"
URL = "https://storage.googleapis.com/vit_models/augreg/" + NAME


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--search-dir", default="/kaggle/input")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args(argv)
    torch_home = os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch"))
    dest_dir = os.path.join(torch_home, "hub", "checkpoints")
    dest = os.path.join(dest_dir, NAME)
    os.makedirs(dest_dir, exist_ok=True)

    if not os.path.isfile(dest):
        src = None
        for root in filter(None, (os.environ.get("PRETRAIN_DIR"), a.search_dir)):
            for dp, _, files in os.walk(root):
                if NAME in files:
                    src = os.path.join(dp, NAME)
                    break
            if src:
                break
        if src:
            print(f"found {src}")
            try:
                os.symlink(src, dest)
            except OSError:
                shutil.copy(src, dest)
        else:
            print(f"downloading {URL}")
            tmp = dest + ".part"
            urllib.request.urlretrieve(URL, tmp)
            os.replace(tmp, dest)
    print(f"checkpoint: {dest} ({os.path.getsize(dest) / 1e6:.0f} MB)")
    if not a.no_verify:
        import timm
        timm.create_model("vit_base_patch16_224_in21k", pretrained=False, num_classes=0,
                          checkpoint_path=dest)
        print("timm loads the checkpoint OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
