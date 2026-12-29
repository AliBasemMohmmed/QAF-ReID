from pathlib import Path
import runpy

def train(context):
    required = {"model","ASSETS","train","dev","CKPT","retrieval_metrics","HASHES","sha"}
    missing = required.difference(context)
    if missing:
        raise RuntimeError(sorted(missing))
    runpy.run_path(str(Path(__file__).with_name("full_slot_backbones_dev.py")),init_globals=context,run_name="__main__")
