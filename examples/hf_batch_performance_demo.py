import argparse
import time
from pathlib import Path
import sys

# Flexible sys.path shim so script works from various cwd's
try:
    here = Path(__file__).resolve()
    repo_root = here.parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
except Exception:
    pass

from omniflow.utils.sources import SourceHF, SourceFolder
from omniflow.steps.image_transform import ImageTransformResizeTo
from omniflow.utils.destinations import DestinationLocal
from omniflow.pipeline import Pipeline


def build_source(args):
    if args.local_dir:
        return SourceFolder(modality="2d_image", path=args.local_dir, pattern=args.pattern, recursive=True)
    # Default: HF COCO val split
    return SourceHF(
        modality="2d_image",
        dataset=args.dataset,
        config=args.config,
        split=args.split,
        streaming=args.streaming,
        limit=args.limit,
        image_field=args.image_field,
        cache_dir=args.cache_dir,
    )


def run_once(args, batch_size, num_workers):
    ds = build_source(args)
    pipe = (
        Pipeline(ds)
        .add(ImageTransformResizeTo(size=(args.width, args.height), keep_aspect=True))
        .add(DestinationLocal(out_dir=args.out, filename_template="{id}.png"))
    )
    # Preflight validation to surface env/dependency issues early
    pipe.compile()
    start = time.perf_counter()
    final = pipe.run(batch_size=batch_size, num_workers=num_workers, print_summary=False, summary_out_path=None)
    dur_s = time.perf_counter() - start
    return final, dur_s


def parse_configs(s: str):
    """Parse configs like "1x1,4x4" -> [(1,1),(4,4)]"""
    pairs = []
    for tok in s.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        if "x" in tok:
            bs, nw = tok.split("x", 1)
            pairs.append((int(bs), int(nw)))
        else:
            # fallback: single number means batch_size, num_workers=1
            pairs.append((int(tok), 1))
    return pairs


def main():
    p = argparse.ArgumentParser(description="Batch size performance demo with HF or local images")
    p.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent / "OUT"))
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--configs", type=str, default="1x1,4x4", help="comma-separated batch_size x num_workers, e.g. '1x1,4x4'")

    # HF source args
    p.add_argument("--dataset", type=str, default="detection-datasets/coco")
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--split", type=str, default="val")
    p.add_argument("--streaming", type=lambda s: s.lower() in {"1","true","yes"}, default=True)
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--image_field", type=str, default="image")
    p.add_argument("--cache_dir", type=str, default=str(Path("~/.cache/huggingface").expanduser()))

    # Local source args (optional)
    p.add_argument("--local_dir", type=str, default=None)
    p.add_argument("--pattern", type=str, default="*.jpg")

    args = p.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)

    configs = parse_configs(args.configs)
    print("Running batch/worker comparison...\n")
    results = []
    for bs, nw in configs:
        print(f"- batch_size={bs}, num_workers={nw} ...", end="", flush=True)
        final, dur_s = run_once(args, bs, nw)
        print(f" done in {dur_s:.2f}s (final={final})")
        results.append((bs, nw, final, dur_s))

    # Summary
    print("\nResults:")
    for bs, nw, final, dur_s in results:
        print(f"  batch_size={bs:>3d} | workers={nw:>2d} | final={final:5d} | time={dur_s:7.2f}s | {final/max(dur_s,1e-6):.1f} samples/s")


if __name__ == "__main__":
    main()


