"""Download NIH ChestX-ray14 and shrink it into one memmap, one part at a time.

    python -m medrank.data.download                 # labels + all 12 image parts
    python -m medrank.data.download --parts 1       # only part 1 (enough for --quick)
    python -m medrank.data.download --labels-only

Each image part (~4 GB .tar.gz) is downloaded, checked against its md5,
streamed through `preprocess.process_part` straight into the memmap (never
unpacked to disk), and then deleted. Finished parts are recorded in
parts_done.json, so the command can be re-run after an interruption.

Sources: the image links and md5 sums are NIH's official Box links (as
listed by NIH's batch_download_zips.py and the PyHealth loader); the label CSV
is NIH's Box file; the two split lists come from a mirror and are checked
against the official counts."""

import hashlib
import json
import shutil
import subprocess

from medrank import config
from medrank.data import metadata, preprocess

PART_URLS = [
    "https://nihcc.box.com/shared/static/vfk49d74nhbxq3nqjg0900w5nvkorp5c.gz",
    "https://nihcc.box.com/shared/static/i28rlmbvmfjbl8p2n3ril0pptcmcu9d1.gz",
    "https://nihcc.box.com/shared/static/f1t00wrtdk94satdfb9olcolqx20z2jp.gz",
    "https://nihcc.box.com/shared/static/0aowwzs5lhjrceb3qp67ahp0rd1l1etg.gz",
    "https://nihcc.box.com/shared/static/v5e3goj22zr6h8tzualxfsqlqaygfbsn.gz",
    "https://nihcc.box.com/shared/static/asi7ikud9jwnkrnkj99jnpfkjdes7l6l.gz",
    "https://nihcc.box.com/shared/static/jn1b4mw4n6lnh74ovmcjb8y48h8xj07n.gz",
    "https://nihcc.box.com/shared/static/tvpxmn7qyrgl0w8wfh9kqfjskv6nmm1j.gz",
    "https://nihcc.box.com/shared/static/upyy3ml7qdumlgk2rfcvlb9k6gvqq2pj.gz",
    "https://nihcc.box.com/shared/static/l6nilvfa9cg3s28tqv1qc1olm3gnz54p.gz",
    "https://nihcc.box.com/shared/static/hhq8fkdgvcari67vfhs7ppg2w6ni4jze.gz",
    "https://nihcc.box.com/shared/static/ioqwiy20ihqwyr8pf4c24eazhh281pbu.gz",
]
PART_MD5 = [
    "fe8ed0a6961412fddcbb3603c11b3698", "ab07a2d7cbe6f65ddd97b4ed7bde10bf",
    "2301d03bde4c246388bad3876965d574", "9f1b7f5aae01b13f4bc8e2c44a4b8ef6",
    "1861f3cd0ef7734df8104f2b0309023b", "456b53a8b351afd92a35bc41444c58c8",
    "1075121ea20a137b87f290d6a4a5965e", "b61f34cec3aa69f295fbb593cbd9d443",
    "442a3caa61ae9b64e61c561294d1e183", "09ec81c4c31e32858ad8cf965c494b74",
    "499aefc67207a5a97692424cf5dbeed5", "dc9fda1757c2de0032b63347a7d2895c",
]
MIN_FREE_GB = 6.0  # one part (~4.5 GB) plus headroom


def curl(url, dest):
    """Plain curl with resume. Fails loudly on HTTP errors."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-L", "--fail", "-#", "-C", "-", "--retry", "5",
                    "--retry-delay", "10", "-o", str(dest), url], check=True)


def md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def download_labels(cfg, paths):
    d = cfg["data"]
    for url, dest in ((d["label_csv_url"], paths.label_csv),
                      (d["train_val_list_url"], paths.train_val_list),
                      (d["test_list_url"], paths.test_list)):
        if not dest.exists():
            print(f"downloading {dest.name}")
            curl(url, dest)
    meta = metadata.build(cfg, paths)
    print(f"metadata: {len(meta)} images, {meta['patient_id'].nunique()} patients -> {paths.metadata}")
    return meta


def load_done(paths):
    if paths.image_done.exists():
        return set(json.loads(paths.image_done.read_text()))
    return set()


def mark_done(paths, part):
    done = load_done(paths) | {part}
    paths.image_done.write_text(json.dumps(sorted(done)))


def download_part(cfg, paths, part, meta, keep_archive=False):
    """Download, verify, stream into the memmap, delete. `part` is 1-based."""
    if part in load_done(paths):
        print(f"part {part:02d}: already done")
        return
    if free_gb(paths.processed) < MIN_FREE_GB:
        raise SystemExit(f"only {free_gb(paths.processed):.1f} GB free; need {MIN_FREE_GB} GB")
    archive = paths.raw / f"images_{part:03d}.tar.gz"
    print(f"part {part:02d}: downloading")
    curl(PART_URLS[part - 1], archive)
    got = md5(archive)
    if got != PART_MD5[part - 1]:
        raise SystemExit(f"part {part:02d}: md5 {got} != {PART_MD5[part - 1]}; "
                         f"delete {archive} and retry")
    rows = preprocess.process_part(cfg, paths, archive, meta)
    print(f"part {part:02d}: {len(rows)} images written")
    preprocess.mark_available(paths, len(meta), rows)
    mark_done(paths, part)
    if not keep_archive:
        archive.unlink()


def main():
    ap = config.parser("Download NIH ChestX-ray14 into a memmap")
    ap.add_argument("--parts", type=int, nargs="*", default=list(range(1, 13)))
    ap.add_argument("--labels-only", action="store_true")
    ap.add_argument("--keep-archive", action="store_true")
    args = ap.parse_args()
    cfg, paths = config.setup(args)
    meta = download_labels(cfg, paths)
    if args.labels_only:
        return
    for part in args.parts:
        download_part(cfg, paths, part, meta, keep_archive=args.keep_archive)
    preprocess.report(cfg, paths, meta)


if __name__ == "__main__":
    main()
