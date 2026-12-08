import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

import jetarm_face as jf


def photo_files(person_dir):
    return sorted(person_dir.glob("*.jpg"))


def cmd_add(args):
    src = Path(args.folder)
    engine = jf.make_engine()
    if not engine.can_recognize:
        sys.exit("Face recognition is not available - run --download-models first")
    db = jf.FaceDB(jf.FACES_DIR)

    images, embs = [], []
    for p in sorted(src.glob("*.jpg")) + sorted(src.glob("*.png")):
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        faces = engine.detect(frame)
        if not faces:
            print("no face found:", p.name)
            continue
        row = max(faces, key=lambda r: r[2] * r[3])  # largest face in the photo
        images.append(frame)
        embs.append(engine.embed(frame, row))

    if not embs:
        sys.exit("No usable photos")
    db.add(args.name, images, embs)
    print(f"Saved {len(embs)} photos for {args.name}")


def cmd_list(args):
    files = photo_files(jf.FACES_DIR / args.name)
    if not files:
        sys.exit(f"No photos for {args.name}")
    for i, f in enumerate(files, 1):
        print(i, f.name)


def cmd_delete(args):
    d = jf.FACES_DIR / args.name
    files = photo_files(d)
    picks = set(args.numbers)
    bad = sorted(n for n in picks if not 1 <= n <= len(files))
    if bad:
        sys.exit(f"No photo number(s) {bad} (valid: 1-{len(files)})")

    emb_file = d / "emb.npy"
    emb = np.load(emb_file)
    if emb.shape[0] != len(files):
        sys.exit("emb.npy does not match the photo count - re-add this person")

    keep_rows = [i for i in range(len(files)) if (i + 1) not in picks]
    for i, f in enumerate(files, 1):
        if i in picks:
            f.unlink()

    if not keep_rows:
        shutil.rmtree(d, ignore_errors=True)
    else:
        # rename via temp names so renumbering cannot overwrite another photo
        kept = photo_files(d)
        for j, f in enumerate(kept, 1):
            f.rename(d / f"tmp_{j:03d}.jpg")
        for j in range(1, len(kept) + 1):
            (d / f"tmp_{j:03d}.jpg").rename(d / f"{j:03d}.jpg")
        np.save(emb_file, emb[keep_rows])

    db = jf.FaceDB(jf.FACES_DIR)  # reloads from disk
    db._write_list()
    print(f"Deleted {len(picks)} photo(s) of {args.name}")


def main():
    parser = argparse.ArgumentParser(
        description="Add, list or delete saved face photos."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_add = sub.add_parser("add", help="add photos from a folder")
    p_add.add_argument("name")
    p_add.add_argument("folder")
    p_add.set_defaults(func=cmd_add)

    p_list = sub.add_parser("list", help="list photo numbers for a person")
    p_list.add_argument("name")
    p_list.set_defaults(func=cmd_list)

    p_del = sub.add_parser("delete", help="delete photos by number (see list)")
    p_del.add_argument("name")
    p_del.add_argument("numbers", nargs="+", type=int)
    p_del.set_defaults(func=cmd_delete)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
