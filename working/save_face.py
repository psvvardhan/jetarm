import sys
from pathlib import Path

import cv2

import jetarm_face as jf

name = sys.argv[1]
src = Path(sys.argv[2])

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
db.add(name, images, embs)
print(f"Saved {len(embs)} photos for {name}")
