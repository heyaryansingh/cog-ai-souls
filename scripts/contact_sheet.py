"""Whole-fight contact sheet: N frames evenly spaced through a video, in a grid. usage: contact_sheet.py VIDEO OUT.jpg [cols rows]"""
import sys, cv2, numpy as np
vid, out = sys.argv[1:3]; C, R = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (4, 3)
cap = cv2.VideoCapture(vid); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); tiles = []
for k in np.linspace(0.03 * n, 0.97 * n, C * R).astype(int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, k); ok, f = cap.read(); f = cv2.resize(f if ok else np.zeros((540, 960, 3), np.uint8), (480, 270))
    cv2.putText(f, str(len(tiles) + 1), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2); tiles.append(f)
cv2.imwrite(out, np.vstack([np.hstack(tiles[r * C:(r + 1) * C]) for r in range(R)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
