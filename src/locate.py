"""득점 직전 장면들에서 슛한 위치를 찾는다: 카메라 방향 맞추기(SIFT) -> 사람과 공 찾기(YOLO11) -> 골대에 온 공을 거꾸로 따라가 던진 선수 찾기."""
import json, os
from functools import lru_cache
from pathlib import Path
import cv2, numpy as np
REFS = Path(os.environ.get('COURT_REFS') or Path(__file__).parents[1]/'refs')
MODEL = os.environ.get('BALL_MODEL', 'yolo11x.pt')  # 파일이 없으면 ultralytics가 공개 가중치를 내려받는다
pr = lambda H, p: (lambda z: z[:, :2] / z[:, 2:])(np.c_[np.float64(p).reshape(-1, 2), np.ones(len(np.float64(p).reshape(-1, 2)))] @ H.T)
sift = cv2.SIFT_create(3000)
def mask(shape, boxes=()):
    h, w = shape[:2]; m = np.full((h, w), 255, np.uint8); m[int(h*.86):] = 0; m[:int(h*.15), int(w*.74):] = 0  # 점수판과 방송사 표시
    for x0, y0, x1, y1 in boxes: m[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)] = 0
    return m
def feat(im, boxes=()):
    k, d = sift.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), mask(im.shape, boxes)); return np.float32([p.pt for p in k]), d
def match(a, b):  # a 화면 -> b 화면
    if a[1] is None or len(a[0]) < 20: return None, 0
    m = [p for p, q in cv2.BFMatcher().knnMatch(a[1], b[1], k=2) if p.distance < .75*q.distance]
    if len(m) < 12: return None, 0
    H, ok = cv2.findHomography(a[0][[p.queryIdx for p in m]], b[0][[p.trainIdx for p in m]], cv2.RANSAC, 4); n = 0 if H is None else int(ok.sum())
    return (H, n) if n >= 12 and n > .3*len(m) else (None, n)
@lru_cache
def refs():
    out = []
    for f in sorted(REFS.glob('*.json')):
        r = json.loads(f.read_text(encoding='utf8')); r['name'] = f.stem; r['H'] = np.array(r['H']); r['feat'] = feat(cv2.imdecode(np.fromfile(f.with_suffix('.jpg'), np.uint8), 1), r.get('people', [])); out.append(r)
    return out
@lru_cache
def model():
    from ultralytics import YOLO
    return YOLO(MODEL)
def detect(ims, device):
    out = []
    for i in range(0, len(ims), 4):
        for r in model().predict(ims[i:i+4], classes=[0, 32], conf=.05, imgsz=1280, verbose=False, device=device):
            b = np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()]; out.append((b[(b[:, 5] == 0) & (b[:, 4] > .3)][:, :5], b[b[:, 5] == 32][:, :5]))
    return out
def cameras(ims, dets):
    """장면마다 [기준 장면, 화면->기준 변환]. 기준과 직접 맞지 않으면 앞뒤 장면을 거쳐 맞춘다."""
    fs = [feat(im, d[0][:, :4]) for im, d in zip(ims, dets)]; score = {}
    for r in refs():
        for i in range(0, len(ims), 6): score[r['name']] = score.get(r['name'], 0) + match(fs[i], r['feat'])[1]*(match(fs[i], r['feat'])[0] is not None)
    if not score or max(score.values()) == 0: return None, []
    ref = max(refs(), key=lambda r: score[r['name']]); T = [match(f, ref['feat']) for f in fs]; T = [t if n >= 25 else None for t, n in T]
    for order in (range(1, len(T)), range(len(T)-2, -1, -1)):
        for i in order:
            j = i-1 if order.step == 1 else i+1
            if T[i] is None and T[j] is not None:
                h, n = match(fs[i], fs[j]); T[i] = None if h is None or n < 40 else T[j] @ h
    return ref, T
def color(im, box):
    """상의에서 유니폼 색마다 차지하는 비율."""
    x0, y0, x1, y1 = box; w, h = x1-x0, y1-y0; t = im[int(max(0, y0+h*.18)):int(y0+h*.5), int(max(0, x0+w*.28)):int(x0+w*.72)]
    if not t.size: return None
    H, S, V = [c.astype(int) for c in cv2.split(cv2.cvtColor(t, cv2.COLOR_BGR2HSV))]; sat = (S > 130) & (V > 50); f = lambda m: float(m.mean())
    return {'white': f((S < 60) & (V > 135)), 'black': f(V < 65), 'red': f(sat & ((H < 14) | (H > 168))), 'yellow': f(sat & (H >= 18) & (H < 36)), 'green': f((S > 70) & (V > 30) & (H >= 36) & (H < 92)), 'blue': f((S > 90) & (V > 40) & (H >= 92) & (H < 135)), 'purple': f((S > 60) & (H >= 135) & (H <= 168))}
def kits(ims, dets, want):
    """넣은 팀의 유니폼 색(want[0])이 상대 색(want[1])보다 1.1배 이상 많은 사람만 후보로 남긴다. 흰색을 찾을 때 검은색이 많으면 심판이나 운영 요원으로 본다."""
    if not want: return None
    return {(i, k): bool((c := color(im, b[:4])) and c[want[0]] > .12 and c[want[0]] >= 1.1*c[want[1]] and not (want[0] == 'white' and c['black'] > .25)) for i, (im, (p, _)) in enumerate(zip(ims, dets)) for k, b in enumerate(p)}
def solve(ref, T, dets, kit=None):
    """골대에 닿은 공에서 거꾸로 따라가 던진 선수를 찾는다."""
    if ref is None: return {'error': '기준 화면과 맞지 않는 체육관입니다'}
    rim = np.float64(ref['rim']); inv = [None if t is None else np.linalg.inv(t) for t in T]; near = []
    m = np.hypot(*(rim[1]-rim[0]))/.45  # 기준 화면의 골대 근처 1m가 몇 점인지
    balls = []
    for (p, b), t in zip(dets, T): balls.append([] if t is None or not len(b) else [(pr(t, [[(x0+x1)/2, (y0+y1)/2]])[0], c, (x0, y0, x1, y1)) for x0, y0, x1, y1, c in b])
    # 여러 장면에서 같은 자리에 멈춰 있는 것은 공이 아니다(머리, 조명, 광고판)
    pts = [(i, q) for i, l in enumerate(balls) for q, _, _ in l]
    moving = lambda q: len({i for i, o in pts if np.hypot(*(o-q)) < .12*m}) < 7
    balls = [[x for x in l if moving(x[0])] for l in balls]; c = rim.mean(0)
    for i, l in enumerate(balls):
        for q, cf, _ in l:
            if cf >= .1 and abs(q[0]-c[0]) < .75*m and -1.6*m < q[1]-c[1] < .7*m: near.append(i)
    if not near: return {'error': '골대로 간 공을 찾지 못했습니다'}
    # 골대 앞에 온 묶음 가운데 마지막 것의 첫 장면에서 시작해, 이어질 수 있는 거리의 공만 거꾸로 잇는다
    near = sorted(set(near)); first = near[-1]
    while any(first-k in near for k in (1, 2)): first = first-1 if first-1 in near else first-2
    if first < 2: return {'error': '던지는 장면이 없습니다'}
    def holder(i, bx, by, bw, reach=.6):
        best = None
        for k, (a0, b0, a1, b1, pc) in enumerate(dets[i][0]):
            h = b1-b0
            if kit is not None and not kit[i, k]: continue
            if not (a0-bw*.8 < bx < a1+bw*.8 and b0-h*.45 < by < b0+h*reach): continue
            g = pr(ref['H'] @ T[i], [[(a0+a1)/2, b1]])[0]
            if abs(g[0]) > 7.5 or not -.5 < g[1] < 14.5: continue
            d = abs(bx-(a0+a1)/2)/h + abs(by-b0)/h
            if best is None or d < best[0]: best = (d, i, 0, g, (a0, b0, a1, b1), (bx, by), 1)
        return best
    q0 = max((x for x in balls[first] if x[1] >= .1 and abs(x[0][0]-c[0]) < .75*m and -1.6*m < x[0][1]-c[1] < .7*m), key=lambda x: x[1]); at, pos, bb = first, q0[0], q0[2]; out = None
    for i in range(first-1, max(-1, first-13), -1):
        if T[i] is None: continue
        gap = at-i
        if gap > 4: break
        c2 = [x for x in balls[i] if np.hypot(*(x[0]-pos)) < (1.2+1.5*gap)*m]
        if not c2: continue
        x = max(c2, key=lambda x: x[1]-.12*np.hypot(*(x[0]-pos))/m/gap); at, pos, bb = i, x[0], x[2]
        out = holder(i, (bb[0]+bb[2])/2, (bb[1]+bb[3])/2, bb[2]-bb[0])
        if out: out = (*out[:6], x[1]); break
    if not out:  # 공이 가려졌으면 마지막으로 본 공에서 가장 가까운 선수로 한다
        i = at; bx, by = (bb[0]+bb[2])/2, (bb[1]+bb[3])/2; cand = []
        for j in (i, i-1, i-2):
            if j < 0 or T[j] is None: continue
            p = pr(np.linalg.inv(T[j]), [pos])[0]
            for k, (a0, b0, a1, b1, pc) in enumerate(dets[j][0]):
                if kit is not None and not kit[j, k]: continue
                g = pr(ref['H'] @ T[j], [[(a0+a1)/2, b1]])[0]
                if abs(g[0]) < 7.5 and -.5 < g[1] < 14.5: cand.append((np.hypot((a0+a1)/2-p[0], b0-p[1])/(b1-b0), j, 0, g, (a0, b0, a1, b1), tuple(p), 0))
        if cand and min(cand)[0] < 1.6: out = min(cand, key=lambda z: z[0])
    if not out: return {'error': '던진 선수를 찾지 못했습니다'}
    _, i, k, g, box, ball, cf = out
    if i == 0: return {'error': '던지는 장면이 없습니다'}  # 첫 장면이면 그전에 던졌을 수 있다
    return {'x': round(float(np.clip(g[0], -7.4, 7.4)), 2), 'y': round(float(max(.1, g[1])), 2), 'frame': i, 'rimFrame': first, 'box': [round(float(v)) for v in box], 'ball': [round(float(v)) for v in ball], 'conf': round(float(cf), 2), 'ref': ref['name']}
def locate(jpegs, want=None, device=None):
    import torch
    ims = [cv2.imdecode(np.frombuffer(j, np.uint8), 1) for j in jpegs]; dets = detect(ims, device or (0 if torch.cuda.is_available() else 'cpu')); ref, T = cameras(ims, dets); return solve(ref, T, dets, kits(ims, dets, want))
