// 실제 중계 장면 없이, 숫자 견본으로 그린 가상 점수판과 가상 경기로 확인한다.
import test from 'node:test';
import assert from 'node:assert/strict';
import { BOX, DIGITS, readBoard, scoreTracker, clockSeconds } from '../src/scoreboard.mjs';
import { compare } from '../src/compare_quarters.mjs';

function screen(texts) {
  return { getImageData(x, y, w, h) {
    const key = Object.keys(BOX).find(k => BOX[k][0] === x), data = new Uint8ClampedArray(w * h * 4); let at = 3;
    const set = (i, j, v) => { const p = (j * w + i) * 4; data[p] = data[p + 1] = data[p + 2] = Math.max(data[p], v); data[p + 3] = 255; };
    for (const ch of texts[key]) {
      if (ch === ':') { for (const j of [13, 14, 21, 22]) for (const i of [0, 1]) set(at + i, j, 255); at += 5; continue; }
      const d = DIGITS.find(z => z.ch === ch), H = 20, W = Math.round(H * d.ratio);
      for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) set(at + i, 8 + j, d.v[Math.floor(j * 14 / H) * 10 + Math.floor(i * 10 / W)] * 28);
      at += W + 3;
    }
    return { data, width: w, height: h };
  } };
}
test('가상 점수판에서 점수, 쿼터, 시계를 읽는다', () => {
  assert.deepEqual(readBoard(screen({ left: '48', right: '52', q: '3Q', clock: '7:16' })), { left: 48, right: 52, q: '3', sec: 436 });
});
test('점수판이 없으면 null을 돌려준다', () => {
  assert.equal(readBoard(screen({ left: '', right: '', q: '', clock: '' })), null);
});
test('시계 글자를 초로 바꾼다', () => {
  assert.equal(clockSeconds('1000', 2), 600); assert.equal(clockSeconds('95', 1), 9.5); assert.equal(clockSeconds('175', 2), null);
});
test('같은 점수를 두 번 읽어야 득점으로 본다', () => {
  const t = scoreTracker(), r = (left, sec) => ({ left, right: 0, q: '1', sec });
  t.feed(0, r(0, 600)); assert.deepEqual(t.feed(1, r(2, 599)), []);
  assert.deepEqual(t.feed(2, r(2, 598)).map(e => [e.side, e.pts]), [['left', 2]]);
});
test('가상 경기의 쿼터 점수를 대조한다', () => {
  const rows = []; let L = 0, R = 0, t = 0;
  for (let q = 1; q <= 4; q++) for (let s = 600; s >= 0; s -= 5) {
    if (s === 500) L += 3; if (s === 300) R += 2;
    rows.push([t, { left: `${L}`, right: `${R}`, q: `${q}Q`, clock: `${Math.floor(s / 60)}${String(s % 60).padStart(2, '0')}`, dots: 2 }]); t += 5;
  }
  assert.equal(compare(rows, { left: [3, 3, 3, 3], right: [2, 2, 2, 2] }).ok, 8);
});
