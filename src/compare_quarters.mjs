// 읽은 점수판 기록을 쿼터 점수로 바꾸어 공식 점수와 대조한다.
// 사용: node src/compare_quarters.mjs readings.json official.json
// readings.json: [[영상초, {left,right,q,clock,dots} 또는 null], ...]   official.json: {"left":[1Q,2Q,3Q,4Q],"right":[...]}
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
import { parseBoard, scoreTracker } from './scoreboard.mjs';

export function quarterPoints(readings) {
  const tracker = scoreTracker(), sum = { left: [0, 0, 0, 0], right: [0, 0, 0, 0] };
  for (const [t, r] of [...readings].sort((a, b) => a[0] - b[0])) for (const e of tracker.feed(t, r && parseBoard(r))) sum[e.side][e.q - 1] += e.pts;
  return sum;
}
export function compare(readings, official) {
  const got = quarterPoints(readings); let ok = 0;
  for (const s of ['left', 'right']) for (let q = 0; q < 4; q++) ok += got[s][q] === official[s][q];
  return { got, ok, total: 8 };
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [a, b] = process.argv.slice(2, 4).map(f => JSON.parse(fs.readFileSync(f, 'utf8')));
  console.log(JSON.stringify(compare(a, b)));
}
