"""실제 영상 없이, 가상 카메라와 가상 슛으로 좌표 변환과 던진 선수 찾기를 확인한다."""
import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
from court import solve as court_homography
from locate import pr, solve

class Court(unittest.TestCase):
    def test_homography_round_trip(self):
        pts = [((300, 300), (-7.5, 0)), ((900, 300), (7.5, 0)), ((1100, 650), (7.5, 14)), ((100, 650), (-7.5, 14))]
        H = court_homography(pts)
        for screen, court in pts: np.testing.assert_allclose(pr(H, [court])[0], screen, atol=1e-2)

class Shot(unittest.TestCase):
    ref = {'name': 'virtual', 'H': np.array([[.0125, 0, -8], [0, .025, -7.5], [0, 0, 1.]]), 'rim': [[620, 200], [660, 200]]}
    def scene(self):
        person = np.array([[400, 460, 460, 640, .9]], float); dets = []
        path = [(430, 470), (430, 465), (450, 420), (500, 320), (560, 220), (600, 180), (640, 195)]
        for x, y in path: dets.append((person, np.array([[x-10, y-10, x+10, y+10, .8]], float)))
        return dets
    def test_finds_shooter(self):
        dets = self.scene(); r = solve(self.ref, [np.eye(3)] * len(dets), dets)
        self.assertNotIn('error', r); self.assertAlmostEqual(r['x'], -2.62, delta=.1); self.assertAlmostEqual(r['y'], 8.5, delta=.1)
    def test_no_ball(self):
        dets = [(p, np.zeros((0, 5))) for p, _ in self.scene()]
        self.assertIn('error', solve(self.ref, [np.eye(3)] * len(dets), dets))
    def test_unknown_gym(self): self.assertIn('error', solve(None, [], []))

if __name__ == '__main__': unittest.main()
