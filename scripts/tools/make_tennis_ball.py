# Copyright 2026 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Dayeon Woo

"""Generate the visual mesh and texture of the tennis ball."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[2] / "source/assets/objects/tennis_ball"
FELT = np.array([214, 232, 64], float)
SEAM = np.array([238, 238, 228], float)
SEAM_B = 0.27
SEAM_HALF_WIDTH_M = 0.002


def seam_points(n: int = 4000) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a, b = 1 - SEAM_B, SEAM_B
    return np.stack([a * np.cos(t) + b * np.cos(3 * t), a * np.sin(t) - b * np.sin(3 * t),
                     2 * np.sqrt(a * b) * np.sin(2 * t)], 1)


def directions(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    lon, lat = 2 * np.pi * u, np.pi * (v - 0.5)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def texture(width: int, radius: float, seed: int) -> np.ndarray:
    h = width // 2
    v, u = np.meshgrid(1 - (np.arange(h) + 0.5) / h, (np.arange(width) + 0.5) / width, indexing="ij")
    d = directions(u, v).reshape(-1, 3)
    seam = seam_points()
    angle = np.empty(len(d))
    for i in range(0, len(d), 65536):
        angle[i:i + 65536] = np.arccos(np.clip(d[i:i + 65536] @ seam.T, -1, 1)).min(1)
    dist = (angle * radius).reshape(h, width)
    rng = np.random.default_rng(seed)
    fuzz = rng.normal(0, 1, (h, width))
    fuzz = (fuzz + np.roll(fuzz, 1, 0) + np.roll(fuzz, 1, 1) + np.roll(fuzz, -1, 1)) / 4
    felt = FELT[None, None] * (1 + 0.06 * fuzz[..., None])
    w = np.clip((SEAM_HALF_WIDTH_M - dist) / 0.0004 + 0.5, 0, 1)[..., None]
    return np.clip(felt * (1 - w) + SEAM * w, 0, 255).astype(np.uint8)


def write_obj(path: Path, radius: float, n_lat: int, n_lon: int):
    u, v = np.arange(n_lon + 1) / n_lon, np.arange(n_lat + 1) / n_lat
    vv, uu = np.meshgrid(v, u, indexing="ij")
    p = directions(uu, vv).reshape(-1, 3) * radius
    uv = np.stack([uu, vv], -1).reshape(-1, 2)

    def idx(i, j):
        return i * (n_lon + 1) + j + 1

    lines = []
    lines += [f"v {x:.7f} {y:.7f} {z:.7f}" for x, y, z in p]
    lines += [f"vt {s:.6f} {t:.6f}" for s, t in uv]
    for i in range(n_lat):
        for j in range(n_lon):
            a, b, c, d = idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)
            if i > 0:
                lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
            if i < n_lat - 1:
                lines.append(f"f {a}/{a} {c}/{c} {d}/{d}")
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--width", type=int, default=1024, help="texture width in pixels")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    geom = ET.parse(OUT / "tennis_ball.xml").find(".//geom[@name='ball']")
    radius = float(geom.get("size"))
    (OUT / "meshes").mkdir(exist_ok=True)
    write_obj(OUT / "meshes/tennis_ball.obj", radius, n_lat=48, n_lon=96)
    Image.fromarray(texture(args.width, radius, args.seed)).save(OUT / "meshes/tennis_ball.png", optimize=True)
    print(f"wrote {OUT / 'meshes'} (radius {radius} m)")


if __name__ == "__main__":
    main()
