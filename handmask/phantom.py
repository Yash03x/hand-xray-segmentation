"""An analytic 2-D test object. No patient pixels, learned shape or scan template."""

import cv2
import numpy as np

from .data import SIZE

# Coordinates in a 256-unit square, in thumb-to-little-finger order.
# Each finger starts at its metacarpal base. Subsequent segments represent
# two phalanges for the thumb and three for each of the other digits.
DIGITS = [
    [(106, 166), (73, 147), (50, 127), (34, 105)],
    [(121, 163), (93, 108), (82, 70), (76, 47), (72, 29)],
    [(134, 162), (126, 101), (125, 58), (124, 32), (124, 10)],
    [(144, 165), (154, 105), (165, 67), (171, 43), (176, 25)],
    [(155, 167), (178, 116), (193, 87), (203, 70), (211, 56)],
]


def field(seed=40):
    """Build normalized coordinates and soft-tissue/bone thickness fields."""
    factor = 3
    n = SIZE * factor
    y, x = np.mgrid[:n, :n].astype(np.float32) / factor
    tissue = np.zeros_like(x)
    bone = np.zeros_like(x)
    rng = np.random.default_rng(seed)

    def segment(a, b, r0, r1, hard=False):
        ax, ay = a
        bx, by = b
        d = np.hypot(bx - ax, by - ay)
        along = ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / d
        side = ((x - ax) * (by - ay) - (y - ay) * (bx - ax)) / d
        pos = np.clip(along / d, 0, 1)
        radius = (1 - pos) * r0 + pos * r1
        if hard:
            # Broader ends with a narrower shaft. The two layers give a
            # cortical rim and a translucent centre in this toy projection.
            radius = radius * (
                0.74
                + 0.26
                * (np.exp(-((pos / 0.17) ** 2)) + np.exp(-(((1 - pos) / 0.18) ** 2)))
            )
        r = (side / radius) ** 2 + (
            (along - pos * d) / (radius * (0.65 if hard else 1))
        ) ** 2
        thickness = np.sqrt(np.maximum(0, 1 - r))
        if hard:
            shell = thickness - 0.70 * np.sqrt(np.maximum(0, 0.68 - r))
            bone[:] += shell * (0.68 + radius / 12) * (1 + 0.05 * np.cos(side * 3))
        else:
            np.maximum(tissue, thickness, out=tissue)

    palm = np.zeros_like(x, dtype=np.uint8)
    outline = np.int32(
        [
            (82, 108),
            (91, 96),
            (121, 91),
            (158, 95),
            (189, 108),
            (184, 139),
            (174, 162),
            (162, 181),
            (163, 206),
            (102, 206),
            (96, 176),
            (65, 146),
            (76, 132),
            (88, 136),
        ]
    )
    cv2.fillPoly(palm, [outline * factor], 1)
    edge = cv2.distanceTransform(palm, cv2.DIST_L2, 5) / factor
    tissue[:] = np.sqrt(np.clip(edge / 13, 0, 1))
    segment((132, 188), (133, 265), 32, 36)
    segment((101, 160), (64, 136), 24, 14)
    for i, joints in enumerate(DIGITS):
        width = [12, 11.5, 11.8, 11.1, 9.8][i]
        for j, (a, b) in enumerate(zip(joints, joints[1:])):
            f = 1 - 0.065 * j
            segment(a, b, width * f, width * (f - 0.06))
            radii = (
                (0.64, 0.53)
                if not j
                else ((0.56, 0.42) if j < len(joints) - 2 else (0.46, 0.31))
            )
            r0, r1 = [width * r for r in radii]
            axis = np.subtract(b, a)
            axis = axis / np.linalg.norm(axis)
            segment(
                np.array(a) + axis * (0.65 * r0 + 0.92),
                np.array(b) - axis * (0.65 * r1 + 1.02),
                r0,
                r1,
                True,
            )

    for i, (cx, cy, rx, ry, angle) in enumerate(
        [
            (109, 174, 7, 6, -0.4),
            (122, 173, 5.5, 6, 0.3),
            (135, 173, 6.8, 9, 0.1),
            (151, 176, 8, 7, 0.5),
            (117, 186, 10, 5.8, -0.5),
            (133, 188, 7.4, 6, 0.1),
            (148, 189, 7.1, 6.4, 0.15),
            (158, 186, 4.4, 5.2, 0.1),
        ]
    ):
        a = (x - cx) * np.cos(angle) - (y - cy) * np.sin(angle)
        b = (x - cx) * np.sin(angle) + (y - cy) * np.cos(angle)
        r2 = (a / rx) ** 2 + (b / ry) ** 2 + 0.04 * np.sin(a + i) * np.cos(b)
        bone[:] += 1.22 * (
            np.sqrt(np.maximum(0, 1 - r2)) - 0.6 * np.sqrt(np.maximum(0, 0.69 - r2))
        )
    segment((120, 203), (113, 273), 16, 9, True)
    segment((150, 201), (153, 273), 9, 8, True)

    def smooth(a, r):
        return cv2.GaussianBlur(a, (0, 0), r)

    grain = rng.standard_normal(x.shape).astype(np.float32)
    trabeculae = 1 + 0.12 * smooth(grain, 1.1) + 0.08 * smooth(grain, 2.8)
    anatomy = tissue > 0
    foreground = (tissue**0.55) * (28 + 27 * y / SIZE) + 111 * bone * trabeculae * (
        0.48 + 0.76 * y / SIZE
    )
    detector = (x > 19) & (x < 238) & (y > 1) & (y < 253)
    reference = anatomy & detector

    def reduced(a):
        return cv2.resize(
            a.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA
        )

    return (
        reduced(27 + 5 * x / SIZE + 4 * np.cos(y / 40)),
        reduced(smooth(foreground, 1.35)),
        reduced(grain),
        reduced(detector) > 0.5,
        reduced(reference) > 0.5,
    )


def simulations():
    base, signal, noise, detector, ref = field()
    y, x = np.mgrid[:SIZE, :SIZE]
    cases = {
        "Neutral": base + signal + noise * 6,
        "Faint fingers": base + signal * (0.26 + 0.74 * (y / SIZE) ** 1.35) + noise * 8,
        "Uneven light": base + signal * 0.72 + 27 * (x / SIZE) ** 1.5 + noise * 9,
    }
    for label, exposure in cases.items():
        image = np.clip(np.rint(exposure) * detector, 0, 255).astype(np.uint8)
        yield label, image, ref.astype(np.uint8)
