import math

import jittor as jt

from sobb.models.boxes.sobb_ops import sobb_decode, sobb_encode


def test_sobb_cycle():
    obb_w, obb_h, obb_a = 150.0, 50.0, math.pi / 6.0
    cos_a, sin_a = abs(math.cos(obb_a)), abs(math.sin(obb_a))
    gw = obb_w * cos_a + obb_h * sin_a
    gh = obb_w * sin_a + obb_h * cos_a

    hbb = jt.array([[100., 100., gw, gh]])
    obb = jt.array([[100., 100., obb_w, obb_h, obb_a]])

    deltas = sobb_encode(hbb, obb)
    decoded_obb = sobb_decode(hbb, deltas)
    assert jt.all(jt.abs(obb - decoded_obb) < 1e-3)
    print("SOBB cycle test passed")


if __name__ == "__main__":
    test_sobb_cycle()
