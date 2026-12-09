import numpy as np
from tinygrad import Tensor
from tinygrad.helpers import Context
from tinygrad.nn.optim import Adam

COEFFS = (3.4445, -4.775, 2.0315)


def group_one():
    weight = Tensor([0.2, -0.4, 0.6, 0.1, -0.3, 0.5, 0.7, -0.2]).reshape(4, 2)
    other = Tensor([0.3, -0.2, 0.4, 0.1, -0.5, 0.6, 0.2, -0.1, 0.4]).reshape(3, 3)
    return weight, other


def group_two():
    weight = Tensor([0.4, -0.1, 0.2, 0.5, -0.3, 0.6, -0.2, 0.1]).reshape(2, 4)
    other = Tensor([0.2, -0.4, 0.3, 0.1, -0.2]).reshape(5, 1)
    return weight, other


def first(t):
    return float(np.reshape(t.numpy(), -1)[0])


def show(title, maker, cut):
    print("==", title)
    cases = (
        (False, 1, False, "split-once"),
        (True, 1, False, "flat-once"),
        (False, 2, False, "split"),
        (True, 2, False, "flat"),
        (False, 2, True, "split-miss"),
        (True, 2, True, "flat-miss"),
    )
    for fused, steps, drop, tag in cases:
        weight, other = maker()
        try:
            with Context(TRAINING=1):
                opt = Adam([weight, other], lr=0.01, b1=0.9, b2=0.95, eps=1e-8, fused=fused,
                           ns_steps=5, ns_coefficients=COEFFS)
                for i, scale in enumerate((0.5, -0.25)[:steps]):
                    loss = ((weight * weight).mean() + (other * other).mean()) * (1 + scale)
                    opt.zero_grad()
                    loss.backward()
                    if drop and i == 1:
                        other.grad = None
                    opt.step()
            moment = np.concatenate([np.reshape(t.numpy(), -1) for t in opt.m])
            second = np.concatenate([np.reshape(t.numpy(), -1) for t in opt.v])
            line = (f"{tag} a0 {first(weight):.6f} b0 {first(other):.6f} "
                    f"mlen {moment.size} m0 {float(moment[0]):.6f} mb {float(moment[cut]):.6f} "
                    f"vb {float(second[cut]):.6f}")
            if len(opt.m) == 1:
                orthogonal = np.reshape(opt.m[0].newton_schulz(5, COEFFS).numpy(), -1)
                line += f" ns0 {float(orthogonal[0]):.6f} nsb {float(orthogonal[cut]):.6f}"
            print(line)
        except Exception as e:
            msg = str(e).splitlines()
            print(tag, type(e).__name__, (msg[0] if msg else "")[:160])


if __name__ == "__main__":
    show("g1", group_one, 8)
    show("g2", group_two, 8)
