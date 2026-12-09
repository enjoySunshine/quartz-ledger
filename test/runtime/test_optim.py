import numpy as np
import torch
import unittest
from tinygrad import Tensor, Device, dtypes
from tinygrad.nn.optim import Adam, SGD, AdamW, Muon, LAMB
from tinygrad.helpers import Context
from test.helpers import needs_devices

np.random.seed(1337)
x_init = np.random.randn(1,4).astype(np.float32)
W_init = np.random.randn(4,4).astype(np.float32)

def _param(tensor, val):
  return tensor(val, requires_grad=True) if tensor is torch.tensor else tensor(val)

class TeenyNet:
  def __init__(self, tensor):
    self.x = _param(tensor, x_init.copy())
    self.W = _param(tensor, W_init.copy())
  def forward(self):
    return (self.x * self.W).sum()

def step(tensor, optim, steps=1, **kwargs):
  net = TeenyNet(tensor)
  optim = optim([net.x, net.W], **kwargs)
  for _ in range(steps):
    out = net.forward()
    optim.zero_grad()
    out.backward()
    optim.step()
  return net.x.detach().numpy(), net.W.detach().numpy()

class TestOptim(unittest.TestCase):
  def setUp(self): self.enterContext(Context(TRAINING=1))

  def _test_optim(self, tinygrad_optim, torch_optim, steps, opts, atol, rtol):
    for x,y in zip(step(Tensor, tinygrad_optim, steps, **opts),
                   step(torch.tensor, torch_optim, steps, **opts)):
      np.testing.assert_allclose(x, y, atol=atol, rtol=rtol)

  def _test_sgd(self, steps, opts, atol, rtol): self._test_optim(SGD, torch.optim.SGD, steps, opts, atol, rtol)
  def _test_adam(self, steps, opts, atol, rtol): self._test_optim(Adam, torch.optim.Adam, steps, opts, atol, rtol)
  def _test_adamw(self, steps, opts, atol, rtol): self._test_optim(AdamW, torch.optim.AdamW, steps, opts, atol, rtol)
  def _test_muon(self, steps, opts, atol, rtol): self._test_optim(Muon, torch.optim.Muon, steps, opts, atol, rtol)

  def test_multistep_sgd_high_lr_momentum(self): self._test_sgd(2, {'lr': 10, 'momentum': 0.9}, 1e-5, 3e-4)
  def test_multistep_sgd_high_lr_nesterov_momentum_wd(self):
    self._test_sgd(2, {'lr': 9, 'momentum': 0.9, 'nesterov': True, 'weight_decay': 0.1}, 1e-5, 3e-4)

  def test_multistep_muon_high_lr_teeny(self): self._test_muon(2, {'lr': 1.1}, 1e-2, 5e-4)

  def test_multistep_adam_high_lr(self): self._test_adam(2, {'lr': 10}, 2e-3, 5e-4)

  def test_multistep_adamw_high_lr(self): self._test_adamw(2, {'lr': 10}, 5e-4, 2e-3)

  def test_duped_weights(self):
    losses = []
    for i in range(2):
      w = Tensor(x_init.copy())
      opt = SGD([w], lr=0.1) if i == 0 else SGD([w, w], lr=0.1)

      loss = None
      for _ in range(2):
        loss = w.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
      losses.append(loss.numpy())

    np.testing.assert_allclose(losses[0], losses[1], atol=1e-4, rtol=0)

  @unittest.skipUnless(dtypes.half in Device[Device.DEFAULT].renderer.supported_dtypes(), "need half")
  def test_mixed_precision(self):
    self.enterContext(Context(DEFAULT_FLOAT=dtypes.half))
    # weight update would overflow without upcasting
    self._test_sgd(1, {'lr': 1e10}, 1e-6, 3e-4)

  def test_assert_tensor_train(self):
    t = Tensor.ones((1,1))
    optimizer = Adam([t])
    optimizer.zero_grad()
    t.sum().backward()
    with Context(TRAINING=0):
      self.assertRaises(RuntimeError, optimizer.step)
    with Context(TRAINING=1):
      optimizer.step()

  def test_adam_newton_schulz_blockwise(self):
    # NS-Adam orthogonalizes the m/sqrt(v) direction per parameter block, in both fused and unfused form
    coeffs = (3.4445, -4.775, 2.0315)
    def make():
      weight = Tensor([0.2,-0.4,0.6,0.1,-0.3,0.5,0.7,-0.2]).reshape(4,2)
      other = Tensor([0.3,-0.2,0.4,0.1,-0.5,0.6,0.2,-0.1,0.4]).reshape(3,3)
      return weight, other
    def drive(fused, drop):
      weight, other = make()
      opt = Adam([weight, other], lr=0.01, b1=0.9, b2=0.95, eps=1e-8, fused=fused,
                 ns_steps=5, ns_coefficients=coeffs)
      for i, scale in enumerate((0.5, -0.25)):
        loss = ((weight*weight).mean() + (other*other).mean()) * (1+scale)
        opt.zero_grad(); loss.backward()
        if drop and i == 1: other.grad = None
        opt.step()
      moment = np.concatenate([np.reshape(t.numpy(), -1) for t in opt.m])
      second = np.concatenate([np.reshape(t.numpy(), -1) for t in opt.v])
      return weight.numpy(), other.numpy(), moment, second, opt

    # single step values must be reproducible on their own
    w1, o1 = make()
    opt1 = Adam([w1, o1], lr=0.01, b1=0.9, b2=0.95, ns_steps=5, ns_coefficients=coeffs)
    (((w1*w1).mean()+(o1*o1).mean())*1.5).backward(); opt1.step()
    np.testing.assert_allclose(np.reshape(w1.numpy(), -1)[0], 0.196375, atol=1e-6)
    np.testing.assert_allclose(np.reshape(o1.numpy(), -1)[0], 0.297679, atol=1.5e-6)

    w_split, o_split, m_split, v_split, opt_split = drive(False, False)
    w_flat, o_flat, m_flat, v_flat, opt_flat = drive(True, False)
    # fused and unfused keep identical weights and moments
    np.testing.assert_allclose(w_split, w_flat, atol=2e-6)
    np.testing.assert_allclose(o_split, o_flat, atol=2e-6)
    np.testing.assert_allclose(m_split, m_flat, atol=2e-6)
    np.testing.assert_allclose(v_split, v_flat, atol=2e-6)
    self.assertEqual(m_split.size, 17)
    np.testing.assert_allclose(np.reshape(w_split, -1)[0], 0.192786, atol=1e-6)
    np.testing.assert_allclose(np.reshape(o_split, -1)[1], -0.195563, atol=1e-6)
    np.testing.assert_allclose(m_split[0], 0.010432, atol=1e-6)
    np.testing.assert_allclose(m_split[8], 0.013961, atol=1e-6)
    np.testing.assert_allclose(v_split[8], 0.000598, atol=1e-6)

    # a block without a gradient keeps its weight and both moments; the flat buffer keeps its full length
    w_miss, o_miss, m_miss, v_miss, opt_miss = drive(True, True)
    self.assertEqual(m_miss.size, 17)
    np.testing.assert_allclose(np.reshape(o_miss, -1)[0], 0.297679, atol=1.5e-6)
    np.testing.assert_allclose(np.reshape(o_miss, -1)[1], -0.197678, atol=1.5e-6)
    np.testing.assert_allclose(m_miss[8], 0.010000, atol=1e-7)
    np.testing.assert_allclose(v_miss[8], 0.000500, atol=1e-7)
    np.testing.assert_allclose(np.reshape(w_miss, -1)[0], 0.192786, atol=1e-6)
    np.testing.assert_allclose(m_miss[0], 0.010432, atol=1e-6)

    # the single flat first moment is orthogonalized block-wise, not by reshaping all 17 values as one matrix
    def flat_ns(opt):
      parts = [opt.m[0][opt.pos_params[i]:opt.pos_params[i+1]].reshape(tt.shape)
               .newton_schulz(5, coeffs).reshape(-1) for i, tt in enumerate(opt.params)]
      return np.reshape(Tensor.cat(*parts, dim=0).numpy(), -1)
    ns_flat = flat_ns(opt_flat)
    ns_a = np.reshape(opt_split.m[0].newton_schulz(5, coeffs).numpy(), -1)
    ns_b = np.reshape(opt_split.m[1].newton_schulz(5, coeffs).numpy(), -1)
    np.testing.assert_allclose(ns_flat, np.concatenate([ns_a, ns_b]), atol=2e-6)
    np.testing.assert_allclose(ns_flat[0], 0.007310, atol=1e-6)
    np.testing.assert_allclose(ns_flat[8], 0.805017, atol=1.5e-6)

  def test_lamb_cpu_offload(self):
    # test that LAMB works when optimizer params (m, v, b1_t, b2_t) are moved to CPU
    t = Tensor(x_init.copy())
    opt = LAMB([t])
    # move optimizer state to CPU
    for p in opt.m + opt.v + [opt.b1_t, opt.b2_t]: p.to_("CPU")
    # run a step
    t.sum().backward()
    opt.step()
    self.assertEqual(t.device, Device.DEFAULT)
    self.assertEqual(opt.m[0].device, "CPU")

  @needs_devices(2)
  def test_lamb_cpu_offload_multi(self):
    ds = tuple(f"{Device.DEFAULT}:{i}" for i in range(2))
    t = Tensor(x_init.copy()).shard(ds, axis=1)
    ds = t.device
    opt = LAMB([t])
    # move optimizer state to CPU
    for p in opt.m + opt.v + [opt.b1_t, opt.b2_t]: p.to_("CPU")
    # run a step
    t.sum().backward()
    opt.step()
    self.assertEqual(t.device, ds)
    self.assertEqual(opt.m[0].device, "CPU")

if __name__ == '__main__':
  unittest.main()
