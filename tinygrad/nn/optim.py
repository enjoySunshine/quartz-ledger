# sorted in order of increasing complexity
import itertools
from tinygrad.helpers import dedup, flatten, getenv, unwrap, FUSE_OPTIM, TRAINING
from tinygrad.tensor import Tensor
from tinygrad.dtype import dtypes, least_upper_dtype, to_dtype

class Optimizer:
  """
  Base class for all optimizers.
  """
  def __init__(self, params: list[Tensor], lr: float, device=None, fused=FUSE_OPTIM):
    if lr < 0: raise ValueError(f"Invalid learning rate: {lr}")
    self.params: list[Tensor] = dedup([x for x in params if x.is_param])
    assert len(self.params) != 0, "optimizer must have at least one param"
    self.buffers: list[Tensor] = dedup([x for x in params if not x.is_param])   # buffers are still realized
    self.device = device or self.params[0].device
    self.param_dtype = to_dtype(getenv("OPTIM_DTYPE", "float32"))
    self.fused = fused
    # store lr in at least float32 precision
    self.lr = Tensor(lr if getenv("CONST_LR") else [lr], device=self.device,
                     dtype=least_upper_dtype(dtypes.default_float, dtypes.float32))
    if self.fused: self.pos_params = list(itertools.accumulate(self.params, lambda x,y: x+y.numel(), initial=0))

  def _new_optim_param(self) -> list[Tensor]:
    if self.fused: return [Tensor.zeros(self.pos_params[-1], dtype=self.param_dtype, device=self.device)]
    if isinstance(self.device, tuple): return [Tensor.zeros_like(t, dtype=self.param_dtype) for t in self.params]
    else: return [Tensor.zeros(t.shape, dtype=self.param_dtype, device=self.device) for t in self.params]

  def zero_grad(self):
    """
    Zeroes the gradients of all the parameters.
    """
    for param in self.params: param.grad = None

  def step(self):
    """
    Performs a single optimization step.
    """
    Tensor.realize(*self.schedule_step())

  def schedule_step(self) -> list[Tensor]:
    """
    Returns the tensors that need to be realized to perform a single optimization step.
    """
    if not TRAINING: raise RuntimeError(
            f"""TRAINING={TRAINING.value}, TRAINING must be enabled to use the optimizer.
                - help: Consider using Context(TRAINING=1) before calling Optimizer.step().""")
    if self.fused:
      # optimizer fusion just concatenates all the buffers, runs the _step, then splits them back up
      # NOTE: contiguous is for speed
      out, extra = self._step([Tensor.cat(*[t.flatten() for t in self.params], dim=0)],
                              [Tensor.cat(*[unwrap(t.grad).contiguous().flatten() for t in self.params], dim=0)])
      updates = [out[0][self.pos_params[i]:self.pos_params[i+1]].reshape(tt.shape) for i, tt in enumerate(self.params)]
    else:
      updates, extra = self._step(self.params, [unwrap(t.grad) for t in self.params])
    for i, tt in enumerate(self.params): tt.assign(self._apply_update(tt, updates[i]))
    return extra+self.params+self.buffers

  def _step(self, params:list[Tensor], grads:list[Tensor]) -> tuple[list[Tensor], list[Tensor]]: raise NotImplementedError
  def _apply_update(self, t:Tensor, up:Tensor) -> Tensor: return t.detach() - up.to(t.device)

class OptimizerGroup(Optimizer):
  """
  Combines multiple optimizers into one.
  """
  def __init__(self, *optimizers: Optimizer): # pylint: disable=super-init-not-called
    self.optimizers = optimizers
    self.params, self.buffers = flatten([o.params for o in self.optimizers]), flatten([o.buffers for o in self.optimizers])
  def __getitem__(self, i): return self.optimizers[i]
  def zero_grad(self): [o.zero_grad() for o in self.optimizers]
  def schedule_step(self) -> list[Tensor]: return [x for o in self.optimizers for x in o.schedule_step()]

# LARS is essentially just trust ratio to SGD so if we just set the trust coeff 0.0 it's just standard SGD.
def SGD(params: list[Tensor], lr=0.001, momentum=0.0, weight_decay=0.0, nesterov=False, classic=False, device=None, fused=FUSE_OPTIM):
  """
  Stochastic Gradient Descent (SGD) optimizer with optional momentum and weight decay.

  `classic` is a boolean flag that determines whether to use the popular momentum update rule or the classic momentum update rule.
  """
  return LARS(params, lr, momentum, weight_decay, 0, None, nesterov, classic=classic, pre_wd=True, tcoef=0.0, device=device, fused=fused)

# Muon applies the newton schulz algorithm on gradient. also can include momentum, nesterov, and weight decay
def Muon(params: list[Tensor], lr=0.001, momentum=0.95, weight_decay=0.1, ns_steps=5, ns_coefficients=(3.4445, -4.775, 2.0315),
         nesterov=True, device=None, fused=FUSE_OPTIM):
  """
  SGD with newton-schulz iteration and post momentum weight decay.

  - Described: https://kellerjordan.github.io/posts/muon/
  - Paper: https://arxiv.org/pdf/2502.16982
  """
  assert not fused, "FUSE_OPTIM not allowed for Muon optimizer"
  return LARS(params, lr, momentum, weight_decay, ns_steps, ns_coefficients, nesterov,
              classic=False, pre_wd=False, tcoef=0.0, device=device, fused=fused)

class LARS(Optimizer):
  """
  Layer-wise Adaptive Rate Scaling (LARS) optimizer with optional momentum and weight decay.

  - Paper: https://arxiv.org/abs/1708.03888v3
  """
  def __init__(self, params:list[Tensor], lr=0.001, momentum=0.9, weight_decay=1e-4, ns_steps=0, ns_coefficients=None,
               nesterov=False, classic=True, pre_wd=True, tcoef=0.001, device=None, fused=FUSE_OPTIM):
    if momentum < 0: raise ValueError(f"Invalid momentum value: {momentum}")
    super().__init__(params, lr, device, fused)
    self.momentum, self.wd, self.ns_steps, self.ns_coefficients  = momentum, weight_decay, ns_steps, ns_coefficients
    self.nesterov, self.classic, self.pre_wd, self.tcoef = nesterov, classic, pre_wd, tcoef
    self.b = self._new_optim_param() if self.momentum else []

  def _step(self, params:list[Tensor], grads:list[Tensor]) -> tuple[list[Tensor], list[Tensor]]:
    ret = []
    for i, (t, g) in enumerate(zip(params, grads)):
      if self.tcoef != 0:
        r1 = t.detach().square().sum().sqrt()
        r2 = g.square().sum().sqrt()
        r:Tensor|float = (r1 > 0).where((r2 > 0).where(self.tcoef * r1 / (r2 + self.wd * r1), 1.0), 1.0)
      else: r = 1.0
      if self.pre_wd and self.wd > 0: g = g + self.wd * t.detach()
      # classic momentum does post learning rate update
      if self.classic: g = g * r * self.lr
      if self.momentum:
        self.b[i].assign(self.momentum * self.b[i] + g)  # NOTE: self.b[i] is zero on the first run, no if required
        g = (g + self.momentum * self.b[i]) if self.nesterov else self.b[i]
      if self.ns_coefficients: g = g.reshape(g.shape[0], -1).newton_schulz(self.ns_steps, self.ns_coefficients).reshape(g.shape)
      # popular momentum does pre learning rate update
      if not self.classic: g = g * r * self.lr
      # muon does post momentum weight decay
      if not self.pre_wd and self.wd > 0: g = g + self.wd * self.lr * t.detach()
      ret.append(g.cast(t.dtype))
    return ret, self.b

# LAMB is essentially just the trust ratio part of LARS applied to Adam/W so if we just set the trust ratio to 1.0 it's just Adam/W.
def AdamW(params: list[Tensor], lr=0.001, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.01, device=None, fused=FUSE_OPTIM):
  """
  AdamW optimizer with optional weight decay.

  - Paper: https://arxiv.org/abs/1711.05101v3
  """
  return LAMB(params, lr, b1, b2, eps, weight_decay, adam=True, device=device, fused=fused)
def Adam(params: list[Tensor], lr=0.001, b1=0.9, b2=0.999, eps=1e-8, device=None, fused=FUSE_OPTIM,
         ns_steps=0, ns_coefficients=None):
  """
  Adam optimizer.

  - Paper: https://arxiv.org/abs/1412.6980
  - with `ns_steps` > 0 the Adam direction `m / sqrt(v)` is replaced by its Newton-Schulz orthogonalization,
    applied independently per parameter tensor (block-wise).
  """
  return LAMB(params, lr, b1, b2, eps, 0.0, adam=True, device=device, fused=fused,
              ns_steps=ns_steps, ns_coefficients=ns_coefficients)

class LAMB(Optimizer):
  """
  LAMB optimizer with optional weight decay.

  - Paper: https://arxiv.org/abs/1904.00962
  """
  def __init__(self, params: list[Tensor], lr=0.001, b1=0.9, b2=0.999, eps=1e-6, weight_decay=0.0, adam=False,
               device=None, fused=FUSE_OPTIM, ns_steps:int=0, ns_coefficients:tuple[float, ...]|None=None):
    if weight_decay < 0: raise ValueError(f"Invalid weight_decay value: {weight_decay}")
    super().__init__(params, lr, device, fused)
    self.b1, self.b2, self.eps, self.wd, self.adam = b1, b2, eps, weight_decay, adam
    self.ns_steps, self.ns_coefficients = ns_steps, ns_coefficients
    self.b1_t, self.b2_t = (Tensor.ones((1,), dtype=dtypes.float32, device=self.device).is_param_(False) for _ in [b1, b2])
    self.m = self._new_optim_param()
    self.v = self._new_optim_param()

  def _orthogonalize(self, x:Tensor, shape:tuple[int, ...]) -> Tensor:
    # Newton-Schulz needs at least two dims: run it block-wise on each tensor's own shape, never on the flat
    # buffer. NS transposes tall blocks internally, so restore the caller's flat/tensor shape afterwards.
    if self.ns_coefficients is None or self.ns_steps == 0: return x
    out = x.reshape(shape).newton_schulz(self.ns_steps, self.ns_coefficients)
    return out.reshape(x.shape)

  def schedule_step(self) -> list[Tensor]:
    if not TRAINING: raise RuntimeError(
            f"""TRAINING={TRAINING.value}, TRAINING must be enabled to use the optimizer.
                - help: Consider using Context(TRAINING=1) before calling Optimizer.step().""")
    if self.fused:
      # keep the flat buffers the full length; a missing grad becomes a zero block so its moments stay untouched
      grads = [t.grad for t in self.params]
      flat_grad = Tensor.cat(*[g.contiguous().flatten() if g is not None else
                               Tensor.zeros(self.pos_params[i+1]-self.pos_params[i],
                                            dtype=self.param_dtype, device=self.device)
                               for i, g in enumerate(grads)], dim=0)
      out, extra = self._step([Tensor.cat(*[t.flatten() for t in self.params], dim=0)], [flat_grad],
                              missing={i for i, g in enumerate(grads) if g is None})
      updates = [out[0][self.pos_params[i]:self.pos_params[i+1]].reshape(tt.shape)
                 for i, tt in enumerate(self.params)]
    else:
      updates, extra = self._step(self.params, [t.grad for t in self.params])
    for i, tt in enumerate(self.params): tt.assign(self._apply_update(tt, updates[i]))
    return extra+self.params+self.buffers

  def _step(self, params:list[Tensor], grads:list[Tensor], missing:set[int]|None=None) -> tuple[list[Tensor], list[Tensor]]:
    ret = []
    self.b1_t *= self.b1
    self.b2_t *= self.b2
    ns_mode = self.ns_coefficients is not None and self.ns_steps > 0
    missing = missing or set()
    # fused call passes a single flat param/grad pair; iterate block-wise over the original parameter tensors
    for i in range(len(self.params) if self.fused else len(params)):
      if self.fused:
        # fused path: slice each tensor's block out of the single flat buffers
        lo, hi = self.pos_params[i], self.pos_params[i+1]
        t, g = params[0], grads[0]
        shape, m_i, v_i, block_g = self.params[i].shape, self.m[0][lo:hi], self.v[0][lo:hi], g[lo:hi]
        if i in missing:
          # this block received no gradient: a zero block keeps its weight and moments untouched while
          # preserving the full flat length (Tensor.cat would drop an empty (0,) tensor)
          ret.append(Tensor.zeros(hi-lo, dtype=self.m[0].dtype, device=self.m[0].device))
          continue
      else:
        t, g = params[i], grads[i]
        if g is None:
          # no gradient for this parameter: moments, second moments and the weight all remain unchanged
          ret.append(Tensor.zeros(t.shape, dtype=self.m[i].dtype, device=self.m[i].device))
          continue
        shape, m_i, v_i, block_g = t.shape, self.m[i], self.v[i], g
      if block_g.device != m_i.device: block_g = block_g.contiguous().to(m_i.device)
      new_m = (self.b1 * m_i + (1.0 - self.b1) * block_g).cast(m_i.dtype)
      new_v = (self.b2 * v_i + (1.0 - self.b2) * (block_g * block_g)).cast(v_i.dtype)
      m_i.assign(new_m)
      v_i.assign(new_v)
      if ns_mode:
        # orthogonalize block-wise: each block keeps its own tensor shape, the flat buffer is never reshaped whole
        up = self._orthogonalize(new_m / (new_v.sqrt() + self.eps), shape)
      else:
        m_hat = new_m / (1.0 - self.b1_t)
        v_hat = new_v / (1.0 - self.b2_t)
        up = (m_hat / (v_hat.sqrt() + self.eps)).shard_like(t) + self.wd * t.detach()
        if not self.adam:
          r1 = t.detach().square().sum().sqrt()
          r2 = up.square().sum().sqrt()
          r:Tensor|float = Tensor.where(r1 > 0, Tensor.where(r2 > 0, r1 / r2, 1.0), 1.0)
          up = r * up
      up = up.reshape(m_i.shape) if not self.fused else up.reshape(-1)
      ret.append((self.lr * up).cast(t.dtype))
    if self.fused: ret = [Tensor.cat(*ret, dim=0)]
    return ret, [self.b1_t, self.b2_t] + self.m + self.v
