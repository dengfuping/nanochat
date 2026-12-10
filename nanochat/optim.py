"""
A nice and efficient mixed AdamW/Muon Combined Optimizer.
Usually the embeddings and scalars go into AdamW, and the matrix parameters go into Muon.
The same class handles both single GPU and distributed training: when there is no
multi-rank process group, the communication ops are simply skipped and every rank
(i.e. the only rank) owns all of the parameters.

Adapted from: https://github.com/KellerJordan/modded-nanogpt
Further contributions from @karpathy and @chrisjmccormick.
"""

import os

import torch
import torch.distributed as dist
from torch import Tensor
from nanochat.common import COMPUTE_DTYPE

# Element budget for one call into the fused optimizer kernels. Both kernels allocate
# fp32 temporaries sized by their input, and torch.compile keeps a workspace for the
# whole graph, so feeding a huge stack (e.g. every MLP matrix of a deep model at once)
# can momentarily cost several GB. Splitting along the leading "which param" dim is
# exact: every element's update is independent of the other params in the stack.
# 16M elements => at most ~64MiB per fp32 temporary, which keeps the peak of the
# optimizer step well under a GB even for the widest MLP of a d40 model.
FUSED_STEP_CHUNK_ELEMS = 16 * 1024 * 1024

# Storage for Muon's first-moment buffer. It is a smoothed gradient, so bf16 adds an error
# well below the noise the gradients already carry from the fp8 matmuls, and it halves one
# of the largest single allocations of a deep model: 4.2GB per rank at depth 42 on 2 GPUs
# (8.5GB unsharded). Measured at d24 over 60 steps, the loss tracks an fp32-momentum run to
# 2e-4. fp16 is not usable here: its exponent range underflows a running average.
# Override with NANOCHAT_MOMENTUM_DTYPE=float32 to A/B it.
_MOMENTUM_DTYPE_MAP = {"bfloat16": torch.bfloat16, "float32": torch.float32}
MOMENTUM_DTYPE = _MOMENTUM_DTYPE_MAP[os.environ["NANOCHAT_MOMENTUM_DTYPE"]] if "NANOCHAT_MOMENTUM_DTYPE" in os.environ else (torch.bfloat16 if COMPUTE_DTYPE == torch.bfloat16 else torch.float32)

# -----------------------------------------------------------------------------
"""
Good old AdamW optimizer, fused kernel.
https://arxiv.org/abs/1711.05101
"""

@torch.compile(dynamic=False, fullgraph=True)
def adamw_step_fused(
    p: Tensor,              # (32768, 768) - parameter tensor
    grad: Tensor,           # (32768, 768) - gradient, same shape as p
    exp_avg: Tensor,        # (32768, 768) - first moment, same shape as p
    exp_avg_sq: Tensor,     # (32768, 768) - second moment, same shape as p
    step_t: Tensor,         # () - 0-D CPU tensor, step count
    lr_t: Tensor,           # () - 0-D CPU tensor, learning rate
    beta1_t: Tensor,        # () - 0-D CPU tensor, beta1
    beta2_t: Tensor,        # () - 0-D CPU tensor, beta2
    eps_t: Tensor,          # () - 0-D CPU tensor, epsilon
    wd_t: Tensor,           # () - 0-D CPU tensor, weight decay
) -> None:
    """
    Fused AdamW step: weight_decay -> momentum_update -> bias_correction -> param_update
    All in one compiled graph to eliminate Python overhead between ops.
    The 0-D CPU tensors avoid recompilation when hyperparameter values change.
    """
    # Some params (wte, value_embeds) are stored in bf16, so do the math in fp32 and
    # cast back at the end. MPS errors on mixed-dtype ops (CUDA promotes them), and
    # scalar arithmetic like 1 - beta2 loses all precision in bf16. compile fuses the casts.
    p32 = p.float()
    exp_avg32 = exp_avg.float()
    exp_avg_sq32 = exp_avg_sq.float()
    grad32 = grad.float()
    # Weight decay (decoupled, applied before the update)
    p32.mul_(1 - lr_t * wd_t)
    # Update running averages (lerp_ is cleaner and fuses well)
    exp_avg32.lerp_(grad32, 1 - beta1_t)
    exp_avg_sq32.lerp_(grad32.square(), 1 - beta2_t)
    # Bias corrections
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    # Compute update and apply
    denom = (exp_avg_sq32 / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    p32.add_(exp_avg32 / denom, alpha=-step_size)
    # Write back (no-ops in the common case where everything is already fp32)
    p.copy_(p32)
    exp_avg.copy_(exp_avg32)
    exp_avg_sq.copy_(exp_avg_sq32)

# -----------------------------------------------------------------------------
"""
Muon optimizer adapted and simplified from modded-nanogpt.
https://github.com/KellerJordan/modded-nanogpt

Background:
Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
zero even beyond the point where the iteration no longer converges all the way to one everywhere
on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
performance at all relative to UV^T, where USV^T = G is the SVD.

Here, an alternative to Newton-Schulz iteration with potentially better convergence properties:
Polar Express Sign Method for orthogonalization.
https://arxiv.org/pdf/2505.16932
by Noah Amsel, David Persson, Christopher Musco, Robert M. Gower.

NorMuon variance reduction: per-neuron/column adaptive learning rate that normalizes
update scales after orthogonalization (Muon's output has non-uniform scales across neurons).
https://arxiv.org/pdf/2510.05491

Two more (very) slight and optional improvements:
1) MuonEq row equilibration: rescale each row to the mean row norm so the spectrum
entering orthogonalization is better conditioned (https://arxiv.org/abs/2603.28254)
2) Muon+ renormalization: snap the Frobenius norm to sqrt(min(m, n)), the norm of an exactly
semi-orthogonal matrix, correcting for under-convergence of the polar iteration (https://arxiv.org/abs/2602.21545)

Some of the changes in nanochat implementation:
- Uses a simpler, more general approach to parameter grouping and stacking
- Uses a single fused kernel for the momentum -> polar_express -> variance_reduction -> update step
- Makes no assumptions about model architecture (e.g. that attention weights are fused into QKVO format)
"""

# Coefficients for Polar Express (computed for num_iters=5, safety_factor=2e-2, cushion=2)
# From https://arxiv.org/pdf/2505.16932
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


@torch.compile(dynamic=False, fullgraph=True)
def muon_step_fused(
    stacked_grads: Tensor,          # (12, 768, 3072) - stacked gradients
    stacked_params: Tensor,         # (12, 768, 3072) - stacked parameters
    momentum_buffer: Tensor,        # (12, 768, 3072) - first moment buffer
    second_momentum_buffer: Tensor, # (12, 768, 1) or (12, 1, 3072) - factored second moment
    momentum_t: Tensor,             # () - 0-D CPU tensor, momentum coefficient
    lr_t: Tensor,                   # () - 0-D CPU tensor, learning rate
    wd_t: Tensor,                   # () - 0-D CPU tensor, weight decay
    beta2_t: Tensor,                # () - 0-D CPU tensor, beta2 for second moment
    ns_steps: int,                  # 5 - number of Newton-Schulz/Polar Express iterations
    red_dim: int,                   # -1 or -2 - reduction dimension for variance
) -> None:
    """
    Fused Muon step: momentum -> polar_express -> variance_reduction -> cautious_update
    All in one compiled graph to eliminate Python overhead between ops.
    Some of the constants are 0-D CPU tensors to avoid recompilation when values change.
    """

    # Nesterov momentum. The buffer may be stored narrower than the gradients
    # (MOMENTUM_DTYPE), so lerp in the buffer's precision and narrow the decay from fp32
    # instead of computing 1 - 0.95 in bf16. Dtypes are trace-time constants, so this does
    # not cost a recompile, and .to() returns the tensor itself when the dtypes match.
    momentum = momentum_t.to(stacked_grads.dtype)
    mb_dtype = momentum_buffer.dtype
    momentum_buffer.lerp_(stacked_grads.to(mb_dtype), (1 - momentum_t).to(mb_dtype))
    g = stacked_grads.lerp_(momentum_buffer.to(stacked_grads.dtype), momentum)

    # Cast to bf16 for speed when available; skip cast otherwise (fp16 is unstable here due to limited exponent range)
    X = g.bfloat16() if COMPUTE_DTYPE == torch.bfloat16 else g

    # MuonEq row equilibration: rescale each row to the mean row norm so the spectrum entering orthogonalization is better conditioned
    target = X.float().norm(dim=(-2, -1), keepdim=True) / (X.size(-2) ** 0.5)
    row_norm = X.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
    X = X * (target / row_norm).to(X.dtype)

    # Polar Express orthogonalization: replace each update with the nearest orthogonal matrix
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    if g.size(-2) > g.size(-1): # Tall matrix
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else: # Wide matrix (original math)
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    # Cast back to the param dtype (MPS errors on the mixed-dtype ops below when X is bf16)
    g = X.to(stacked_params.dtype)

    # Muon+ renormalization: snap Frobenius norm to sqrt(min(m, n))
    target_norm = min(g.size(-2), g.size(-1)) ** 0.5
    current_norm = g.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    g = g * (target_norm / current_norm).to(g.dtype)

    # Variance reduction
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)

    # Cautious weight decay + parameter update
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)

# -----------------------------------------------------------------------------

class MuonAdamW(torch.optim.Optimizer):
    """
    Combined optimizer: Muon for 2D matrix params, AdamW for others.

    AdamW - Fused AdamW optimizer step.

    Muon - MomentUm Orthogonalized by Newton-schulz
    https://kellerjordan.github.io/posts/muon/

    Muon internally runs standard SGD-momentum, and then performs an orthogonalization post-
    processing step, in which each 2D parameter's update is replaced with the nearest orthogonal
    matrix. To efficiently orthogonalize each update, we use a Newton-Schulz iteration, which has
    the advantage that it can be stably run in bfloat16 on the GPU.

    Some warnings:
    - The Muon optimizer should not be used for the embedding layer, the final fully connected layer,
    or any {0,1}-D parameters; those should all be optimized by a standard method (e.g., AdamW).
    - To use it with 4D convolutional filters, it works well to just flatten their last 3 dimensions.

    The same class covers single GPU and distributed training. In the distributed setting
    (a multi-rank process group is initialized), gradients are synchronized here in the
    optimizer (nanochat does not use DDP) and optimizer states are sharded across ranks
    (ZeRO-2 style). On a single rank, all communication is skipped and the rank owns all
    parameters, so the sharded code paths degenerate to plain full-tensor updates.

    Design Goals:
    - Overlap communication with computation (async ops)
    - Minimize memory by sharding optimizer states across ranks (ZeRO-2 style)
    - Batch small tensors into single comm ops where possible

    Communication Pattern (3-phase async):
    We use a 3-phase structure to maximize overlap between communication and compute:

        Phase 1: Launch all async reduce ops
            - Kick off all reduce_scatter/all_reduce operations
            - Don't wait - let them run in background while we continue

        Phase 2: Wait for reduces, compute updates, launch gathers
            - For each group: wait for its reduce, compute the update, launch gather
            - By processing groups in order, earlier gathers run while later computes happen

        Phase 3: Wait for gathers, copy back
            - Wait for all gathers to complete
            - Copy updated params back to original tensors (Muon only)

    AdamW Communication (ZeRO-2 style):
    - Small params (<1024 elements): all_reduce gradients, update full param on each rank.
      Optimizer state is replicated but these params are tiny (scalars, biases).
    - Large params: reduce_scatter gradients so each rank gets 1/N of the grad, update
      only that slice, then all_gather the updated slices. Optimizer state (exp_avg,
      exp_avg_sq) is sharded - each rank only stores state for its slice.
      Requires param.shape[0] divisible by world_size.

    Muon Communication (stacked + chunked):
    - All params in a Muon group must have the same shape (caller's responsibility).
    - Stack all K params into a single (K, *shape) tensor for efficient comm.
    - Divide K params across N ranks: each rank "owns" ceil(K/N) params.
    - reduce_scatter the stacked grads so each rank gets its chunk.
    - Each rank computes Muon update only for params it owns.
    - all_gather the updated params back to all ranks.
    - Optimizer state (momentum_buffer, second_momentum_buffer) is sharded by chunk.
    - Padding: if K doesn't divide evenly, we zero-pad to (ceil(K/N) * N) for comm,
      then ignore the padding when copying back.

    Buffer Reuse:
    - For Muon, we allocate stacked_grads for reduce_scatter input, then reuse the
      same buffer as the output for all_gather (stacked_params). This saves memory
      since we don't need both buffers simultaneously.

    Momentum Storage:
    - The Muon first moment is kept in MOMENTUM_DTYPE (bf16 on bf16 hardware) because it
      is a smoothed gradient: the narrowing sits below the noise of the fp8 matmuls that
      produced it, and it halves the largest optimizer-state allocation of a deep model.
    - With momentum_offload=True it instead lives in pinned host memory and is streamed
      through a small staging buffer each step, freeing the whole buffer (2.1GB per rank
      at depth 42) for ~0.5% step time.
    - Measured on d42 with fp8 + activation checkpointing, 2x L20 (44.4GiB usable per card):
      fp32 momentum in VRAM OOMs; bf16 in VRAM still OOMs while the compiled backward
      recomputes (a couple of GiB short); bf16 + offload completes with a 41.2GiB peak.
      Without torch.compile both bf16 variants fit easily (34.2GiB / 32.3GiB peak), so what
      d42 is really up against is inductor's backward workspace, not the optimizer itself.
    - The buffer is normalized back to this layout on the first step after a resume,
      because Optimizer.load_state_dict() re-casts state to the parameter's dtype/device.

    Arguments:
        param_groups: List of dicts, each containing:
            - 'params': List of parameters
            - 'kind': 'adamw' or 'muon'
            - For AdamW groups: 'lr', 'betas', 'eps', 'weight_decay'
            - For Muon groups: 'lr', 'momentum', 'ns_steps', 'beta2', 'weight_decay'

        momentum_offload: keep the Muon momentum buffer in pinned host memory instead of
            VRAM, streaming it through a small staging buffer every step. This trades PCIe
            bandwidth (one round trip of the buffer per step, ~0.5% of a d42 step) for its
            VRAM footprint, which is the difference between fitting and OOM on a 46GB card.
    """
    def __init__(self, param_groups: list[dict], *, momentum_offload: bool = False):
        super().__init__(param_groups, defaults={})
        self.momentum_offload = momentum_offload
        # 0-D CPU tensors to avoid torch.compile recompilation when values change
        self._adamw_step_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta1_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_eps_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_momentum_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        # Scratch buffers for Muon communication, keyed by (slot, dtype, device) and
        # grown on demand. They are allocated for the largest shape group once and then
        # reused by every group and every step. This matters for deep models: allocating
        # fresh per group per step churns the caching allocator, and the async NCCL work
        # keeps the tensors it was handed alive, so several GB per shape group pile up
        # over the first steps and never come back (measured ~16GB for depth 32 on 2 GPUs).
        self._muon_scratch_buffers: dict[tuple, Tensor] = {}

    def _muon_scratch(self, slot: str, numel: int, dtype: torch.dtype, device: torch.device) -> Tensor:
        """Return a flat persistent buffer of at least `numel` elements for `slot`."""
        key = (slot, dtype, device)
        buf = self._muon_scratch_buffers.get(key)
        if buf is None or buf.numel() < numel:
            buf = torch.empty(numel, dtype=dtype, device=device)
            self._muon_scratch_buffers[key] = buf
        return buf[:numel]

    def _momentum_device(self, device: torch.device) -> torch.device:
        """Where the Muon momentum buffer lives: the compute device, or pinned host memory."""
        return torch.device("cpu") if self.momentum_offload else device

    def _muon_state(self, group: dict, shape: torch.Size, chunk_size: int, device: torch.device) -> dict:
        """Get or create the Muon moments for a shape group, in this run's storage layout."""
        state = self.state[group['params'][0]]
        if "momentum_buffer" not in state:
            momentum_device = self._momentum_device(device)
            state["momentum_buffer"] = torch.zeros(
                chunk_size, *shape, dtype=MOMENTUM_DTYPE, device=momentum_device,
                pin_memory=momentum_device.type == "cpu",
            )
        elif state["momentum_buffer"].dtype != MOMENTUM_DTYPE or state["momentum_buffer"].device.type != self._momentum_device(device).type:
            # load_state_dict() casts floating-point state to the parameter's dtype and
            # device, so a resumed run arrives with fp32/CUDA momentum no matter how this
            # run stores it. Normalize once, here, or a resume silently loses both the
            # halved footprint and the offload (and can OOM on the very next step).
            momentum = state["momentum_buffer"].to(device=self._momentum_device(device), dtype=MOMENTUM_DTYPE)
            state["momentum_buffer"] = momentum.pin_memory() if self.momentum_offload else momentum
        if "second_momentum_buffer" not in state:
            state_shape = (chunk_size, shape[-2], 1) if shape[-2] >= shape[-1] else (chunk_size, 1, shape[-1])
            # The second moment is a tiny (per-row/col) tensor, so keep it in the parameter
            # dtype: narrowing it would buy no memory and cost precision in the rsqrt.
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=group['params'][0].dtype, device=device)
        return state


    def _reduce_adamw(self, group: dict, world_size: int) -> dict:
        """Launch async reduce ops for AdamW group. Returns info dict with per-param infos."""
        param_infos = {}
        for p in group['params']:
            grad = p.grad
            if world_size == 1:
                # Single rank: no communication, update the full param in place
                param_infos[p] = dict(future=None, grad_slice=grad, is_small=True)
            elif p.numel() < 1024:
                # Small params: all_reduce (no scatter/gather needed)
                future = dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                param_infos[p] = dict(future=future, grad_slice=grad, is_small=True)
            else:
                # Large params: reduce_scatter
                assert grad.shape[0] % world_size == 0, f"AdamW reduce_scatter requires shape[0] ({grad.shape[0]}) divisible by world_size ({world_size})"
                rank_size = grad.shape[0] // world_size
                grad_slice = torch.empty_like(grad[:rank_size])
                future = dist.reduce_scatter_tensor(grad_slice, grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                param_infos[p] = dict(future=future, grad_slice=grad_slice, is_small=False)
        return dict(param_infos=param_infos)

    def _reduce_muon(self, group: dict, world_size: int) -> dict:
        """Launch async reduce op for Muon group. Returns info dict."""
        params = group['params']
        if world_size == 1:
            # Single rank: this rank owns all params, the stacked grads are the "chunk".
            # Copy into the persistent buffer one param at a time and drop each gradient
            # as we go, so the live footprint stays at one stack instead of stack + grads.
            p = params[0]
            shape, device, dtype = p.shape, p.device, p.dtype
            grad_chunk = self._muon_scratch(
                "chunk", len(params) * shape.numel(), dtype, device
            ).view(len(params), *shape)
            for dst, p in zip(grad_chunk, params):
                dst.copy_(p.grad)
                p.grad = None
            return dict(future=None, grad_chunk=grad_chunk, stacked_grads=None, chunk_size=len(params))
        chunk_size = (len(params) + world_size - 1) // world_size
        padded_num_params = chunk_size * world_size
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype
        per_param = shape.numel()

        # Stack grads into the persistent buffer directly. torch.stack would materialize a
        # second full-size copy of every gradient first, which is a multi-GB spike for
        # deep models (one shape group can be several GB on its own).
        stacked_grads = self._muon_scratch(
            "stacked", padded_num_params * per_param, dtype, device
        ).view(padded_num_params, *shape)
        # Drop each gradient right after it has been copied: the total live memory stays
        # at one stack (copied rows + remaining grads) instead of two.
        for dst, p in zip(stacked_grads, params):
            dst.copy_(p.grad)
            p.grad = None
        if len(params) < padded_num_params:
            stacked_grads[len(params):].zero_()

        # Reduce_scatter to get this rank's chunk
        grad_chunk = self._muon_scratch(
            "chunk", chunk_size * per_param, dtype, device
        ).view(chunk_size, *shape)
        future = dist.reduce_scatter_tensor(grad_chunk, stacked_grads, op=dist.ReduceOp.AVG, async_op=True).get_future()

        return dict(future=future, grad_chunk=grad_chunk, stacked_grads=stacked_grads, chunk_size=chunk_size)

    def _compute_adamw(self, group: dict, info: dict, gather_list: list, rank: int, world_size: int) -> None:
        """Wait for reduce, compute AdamW updates, launch gathers for large params."""
        param_infos = info['param_infos']
        for p in group['params']:
            pinfo = param_infos[p]
            if pinfo['future'] is not None:
                pinfo['future'].wait()
                if not pinfo['is_small']:
                    # The reduce_scatter produced the chunk we update below, so the
                    # full-size gradient is dead now. Dropping it frees several GB
                    # before the Muon groups (most of the parameters) run.
                    p.grad = None
            grad_slice = pinfo['grad_slice']
            state = self.state[p]

            # For small params, operate on full param; for large, operate on slice
            if pinfo['is_small']:
                p_slice = p
            else:
                rank_size = p.shape[0] // world_size
                p_slice = p[rank * rank_size:(rank + 1) * rank_size]

            # State init
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p_slice)
                state['exp_avg_sq'] = torch.zeros_like(p_slice)
            state['step'] += 1

            # Fill 0-D tensors and run fused kernel
            self._adamw_step_t.fill_(state['step'])
            self._adamw_lr_t.fill_(group['lr'])
            self._adamw_beta1_t.fill_(group['betas'][0])
            self._adamw_beta2_t.fill_(group['betas'][1])
            self._adamw_eps_t.fill_(group['eps'])
            self._adamw_wd_t.fill_(group['weight_decay'])
            adamw_step_fused(
                p_slice, grad_slice, state['exp_avg'], state['exp_avg_sq'],
                self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t,
            )

            # Large params need all_gather
            if not pinfo['is_small']:
                future = dist.all_gather_into_tensor(p, p_slice, async_op=True).get_future()
                gather_list.append(dict(future=future, params=None))

    def _compute_muon(self, group: dict, info: dict, gather_list: list, rank: int) -> None:
        """Wait for reduce, compute Muon updates, launch gather."""
        if info['future'] is not None:
            info['future'].wait()
        params = group['params']
        chunk_size = info['chunk_size']
        grad_chunk = info['grad_chunk']
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype

        # How many params does this rank own?
        start_idx = rank * chunk_size
        num_owned = min(chunk_size, max(0, len(params) - start_idx))

        # Get or create group-level state
        state = self._muon_state(group, shape, chunk_size, device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2

        if info['stacked_grads'] is None:
            # Single rank: this rank owns every param. Stack them, update in place, and
            # map the result straight back onto the params in _finish_gathers.
            stacked_params = torch.stack(params[:num_owned]) if num_owned > 0 else None
            if num_owned > 0:
                self._muon_step(group, grad_chunk, stacked_params, state, num_owned, red_dim, shape)
            gather_list.append(dict(future=None, stacked_params=stacked_params, params=params))
            return

        # Distributed: build the all-gather input from our owned params and update that
        # buffer in place. Both this buffer and the gather output are persistent scratch,
        # so a step does not allocate (and, worse, keep) fresh multi-GB tensors per group.
        updated_params = self._muon_scratch(
            "updated", chunk_size * shape.numel(), dtype, device
        ).view(chunk_size, *shape)
        if num_owned > 0:
            for dst, src in zip(updated_params, params[start_idx:start_idx + num_owned]):
                dst.copy_(src)
            self._muon_step(group, grad_chunk, updated_params[:num_owned], state, num_owned, red_dim, shape)
        if num_owned < chunk_size:
            updated_params[num_owned:].zero_()

        # Reuse stacked_grads buffer for all_gather output
        stacked_params = info["stacked_grads"]
        future = dist.all_gather_into_tensor(stacked_params, updated_params, async_op=True).get_future()
        gather_list.append(dict(future=future, stacked_params=stacked_params, params=params))

    def _muon_step(self, group: dict, grad_chunk: Tensor, stacked_params: Tensor, state: dict, num_owned: int, red_dim: int, shape: torch.Size) -> None:
        """Fill the 0-D hyperparameter tensors and run the fused Muon update in place."""
        self._muon_momentum_t.fill_(group["momentum"])
        self._muon_beta2_t.fill_(group["beta2"])
        self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1])**0.5)
        self._muon_wd_t.fill_(group["weight_decay"])
        # Process the owned params in batches so the fused kernel's fp32/bf16 workspace
        # stays bounded. Params in a stack are independent, so the result is identical.
        per_param = max(1, shape.numel())
        params_per_call = max(1, FUSED_STEP_CHUNK_ELEMS // per_param)
        momentum_buffer = state["momentum_buffer"]
        offload = momentum_buffer.device.type == "cpu"
        for start in range(0, num_owned, params_per_call):
            end = min(start + params_per_call, num_owned)
            if offload:
                # Stream just this batch of momentum through a GPU staging buffer instead of
                # keeping the whole buffer resident. Both copies are async and land on the
                # compute stream, so the kernel is ordered after the H2D load and the next
                # batch's H2D is ordered after this batch's D2H store; no explicit sync.
                staging = self._muon_scratch(
                    "momentum", (end - start) * per_param, momentum_buffer.dtype, grad_chunk.device
                ).view(end - start, *shape)
                staging.copy_(momentum_buffer[start:end], non_blocking=True)
                batch_momentum = staging
            else:
                batch_momentum = momentum_buffer[start:end]
            muon_step_fused(
                grad_chunk[start:end], stacked_params[start:end],
                batch_momentum, state["second_momentum_buffer"][start:end],
                self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t, self._muon_beta2_t,
                group["ns_steps"], red_dim,
            )
            if offload:
                momentum_buffer[start:end].copy_(staging, non_blocking=True)

    def _finish_gathers(self, gather_list: list) -> None:
        """Wait for all gathers and copy Muon params back."""
        for info in gather_list:
            if info["future"] is not None:
                info["future"].wait()
            if info["params"] is not None:
                # Muon: copy from stacked buffer back to individual params
                torch._foreach_copy_(info["params"], list(info["stacked_params"][:len(info["params"])].unbind(0)))

    @torch.no_grad()
    def step(self):
        # On a single rank (no multi-rank process group), all communication is skipped
        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            rank = 0
            world_size = 1

        # Phase 1: launch async reduces for the AdamW groups. Their update only works on a
        # small slice of each grad, so keeping them in flight costs little memory.
        # Muon groups are deferred to Phase 2 because each one needs a full-size stacked
        # grad buffer; allocating those for every shape group at once costs
        # (number of groups) * (matrix params) bytes, which is many GB for d32/d40 and
        # does not fit on a 48GB GPU.
        reduce_infos: list[dict | None] = []
        for group in self.param_groups:
            if group['kind'] == 'adamw':
                reduce_infos.append(self._reduce_adamw(group, world_size))
            elif group['kind'] == 'muon':
                reduce_infos.append(None)
            else:
                raise ValueError(f"Unknown optimizer kind: {group['kind']}")

        # Phase 2: compute AdamW updates (their async gathers overlap the Muon work), then
        # run each Muon group's reduce -> update -> gather -> copy-back in sequence so only
        # one group's stacked buffers are resident at a time.
        gather_list: list[dict] = []
        for group, info in zip(self.param_groups, reduce_infos):
            if group['kind'] == 'adamw':
                self._compute_adamw(group, info, gather_list, rank, world_size)
            else:
                info = self._reduce_muon(group, world_size)
                muon_gather: list[dict] = []
                self._compute_muon(group, info, muon_gather, rank)
                self._finish_gathers(muon_gather)
                del info, muon_gather

        # Phase 3: wait for the AdamW gathers, copy back
        self._finish_gathers(gather_list)
