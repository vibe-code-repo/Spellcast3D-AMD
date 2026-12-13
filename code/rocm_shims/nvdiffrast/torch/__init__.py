# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
"""Pure-PyTorch stand-in for nvdiffrast.torch (there is no nvdiffrast for ROCm).

Covers what utils3d and the tools here call:
- rasterize: a z-buffer rasterizer via scatter_reduce, output as nvdiffrast's
  (u, v, z/w, triangle_id + 1), row 0 = bottom (y = -1), pixel centres at +0.5.
  Barycentric u/v perspective-correct, attribute = u*a0 + v*a1 + (1-u-v)*a2.
- interpolate: differentiable with respect to the attributes.
- texture: bilinear via grid_sample (mip levels / derivatives are ignored).
- antialias: identity (no edge antialiasing).
Image-space derivatives (rast_db, *_da) are zeros.
"""
import torch
import torch.nn.functional as F

__version__ = "0.0-torch-shim"

# maximum number of (triangle, pixel) candidates per block
_CHUNK = 1 << 23


class RasterizeCudaContext:
    def __init__(self, device=None, **kwargs):
        self.device = device


RasterizeGLContext = RasterizeCudaContext


def _rasterize_one(pos, tri, H, W):
    dev = pos.device
    w = pos[:, 3]
    ok_v = w > 1e-8
    ws = torch.where(ok_v, w, torch.ones_like(w))
    ndc = pos[:, :3] / ws[:, None]
    px = (ndc[:, 0] * 0.5 + 0.5) * W - 0.5
    py = (ndc[:, 1] * 0.5 + 0.5) * H - 0.5
    pz = ndc[:, 2]

    t = tri.long()
    keep = ok_v[t].all(1)
    X, Y, Z = px[t], py[t], pz[t]  # [F, 3]
    keep &= (Z > -1).any(1) & (Z < 1).any(1)
    x0 = X.min(1).values.ceil().clamp(0, W - 1)
    x1 = X.max(1).values.floor().clamp(-1, W - 1)
    y0 = Y.min(1).values.ceil().clamp(0, H - 1)
    y1 = Y.max(1).values.floor().clamp(-1, H - 1)
    bw = (x1 - x0 + 1).clamp(min=0)
    bh = (y1 - y0 + 1).clamp(min=0)
    keep &= (bw > 0) & (bh > 0)
    fid = keep.nonzero(as_tuple=True)[0]

    INF = torch.iinfo(torch.int64).max
    zbuf = torch.full((H * W,), INF, dtype=torch.int64, device=dev)
    if fid.numel() > 0:
        n = (bw[fid] * bh[fid]).long()
        csum = n.cumsum(0)
        start = 0
        while start < fid.numel():
            base = csum[start - 1] if start > 0 else torch.zeros((), dtype=torch.long, device=dev)
            end = int(torch.searchsorted(csum, base + _CHUNK, right=True).item())
            end = max(end, start + 1)
            f = fid[start:end]
            cnt = n[start:end]
            rep = torch.repeat_interleave(torch.arange(f.numel(), device=dev), cnt)
            off = torch.arange(rep.numel(), device=dev) - (cnt.cumsum(0) - cnt)[rep]
            ff = f[rep]
            bwr = bw[ff].long()
            qx = x0[ff] + (off % bwr).float()
            qy = y0[ff] + (off // bwr).float()
            ax, ay = X[ff, 0], Y[ff, 0]
            bx, by = X[ff, 1], Y[ff, 1]
            cx, cy = X[ff, 2], Y[ff, 2]
            area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            l0 = ((bx - qx) * (cy - qy) - (by - qy) * (cx - qx)) / area
            l1 = ((cx - qx) * (ay - qy) - (cy - qy) * (ax - qx)) / area
            l2 = 1 - l0 - l1
            ins = (area.abs() > 1e-12) & (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
            z = l0 * Z[ff, 0] + l1 * Z[ff, 1] + l2 * Z[ff, 2]
            ins &= (z >= -1) & (z <= 1)
            if bool(ins.any()):
                pix = (qy[ins].long() * W + qx[ins].long())
                dq = ((z[ins] + 1) * 0.5 * (2 ** 30)).long()
                key = (dq << 32) | ff[ins]
                zbuf.scatter_reduce_(0, pix, key, reduce="amin")
            start = end

    hit = zbuf != INF
    out = torch.zeros(H * W, 4, device=dev, dtype=torch.float32)
    if bool(hit.any()):
        pi = hit.nonzero(as_tuple=True)[0]
        f = (zbuf[pi] & 0xFFFFFFFF)
        qx = (pi % W).float()
        qy = (pi // W).float()
        ax, ay = X[f, 0], Y[f, 0]
        bx, by = X[f, 1], Y[f, 1]
        cx, cy = X[f, 2], Y[f, 2]
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        l0 = ((bx - qx) * (cy - qy) - (by - qy) * (cx - qx)) / area
        l1 = ((cx - qx) * (ay - qy) - (cy - qy) * (ax - qx)) / area
        l2 = 1 - l0 - l1
        z = l0 * Z[f, 0] + l1 * Z[f, 1] + l2 * Z[f, 2]
        wv = ws[t[f]]  # [P, 3]
        b0, b1, b2 = l0 / wv[:, 0], l1 / wv[:, 1], l2 / wv[:, 2]
        s = b0 + b1 + b2
        out[pi, 0] = b0 / s
        out[pi, 1] = b1 / s
        out[pi, 2] = z
        out[pi, 3] = (f + 1).float()
    return out.view(H, W, 4)


@torch.no_grad()
def rasterize(glctx, pos, tri, resolution, ranges=None, grad_db=True):
    H, W = int(resolution[0]), int(resolution[1])
    pos = pos.float()
    if pos.dim() == 2:
        pos = pos[None]
    rast = torch.stack([_rasterize_one(p, tri, H, W) for p in pos])
    return rast, torch.zeros_like(rast)


def interpolate(attr, rast, tri, rast_db=None, diff_attrs=None):
    B, H, W, _ = rast.shape
    if attr.dim() == 2:
        attr = attr[None]
    tid = rast[..., 3].long()
    hit = tid > 0
    t = tri.long()[(tid - 1).clamp(min=0)]  # [B, H, W, 3]
    u, v = rast[..., 0:1], rast[..., 1:2]
    a = attr if attr.shape[0] == B else attr.expand(B, -1, -1)
    bidx = torch.arange(B, device=rast.device)[:, None, None]
    a0, a1, a2 = a[bidx, t[..., 0]], a[bidx, t[..., 1]], a[bidx, t[..., 2]]
    out = u * a0 + v * a1 + (1 - u - v) * a2
    out = out * hit[..., None].to(out.dtype)
    da = None
    if diff_attrs is not None:
        nd = attr.shape[-1] if diff_attrs == "all" else len(diff_attrs)
        da = torch.zeros(B, H, W, 2 * nd, device=rast.device, dtype=out.dtype)
    return out, da


def antialias(color, rast, pos, tri, topology_hash=None, pos_gradient_boost=1.0):
    return color


def texture(tex, uv, uv_da=None, mip_level_bias=None, mip=None, filter_mode="auto", boundary_mode="wrap", max_mip_level=None):
    if not torch.is_tensor(tex):  # utils3d calls texture(ctx, uv, uv_da)
        raise RuntimeError("nvdiffrast stand-in: texture() with a context argument is not supported")
    B = uv.shape[0]
    t = tex if tex.shape[0] == B else tex.expand(B, -1, -1, -1)
    grid = uv * 2 - 1
    if boundary_mode == "wrap":
        grid = torch.remainder(grid + 1, 2) - 1
    out = F.grid_sample(t.permute(0, 3, 1, 2), grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out.permute(0, 2, 3, 1)
