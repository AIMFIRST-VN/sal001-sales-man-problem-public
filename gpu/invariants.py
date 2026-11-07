"""Local matrix invariants per city, batched on the GPU, as features for pattern recognition.

For each city, its k nearest neighbours form a patch (centred, scaled by the mean neighbour distance,
so every feature is invariant to translation, rotation and scale):
  aniso      1 - l2/l1 of the patch covariance (line -> 1, blob -> 0)
  logdens    log of the local density relative to the map's median
  cv_nn      spread of the 4 nearest-neighbour distances (lattice -> 0)
  psi4, psi6 bond-orientational order of the 4 / 6 nearest bonds (square / hexagonal lattice -> 1)
  fiedler    2nd and 3rd smallest eigenvalues of the patch's Gaussian-kernel graph Laplacian
             (near 0 -> the patch falls apart into groups: cluster edge, gap)
  curv       mean |cross| of consecutive bonds along the patch's principal axis (bends: rings)
A map is summarised by mean / 10% / 90% quantiles of each feature over its cities."""
import math
import torch

NAMES = ['aniso', 'logdens', 'cv_nn', 'psi4', 'psi6', 'fiedler2', 'fiedler3', 'curv']


def knn_idx(c, k, chunk=8192):
    out = []
    for s in range(0, c.shape[0], chunk):
        d = torch.cdist(c[s:s + chunk], c)
        out.append(d.topk(k + 1, largest=False).indices[:, 1:])   # drop the city itself
    return torch.cat(out)


@torch.no_grad()
def city_features(c, k=16):
    """c: (n, 2) tensor on the GPU -> (n, 8) features."""
    n = c.shape[0]
    k = min(k, n - 1)
    nb = knn_idx(c, k)
    v = c[nb] - c[:, None]                                 # (n, k, 2) bonds
    r = v.norm(dim=2).clamp_min(1e-12)
    scale = r.mean(1, keepdim=True)
    u = v / scale[..., None]                               # scale-free patch
    q = u - u.mean(1, keepdim=True)
    cov = q.transpose(1, 2) @ q / k                        # (n, 2, 2)
    ev = torch.linalg.eigvalsh(cov)                        # ascending
    aniso = 1 - ev[:, 0] / ev[:, 1].clamp_min(1e-12)
    dens = 1 / scale[:, 0]
    logdens = torch.log(dens / dens.median())
    r4 = r[:, :4]
    cv_nn = r4.std(1) / r4.mean(1)
    ang = torch.atan2(v[..., 1], v[..., 0])
    psi4 = torch.exp(1j * 4 * ang[:, :4]).mean(1).abs()
    psi6 = torch.exp(1j * 6 * ang[:, :min(6, k)]).mean(1).abs()
    pts = torch.cat([torch.zeros_like(u[:, :1]), u], 1)    # patch incl. the city, (n, k+1, 2)
    D2 = torch.cdist(pts, pts) ** 2
    W = torch.exp(-D2 / D2.mean((1, 2), keepdim=True))
    W = W - torch.diag_embed(torch.diagonal(W, dim1=1, dim2=2))
    L = torch.diag_embed(W.sum(2)) - W
    lev = torch.linalg.eigvalsh(L) / (k + 1)
    ax = torch.linalg.eigh(cov).eigenvectors[:, :, 1]     # principal axis
    o = (u @ ax[..., None])[..., 0].argsort(1)
    s = torch.gather(u, 1, o[..., None].expand(-1, -1, 2))
    b = s[:, 1:] - s[:, :-1]
    b = b / b.norm(dim=2, keepdim=True).clamp_min(1e-12)
    curv = (b[:, 1:, 0] * b[:, :-1, 1] - b[:, 1:, 1] * b[:, :-1, 0]).abs().mean(1)
    return torch.stack([aniso, logdens, cv_nn, psi4, psi6, lev[:, 1], lev[:, 2], curv], 1)


def map_features(f):
    qs = torch.quantile(f, torch.tensor([0.1, 0.9], device=f.device, dtype=f.dtype), dim=0)
    return torch.cat([f.mean(0), qs[0], qs[1]])
