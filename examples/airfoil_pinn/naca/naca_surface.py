"""Points de surface ordonnes, identiques a la geometrie d'entrainement de airfoil_pinn.

Reprend les formules de custom_airfoil_geometry.py (cambrure NACA 4 chiffres, epaisseur
en enveloppe de cercles, coefficient -0.1036) et la convention de rotation de l'exemple.
"""
import numpy as np


def _camber(x, m, p):
    x = np.asarray(x, dtype=float)
    yc = np.zeros_like(x)
    if m == 0.0:
        return yc
    front = x < p
    yc[front] = m / p**2 * (2 * p * x[front] - x[front] ** 2)
    yc[~front] = m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x[~front] - x[~front] ** 2)
    return yc


def _thickness(x, t):
    return 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                    + 0.2843 * x**3 - 0.1036 * x**4)


def airfoil_surface(alpha, camber, thickness, loc_camber=0.4, n=400, resolution=501):
    """Renvoie x, y, nx, ny (normale sortante du profil), x/c et un masque extrados.

    alpha : valeur du parametre d'entree du reseau, en radians (alpha = -incidence physique).
    Les points vont du bord de fuite, par l'extrados, au bord d'attaque, puis par l'intrados.
    """
    # stations de la ligne de cambrure, comme naca_sdf (pas uniforme, resolution points)
    xs = np.arange(resolution) / resolution
    yc = _camber(xs, camber, loc_camber)
    yt = _thickness(xs, thickness)

    # points de depart : profil NACA classique avec repartition en cosinus
    beta = np.linspace(0.0, np.pi, n // 2 + 1)
    xq = 0.5 * (1 - np.cos(beta))
    ycq = _camber(xq, camber, loc_camber)
    ytq = _thickness(xq, thickness)
    upper = np.stack([xq[::-1], ycq[::-1] + ytq[::-1] + 1e-3], axis=1)
    lower = np.stack([xq[1:], ycq[1:] - ytq[1:] - 1e-3], axis=1)
    q = np.vstack([upper, lower])

    # projection sur la frontiere d'entrainement (meme algorithme que naca_boundary)
    d = np.hypot(q[:, None, 0] - xs[None, :], q[:, None, 1] - yc[None, :])
    i = np.argmin(d - yt[None, :], axis=1)
    vec = q - np.stack([xs[i], yc[i]], axis=1)
    nrm = vec / np.linalg.norm(vec, axis=1, keepdims=True)
    pts = np.stack([xs[i], yc[i]], axis=1) + yt[i, None] * nrm
    xc = q[:, 0].copy()

    # normales recalculees sur le polygone ordonne (contour parcouru dans le sens direct)
    tang = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    nrm = np.stack([tang[:, 1], -tang[:, 0]], axis=1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)

    # rotation de l'exemple : R(alpha) appliquee aux points et aux normales
    ca, sa = np.cos(alpha), np.sin(alpha)
    rot = np.array([[ca, -sa], [sa, ca]])
    pts = pts @ rot.T
    nrm = nrm @ rot.T
    upper_mask = np.arange(len(xc)) < len(upper)
    return pts[:, 0], pts[:, 1], nrm[:, 0], nrm[:, 1], xc, upper_mask


def coefficients(x, y, nx, ny, p, u_x, u_y, v_x, v_y, p_inf, nu, alpha, xc, upper):
    """Cp, Cf, Cl, Cd (pression + frottement), Cm au quart de corde. U = rho = c = 1."""
    # longueurs d'arc attribuees a chaque point (contour ferme)
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    seg = np.hypot(xn - x, yn - y)
    ds = 0.5 * (seg + np.roll(seg, 1))

    pr = p - p_inf
    # traction visqueuse nu*(grad u + grad u^T).n
    tx = nu * (2 * u_x * nx + (u_y + v_x) * ny)
    ty = nu * ((u_y + v_x) * nx + 2 * v_y * ny)
    fx_p, fy_p = -pr * nx, -pr * ny
    Fx_p, Fy_p = np.sum(fx_p * ds), np.sum(fy_p * ds)
    Fx_v, Fy_v = np.sum(tx * ds), np.sum(ty * ds)

    # quart de corde, tourne comme le profil
    ca, sa = np.cos(alpha), np.sin(alpha)
    xq, yq = 0.25 * ca, 0.25 * sa
    mz = np.sum(((x - xq) * (fy_p + ty) - (y - yq) * (fx_p + tx)) * ds)

    # frottement parietal signe, tangente orientee vers le bord de fuite :
    # Cf > 0 si l'ecoulement est attache, Cf < 0 dans une zone decollee
    sgn = np.where(upper, 1.0, -1.0)
    tgx, tgy = sgn * ny, -sgn * nx
    cf = 2 * (tx * tgx + ty * tgy)
    return {
        "x_c": xc, "extrados": upper, "Cp": 2 * pr, "Cf": cf,
        "Cd_pression": 2 * Fx_p, "Cd_frottement": 2 * Fx_v, "Cd": 2 * (Fx_p + Fx_v),
        "Cl": 2 * (Fy_p + Fy_v), "Cm_c4": -2 * mz,  # positif a cabrer
    }
