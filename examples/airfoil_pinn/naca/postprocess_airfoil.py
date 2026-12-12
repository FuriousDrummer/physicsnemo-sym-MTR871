"""Post-traitement : Cp, Cf, Cl, Cd, Cm a partir des fichiers ecrits par l'exemple.

Ne modifie pas le modele : lit seulement les fichiers boundary_<i>.npz (points sur le profil)
et far_field_<i>.npz (pour la pression amont), ecrits par les inferencers de airfoil.py.
A lancer depuis examples/airfoil_pinn/naca apres l'entrainement, avec save_filetypes: "vtk,np".
"""
import csv
import numpy as np
from naca_surface import coefficients, _camber

REYNOLDS = 50e3
OUT = "outputs/airfoil/inferencers/"

# profil entraine (memes valeurs que dans airfoil.py)
CAMBER, THICKNESS = 0.0, 0.12   # NACA 0012 ; mettre 0.04 pour la branche NACA 4412
LOC_CAMBER = 0.4
NACA = f"naca{round(CAMBER * 100)}4{round(THICKNESS * 100):02d}" if CAMBER > 0 else f"naca00{round(THICKNESS * 100):02d}"

# numero de l'inferencer -> incidence physique en degres (ordre des add_inferencer de airfoil.py)
CASES = {1: 0.0, 2: 2.0, 3: 4.0, 4: 6.0, 5: 8.0}


def load(name):
    return np.load(OUT + name + ".npz", allow_pickle=True)["arr_0"].item()


def ordered_contour(X, Y, alpha):
    """Range les points tires au hasard sur le profil en un contour ferme.

    0. On retire les points en double (meme position) : ils rendraient une normale indefinie.
    1. On revient dans le repere du profil non tourne (rotation inverse).
    2. On separe extrados et intrados de part et d'autre de la ligne de cambrure.
    3. Extrados du bord de fuite au bord d'attaque, puis intrados du bord d'attaque au bord de fuite.
    """
    _, keep = np.unique(np.round(np.c_[X, Y], 7), axis=0, return_index=True)
    keep = np.sort(keep)
    ca, sa = np.cos(alpha), np.sin(alpha)
    xl = ca * X + sa * Y
    yl = -sa * X + ca * Y
    up = np.zeros(len(X), dtype=bool)
    up[keep] = yl[keep] >= _camber(np.clip(xl[keep], 0.0, 1.0), CAMBER, LOC_CAMBER)
    ku, kl = keep[up[keep]], keep[~up[keep]]
    iu = ku[np.argsort(-xl[ku])]
    il = kl[np.argsort(xl[kl])]
    order = np.concatenate([iu, il])
    # normales sortantes calculees sur le polygone ordonne (contour parcouru dans le sens direct)
    x, y = X[order], Y[order]
    tx = np.roll(x, -1) - np.roll(x, 1)
    ty = np.roll(y, -1) - np.roll(y, 1)
    nrm = np.hypot(tx, ty)
    ok = nrm > 0
    order, x, y, tx, ty, nrm = order[ok], x[ok], y[ok], tx[ok], ty[ok], nrm[ok]
    return order, x, y, ty / nrm, -tx / nrm, xl[order], up[order]


rows = []
for i, a_deg in CASES.items():
    alpha = -np.deg2rad(a_deg)  # convention de l'exemple : alpha = -incidence
    b = load(f"boundary_{i}")
    ff = load(f"far_field_{i}")
    order, x, y, nx, ny, xc, upper = ordered_contour(b["x"].ravel(), b["y"].ravel(), alpha)
    g = {k: b[k].ravel()[order] for k in ["p", "u__x", "u__y", "v__x", "v__y"]}
    vit_paroi = np.hypot(b["u"].ravel()[order], b["v"].ravel()[order])
    print(f"  [{len(order)} points de paroi] vitesse a la paroi (doit etre ~0) : "
          f"moyenne {vit_paroi.mean():.3e}, max {vit_paroi.max():.3e}")
    p_inf = ff["p"].ravel()[ff["x"].ravel() < -2.0].mean()  # pression moyenne pres de l'entree
    r = coefficients(x, y, nx, ny, g["p"], g["u__x"], g["u__y"], g["v__x"], g["v__y"],
                     p_inf, 1.0 / REYNOLDS, alpha, xc, upper)
    name = f"{NACA}_a{int(a_deg)}"
    rows.append([name, a_deg, r["Cl"], r["Cd"], r["Cd_pression"], r["Cd_frottement"], r["Cm_c4"]])
    np.savetxt(f"cp_cf_{name}.csv", np.c_[xc, upper.astype(int), r["Cp"], r["Cf"]],
               delimiter=",", header="x_c,extrados,Cp,Cf", comments="")
    print(f"{name:12s} alpha={a_deg:4.1f} deg  Cl={r['Cl']:.4f}  Cd={r['Cd']:.5f} "
          f"(pression {r['Cd_pression']:.5f}, frottement {r['Cd_frottement']:.5f})  Cm={r['Cm_c4']:.4f}")

with open("coefficients_pinn.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["cas", "alpha_deg", "Cl", "Cd", "Cd_pression", "Cd_frottement", "Cm_c4"])
    w.writerows(rows)
