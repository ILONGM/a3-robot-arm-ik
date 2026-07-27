import numpy as np
import matplotlib.pyplot as plt
from arm import Arm
from ik import ik_analytic, ik_jacobian

ARM = Arm([1.0, 0.8])
R_MAX = sum(ARM.lengths)
# rayon du trou central, valable pour n'importe quel nombre de segments :
# un segment ne peut "manquer" que ce que les autres ne compensent pas
R_MIN = max(0.0, 2 * max(ARM.lengths) - R_MAX)

etat = {
    "angles": [0.5] * ARM.n,
    "elbow_up": True,
    "cible": None,
    "clampee": False,
    "solveur": "analytique",       # ou "jacobienne"
}


def projeter_dans_workspace(x, y):
    """Ramène une cible hors d'atteinte sur le bord le plus proche de la couronne."""
    d = np.hypot(x, y)
    if d < 1e-9:
        return R_MIN, 0.0, True
    d_ok = np.clip(d, R_MIN * (1 + 1e-9), R_MAX * (1 - 1e-9))
    return x * d_ok / d, y * d_ok / d, not np.isclose(d_ok, d)


def resoudre(x, y):
    """Appelle le solveur sélectionné. Retourne les angles."""
    if etat["solveur"] == "analytique":
        return ik_analytic(ARM, [x, y], elbow_up=etat["elbow_up"])
    # warm start : on repart de la configuration courante -> convergence en
    # 2-3 itérations et continuité du mouvement (pas de saut entre solutions)
    return ik_jacobian(ARM, [x, y], angles_initiaux=etat["angles"])


def on_mouse_move(event):
    if event.inaxes is not ax:
        return
    x, y, clampee = projeter_dans_workspace(event.xdata, event.ydata)
    try:
        etat["angles"] = resoudre(x, y)
        etat["cible"] = (event.xdata, event.ydata)
        etat["clampee"] = clampee
    except ValueError:
        return                          # on garde la dernière configuration valide
    redessiner()


def on_key(event):
    if event.key == "e":
        etat["elbow_up"] = not etat["elbow_up"]
        redessiner()
    elif event.key == "s":
        if etat["solveur"] == "analytique" and ARM.n == 2:
            etat["solveur"] = "jacobienne"
        elif ARM.n == 2:
            etat["solveur"] = "analytique"
        redessiner()


def redessiner():
    ax.clear()
    ax.set_aspect("equal")
    marge = R_MAX * 1.25
    ax.set_xlim(-marge, marge)
    ax.set_ylim(-marge, marge)
    ax.grid(True)

    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(R_MAX * np.cos(theta), R_MAX * np.sin(theta), "k--", linewidth=0.5)
    if R_MIN > 1e-9:
        ax.plot(R_MIN * np.cos(theta), R_MIN * np.sin(theta), "k--", linewidth=0.5)

    poses = ARM.fk(etat["angles"])
    ax.plot([p.x for p in poses], [p.y for p in poses], "-o", linewidth=3, markersize=8)

    if etat["cible"] is not None:
        couleur = "red" if etat["clampee"] else "green"
        ax.plot(*etat["cible"], "x", color=couleur, markersize=10)

    coude = "haut" if etat["elbow_up"] else "bas"
    ax.set_title(
        f"Solveur : {etat['solveur']}  ('s' pour changer)"
        + (f" — coude {coude} ('e')" if etat["solveur"] == "analytique" else "")
    )
    fig.canvas.draw_idle()


if __name__ == "__main__":
    if ARM.n != 2:
        etat["solveur"] = "jacobienne"   # l'analytique ne gère que 2 segments
    fig = plt.figure()
    ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
    fig.canvas.mpl_connect("motion_notify_event", on_mouse_move)
    fig.canvas.mpl_connect("key_press_event", on_key)
    redessiner()
    plt.show()