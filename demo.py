import numpy as np
import matplotlib.pyplot as plt
from arm import Arm
from ik import ik_analytic

ARM = Arm([1.0, 0.8])
R_MAX = sum(ARM.lengths)
R_MIN = abs(ARM.lengths[0] - ARM.lengths[1])

etat = {"angles": [0.5, 0.5], "elbow_up": True, "cible": None, "clampee": False}


def projeter_dans_workspace(x, y):
    """Ramène une cible hors d'atteinte sur le bord le plus proche de la couronne."""
    d = np.hypot(x, y)
    if d < 1e-9:
        return R_MIN, 0.0, True
    # marge de 1e-9 : évite qu'un arrondi flottant repasse juste au-dessus de la limite
    d_ok = np.clip(d, R_MIN * (1 + 1e-9), R_MAX * (1 - 1e-9))
    return x * d_ok / d, y * d_ok / d, not np.isclose(d_ok, d)


def on_mouse_move(event):
    if event.inaxes is not ax:          # curseur hors de la zone de dessin
        return
    x, y, clampee = projeter_dans_workspace(event.xdata, event.ydata)
    try:
        etat["angles"] = ik_analytic(ARM, [x, y], elbow_up=etat["elbow_up"])
        etat["cible"] = (event.xdata, event.ydata)
        etat["clampee"] = clampee
    except ValueError:
        return                          # on garde la dernière configuration valide
    redessiner()


def on_key(event):
    if event.key == "e":                # 'e' bascule le coude
        etat["elbow_up"] = not etat["elbow_up"]
        redessiner()


def redessiner():
    ax.clear()
    ax.set_aspect("equal")
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.grid(True)

    # bords du workspace, pour voir la couronne
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(R_MAX * np.cos(theta), R_MAX * np.sin(theta), "k--", linewidth=0.5)
    ax.plot(R_MIN * np.cos(theta), R_MIN * np.sin(theta), "k--", linewidth=0.5)

    poses = ARM.fk(etat["angles"])
    ax.plot([p.x for p in poses], [p.y for p in poses], "-o", linewidth=3, markersize=8)

    if etat["cible"] is not None:
        couleur = "red" if etat["clampee"] else "green"
        ax.plot(*etat["cible"], "x", color=couleur, markersize=10)

    coude = "haut" if etat["elbow_up"] else "bas"
    ax.set_title(f"Bouge la souris — coude {coude} ('e' pour basculer)")
    fig.canvas.draw_idle()


if __name__ == "__main__":
    fig = plt.figure()
    ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
    fig.canvas.mpl_connect("motion_notify_event", on_mouse_move)
    fig.canvas.mpl_connect("key_press_event", on_key)
    redessiner()
    plt.show()