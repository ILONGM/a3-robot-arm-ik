import numpy as np


def ik_analytic(arm, cible, elbow_up=True):
    """Cinématique inverse analytique pour un bras planaire à 2 segments.

    arm      : instance de Arm (exactement 2 segments)
    cible    : (x, y) dans le repère monde
    elbow_up : sélectionne l'une des deux solutions (coude "haut" ou "bas")

    Retourne [theta1, theta2]. Lève ValueError si la cible est hors du
    workspace atteignable (couronne de rayons |L1-L2| et L1+L2).
    """
    if arm.n != 2:
        raise ValueError("ik_analytic ne gère que les bras à 2 segments")

    cible = np.asarray(cible, dtype=float)
    if cible.shape != (2,):
        raise ValueError("cible must have shape (2,)")
    x, y = cible

    l1, l2 = arm.lengths
    distance = np.hypot(x, y)          # sqrt(x^2 + y^2), plus stable numériquement

    if distance > l1 + l2:
        raise ValueError("cible inatteignable : trop loin")
    if distance < abs(l1 - l2):
        raise ValueError("cible inatteignable : trop proche (trou central)")

    # Loi des cosinus. Le clip protège des arrondis flottants sur les
    # frontières : sans lui, arccos(1.0000000000000002) -> nan silencieux.
    cos_theta2 = (x**2 + y**2 - l1**2 - l2**2) / (2 * l1 * l2)
    theta2 = np.arccos(np.clip(cos_theta2, -1.0, 1.0))

    if not elbow_up:
        theta2 = -theta2               # solution miroir : le triangle se replie de l'autre côté

    # theta1 = direction de la cible, corrigée de l'angle intérieur à la base.
    # Le terme en sin(theta2) change de signe avec le coude : la correction suit.
    theta1 = np.arctan2(y, x) - np.arctan2(l2 * np.sin(theta2), l1 + l2 * np.cos(theta2))

    return [theta1, theta2]