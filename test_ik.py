import numpy as np
import pytest

from arm import Arm
from ik import ik_analytic          # cette ligne va échouer : c'est le point




@pytest.mark.parametrize("angles_source", [[0.4, 0.9], [-0.6, 0.5], [1.2, -1.5], [0.1, 0.2]])
def test_ik_aller_retour_multi(angles_source):
    arm = Arm([1.0, 0.8])
    cible = arm.end_effector(angles_source)
    obtenu = arm.end_effector(ik_analytic(arm, [cible.x, cible.y]))
    assert np.isclose(obtenu.x, cible.x)
    assert np.isclose(obtenu.y, cible.y)

def test_ik_trou_central():
    with pytest.raises(ValueError):
        ik_analytic(Arm([1.0, 0.8]), [0.05, 0.0])

def test_ik_frontiere_bras_tendu():
    arm = Arm([1.0, 0.8])
    obtenu = arm.end_effector(ik_analytic(arm, [1.8, 0.0]))
    assert np.isclose(obtenu.x, 1.8, atol=1e-6)
    assert np.isclose(obtenu.y, 0.0, atol=1e-6)

def test_ik_deux_coudes():
    arm = Arm([1.0, 0.8])
    cible = [1.0, 0.5]
    haut = ik_analytic(arm, cible, elbow_up=True)
    bas = ik_analytic(arm, cible, elbow_up=False)
    assert not np.allclose(haut, bas)                    # deux solutions distinctes
    for angles in (haut, bas):                            # mais les deux atteignent la cible
        p = arm.end_effector(angles)
        assert np.isclose(p.x, cible[0]) and np.isclose(p.y, cible[1])