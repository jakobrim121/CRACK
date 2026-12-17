"""Use the observed PMT activity and pulse height as complementary checks."""

from wcte_duet.settings import minimum_pmts
import numpy as np


def tests(r):
    if "bf" not in r:
        return {}
    t = np.log(19.0)
    signal = r["bf"] > t
    simple = r["delta"] > t
    active = r["nsite"] >= minimum_pmts() and r["lever"] > 0.5 * 7.9883
    spread = active and r["lever"] >= 7.9883
    sampled = r["pitch"] >= 0.5
    visible = r["pitch"] >= 1.0
    both = r["occ"] > 0 and r["mark"] > 0
    occ = r["occ"] > t and r["occ_held"] > 0
    bright = r["pulse_bright"] > 0.0 and r["pulse_dim"] > 0.0
    occupied = r["occ_bright"] > 0.0 and r["occ_dim"] > 0.0
    stable = r["pulse_held"] > 0.0
    uniform = r["pulse_pull"] > 1.645
    scaled = abs(r["margin"] - 1.0) <= 0.20
    calibrated = r["lowpull"] > -2.0 and r["highpull"] < 2.0
    aimed = r["port"] < 6.0 and np.hypot(r["first"], r["side"]) < 0.06
    turn = np.radians(r["angle"]) > 1.645 * r["spread"]
    ordinary = signal and stable and spread and sampled
    stable_light = ordinary and bright and scaled and aimed
    joint = stable_light and both and occupied
    dipole = active and signal and stable and bright and occupied and occ
    first = r["kept"] > 0.50
    single = r["groups"] == 1
    proton = r["beam"] == "proton"
    return dict(
        raw=signal and active,
        threshold=ordinary,
        independent=ordinary and both,
        marked=ordinary and occ and both,
        charge=stable_light,
        quiet=stable_light and occ,
        contrast=stable_light and occupied,
        joint=joint,
        precise=joint and uniform,
        resolved=joint and visible,
        confident=joint and turn,
        conserved=joint and calibrated,
        balanced=joint and first,
        mask=dipole,
        selected=dipole and spread and sampled and aimed and calibrated,
        pulse=spread
        and sampled
        and stable
        and bright
        and scaled
        and aimed
        and calibrated
        and uniform
        and signal,
        optical=ordinary and scaled and aimed and calibrated and both,
        coincident=ordinary and occ and occupied and scaled,
        bare=spread
        and visible
        and simple
        and bright
        and occupied
        and stable
        and both
        and uniform
        and aimed,
        distinct=stable_light and visible and uniform,
        two=single and stable_light,
        multiple=not single and stable_light,
        proton=proton and stable_light,
        pion=not proton and stable_light,
        near=stable_light and r["kept"] < 0.5,
        delayed=stable_light and first,
        active=single and joint,
        particle=joint and proton,
        angular=joint and turn and visible,
    )
