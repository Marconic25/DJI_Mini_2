"""Acceptance tolerances for the NESC check-case comparison (SIM-REQ-010).

A result is compared with the reference trajectory in
``data/atmos_0N_ref.csv`` (the *median over the participating NESC
simulations*, see :mod:`mini2sim.verification.nesc.build_reference`) at every
0.1 s sample over the 30 s run. Each tolerance bounds the **maximum absolute
difference over all samples**, in the units of the NESC column name
(ft, ft/s, deg, deg/s, slug/ft^3, lbf/ft^2, deg Rankine, ft lbf).

How the numbers were chosen
---------------------------
``data/participants.json`` stores, per variable, the largest deviation of each
participating simulation from the median. Tolerances are set at or above the
spread of the *bulk* of the participants (single outlier simulations, e.g. one
sim whose Euler angles differ by several degrees in case 2 or one sim with a
coarse atmosphere table, are not allowed to loosen a bound), and well below
the signal size:

* kinematics / gravity (cases 1-3, geodetic position, NED velocity): mm-level
  (<= 3e-3 ft over 2.1e7 ft radius, <= 2e-4 ft/s over 960 ft/s);
* attitude and rates: case 1 limited by roll drift ``-omega_E t``; case 2
  (undamped tumbling) 0.05 deg / 0.01 deg/s; case 3 (damped; the participants
  disagree by up to 0.3 deg because the rate damping depends on the small
  early-time airspeed) 0.1 deg for Euler angles away from the case-2 level;
* atmosphere outputs: the participants use different table interpolations;
  tolerances are ~0.1-0.2 % of the value.

The achieved errors are one to four orders of magnitude below these bounds
(see the harness README).
"""

from __future__ import annotations

_COMMON = {
    "gePosition_ft_X": 3e-3,
    "gePosition_ft_Y": 3e-3,
    "gePosition_ft_Z": 1e-6,
    "eiPosition_ft_X": 1e-4,
    "eiPosition_ft_Y": 1e-6,
    "eiPosition_ft_Z": 1e-6,
    "eiVelocity_ft_s_X": 1e-5,
    "eiVelocity_ft_s_Y": 1e-6,
    "eiVelocity_ft_s_Z": 1e-6,
    "feVelocity_ft_s_X": 1e-6,
    "feVelocity_ft_s_Y": 1e-3,
    "feVelocity_ft_s_Z": 2e-4,
    "altitudeMsl_ft": 3e-3,
    "longitude_deg": 1e-7,
    "latitude_deg": 1e-9,
    "localGravity_ft_s2": 5e-5,
    "speedOfSound_ft_s": 0.1,
    "airDensity_slug_ft3": 2e-6,
    "ambientPressure_lbf_ft2": 3.0,
    "ambientTemperature_dgR": 5e-3,
    "mach": 3e-5,
    "dynamicPressure_lbf_ft2": 2e-2,
    "trueAirspeed_nmi_h": 1e-2,
}

_CASE1_ATT = {
    "eulerAngle_deg_Roll": 1e-6,
    "eulerAngle_deg_Pitch": 1e-6,
    "eulerAngle_deg_Yaw": 1e-6,
    "bodyAngularRateWrtEi_deg_s_Roll": 1e-6,
    "bodyAngularRateWrtEi_deg_s_Pitch": 1e-6,
    "bodyAngularRateWrtEi_deg_s_Yaw": 1e-6,
}

_CASE2_ATT = {
    "eulerAngle_deg_Roll": 0.05,
    "eulerAngle_deg_Pitch": 0.05,
    "eulerAngle_deg_Yaw": 0.05,
    "bodyAngularRateWrtEi_deg_s_Roll": 0.01,
    "bodyAngularRateWrtEi_deg_s_Pitch": 0.01,
    "bodyAngularRateWrtEi_deg_s_Yaw": 0.01,
}

_CASE3_ATT = {
    "eulerAngle_deg_Roll": 0.1,
    "eulerAngle_deg_Pitch": 0.1,
    "eulerAngle_deg_Yaw": 0.1,
    "bodyAngularRateWrtEi_deg_s_Roll": 0.01,
    "bodyAngularRateWrtEi_deg_s_Pitch": 0.01,
    "bodyAngularRateWrtEi_deg_s_Yaw": 0.01,
    "aero_bodyMoment_ftlbf_L": 2e-6,
    "aero_bodyMoment_ftlbf_M": 1e-5,
    "aero_bodyMoment_ftlbf_N": 2e-6,
}

TOLERANCES: dict[int, dict[str, float]] = {
    1: {**_COMMON, **_CASE1_ATT},
    2: {**_COMMON, **_CASE2_ATT},
    3: {**_COMMON, **_CASE3_ATT},
}
