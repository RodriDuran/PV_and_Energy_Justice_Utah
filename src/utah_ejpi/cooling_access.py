"""Electricity of the air conditioner that a dwelling without cooling would need.

The normative simulations give every dwelling without a cooling system an ideal
system that delivers the useful cooling needed to keep the home below the comfort
limit. The ideal system has no efficiency and uses no metered electricity, so the
electricity of a real air conditioner is added with the seasonal efficiency of the
equipment.
"""

from __future__ import annotations

import numpy as np

__all__ = ["ac_electricity_kwh"]


def ac_electricity_kwh(useful_cooling_kbtu, seer: float):
    """Return the electricity of an air conditioner that delivers a useful cooling.

    The seasonal energy efficiency ratio is the cooling delivered in thousands of
    Btu per kilowatt-hour of electricity, so the electricity is the cooling divided
    by the ratio.

    Parameters
    ----------
    useful_cooling_kbtu : array-like
        Useful cooling delivered, in thousands of Btu (any shape).
    seer : float
        Seasonal energy efficiency ratio (SEER, in kBtu per kWh), greater than zero.

    Returns
    -------
    numpy.ndarray
        Electricity in kWh, same shape as the cooling.

    Raises
    ------
    ValueError
        If the ratio is not positive.

    Examples
    --------
    >>> ac_electricity_kwh([13.0, 26.0], 13.0).tolist()
    [1.0, 2.0]

    References
    ----------
    U.S. Department of Energy, Energy conservation standards for residential central
    air conditioners (North region: 13 SEER from 2015, 13.4 SEER2 from 2023).
    """
    if seer <= 0:
        raise ValueError("the seasonal efficiency ratio must be positive.")
    return np.asarray(useful_cooling_kbtu, float) / seer
