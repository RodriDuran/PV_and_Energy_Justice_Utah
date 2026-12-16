"""Combine the envelope of one dwelling model with the equipment of another.

The building models of ResStock come as HPXML files (the standard home description
of the United States, ``schemaVersion`` 4.0). Each improvement package changes one
part of the file: the envelope packages change ``Enclosure`` and the ducts, the heat
pump packages change the heating and cooling equipment. ResStock publishes no package
with both, so the combined home is built here and simulated again (``nrel2025_resstock``
documents the packages and the file format).
"""

from __future__ import annotations

import copy
import re
import xml.etree.ElementTree as ET

__all__ = ["combine_envelope_and_equipment", "prepare_for_simulation"]

_NAMESPACE = "http://hpxmlonline.com/2023/09"
_SIZED_FIELDS = ("HeatingCapacity", "CoolingCapacity", "BackupHeatingCapacity")


def _tag(name: str) -> str:
    return f"{{{_NAMESPACE}}}{name}"


def _local(tag: str) -> str:
    return tag.split("}")[-1]


def _hvac(root: ET.Element) -> ET.Element:
    node = root
    for name in ("Building", "BuildingDetails", "Systems", "HVAC"):
        found = [child for child in node if _local(child.tag) == name]
        if not found:
            raise ValueError(f"The HPXML file has no {name} element.")
        node = found[0]
    return node


def _child(parent: ET.Element, name: str) -> ET.Element:
    found = [child for child in parent if _local(child.tag) == name]
    if not found:
        raise ValueError(f"The HVAC element has no {name}.")
    return found[0]


def _resize(plant: ET.Element, scale: float | None) -> None:
    """Scale the fixed capacities by ``scale``, or remove them when it is ``None``."""
    for parent in plant.iter():
        for child in list(parent):
            name = _local(child.tag)
            sized = name in _SIZED_FIELDS or (
                name == "Capacity" and _local(parent.tag) == "PerformanceDataPoint"
            )
            if not sized:
                continue
            if scale is None:
                parent.remove(child)
            else:
                child.text = f"{float(child.text) * scale:.1f}"


def _kind(dist: ET.Element) -> str:
    """Type of a distribution system (air, hydronic, or other)."""
    for node in dist.iter():
        name = _local(node.tag)
        if name in ("AirDistribution", "HydronicDistribution", "DSE"):
            return name
    return "other"


def _ident(dist: ET.Element) -> str | None:
    for child in dist:
        if _local(child.tag) == "SystemIdentifier":
            return child.get("id")
    return None


def _attach_distribution(
    hvac_env: ET.Element, hvac_equipment: ET.Element, plant: ET.Element
) -> None:
    """Point the equipment to the distribution system of the envelope file.

    The identifiers are numbered again in every package, so the same name can be a
    different system (duct or hot water pipes). Each distribution used by the
    equipment is matched by type to the one of the envelope file, which carries the duct
    sealing of the envelope package. Distribution systems that no equipment uses are
    removed.
    """
    kinds_equipment = {
        _ident(d): _kind(d)
        for d in hvac_equipment
        if _local(d.tag) == "HVACDistribution"
    }
    in_envelope = {}
    for dist in hvac_env:
        if _local(dist.tag) == "HVACDistribution":
            in_envelope.setdefault(_kind(dist), _ident(dist))
    for element in plant.iter():
        if _local(element.tag) != "DistributionSystem":
            continue
        kind = kinds_equipment.get(element.get("idref"))
        if kind is None or kind not in in_envelope:
            raise ValueError(
                f"The equipment uses distribution {element.get('idref')!r} that the "
                "envelope file does not define."
            )
        element.set("idref", in_envelope[kind])
    used = {
        e.get("idref") for e in plant.iter() if _local(e.tag) == "DistributionSystem"
    }
    for dist in list(hvac_env):
        if _local(dist.tag) == "HVACDistribution" and _ident(dist) not in used:
            hvac_env.remove(dist)


def combine_envelope_and_equipment(
    envelope_xml: str, equipment_xml: str, capacity_scale: float | None = None
) -> str:
    """Home of ``envelope_xml`` with the heating and cooling equipment of another.

    The envelope, the ducts and the controls are those of ``envelope_xml``; the
    equipment (the ``HVACPlant`` element) is that of ``equipment_xml``. With
    ``capacity_scale`` its fixed capacities (heating, cooling, backup and the points of
    the detailed performance data) are multiplied by it, which keeps the sizing rule of
    ResStock (capacity in proportion to the design heating load); without it they are
    removed and the simulation sizes the equipment by its own rule.

    Parameters
    ----------
    envelope_xml : str
        HPXML text of the home with the envelope package.
    equipment_xml : str
        HPXML text of the same home with the equipment package.
    capacity_scale : float, optional
        Factor for the capacities of the equipment, usually the design heating load of
        the improved home over that of the home with the equipment package alone.

    Returns
    -------
    str
        HPXML text of the combined home.

    Raises
    ------
    ValueError
        If a file lacks the HVAC element, the equipment points to an air distribution
        system that the envelope file does not have, or ``capacity_scale`` is not
        positive.

    Examples
    --------
    >>> import pathlib, utah_ejpi
    >>> data = pathlib.Path(utah_ejpi.__file__).parents[2] / "tests" / "data" / "hpxml"
    >>> if data.exists():
    ...     combined = combine_envelope_and_equipment(
    ...         (data / "bldg315_up16.xml").read_text(encoding="utf-8"),
    ...         (data / "bldg315_up04.xml").read_text(encoding="utf-8"),
    ...     )
    ...     "HeatPump1" in combined
    ... else:
    ...     True
    True
    """
    if capacity_scale is not None and capacity_scale <= 0:
        raise ValueError("capacity_scale must be positive.")
    ET.register_namespace("", _NAMESPACE)
    envelope = ET.fromstring(envelope_xml)
    equipment = ET.fromstring(equipment_xml)
    hvac_env = _hvac(envelope)
    new_plant = copy.deepcopy(_child(_hvac(equipment), "HVACPlant"))
    _resize(new_plant, capacity_scale)
    _attach_distribution(hvac_env, _hvac(equipment), new_plant)
    position = list(hvac_env).index(_child(hvac_env, "HVACPlant"))
    hvac_env.remove(_child(hvac_env, "HVACPlant"))
    hvac_env.insert(position, new_plant)
    return ET.tostring(envelope, encoding="unicode", xml_declaration=False)


def prepare_for_simulation(xml: str, weather_path: str) -> str:
    """Point the home to a weather file and drop the emissions scenarios.

    The published files refer to emissions tables that are not part of the download
    and have no effect on the energy of the home.

    Parameters
    ----------
    xml : str
        HPXML text.
    weather_path : str
        Path of the weather file (EPW) to simulate with.

    Returns
    -------
    str
        HPXML text with ``EPWFilePath`` set and without ``EmissionsScenarios`` and
        ``SchedulesFilePath``.

    Raises
    ------
    ValueError
        If the file has no ``EPWFilePath`` element.

    Examples
    --------
    >>> text = (
    ...     "<a><EPWFilePath>x.epw</EPWFilePath>"
    ...     "<EmissionsScenarios>y</EmissionsScenarios></a>"
    ... )
    >>> prepare_for_simulation(text, "/w/z.epw")
    '<a><EPWFilePath>/w/z.epw</EPWFilePath></a>'
    """
    if "<EPWFilePath>" not in xml and "EPWFilePath>" not in xml:
        raise ValueError("The HPXML file has no EPWFilePath element.")
    out = re.sub(
        r"(<(?:\w+:)?EPWFilePath>)[^<]*(</(?:\w+:)?EPWFilePath>)",
        lambda m: m.group(1) + weather_path + m.group(2),
        xml,
    )
    out = re.sub(
        r"<(\w+:)?EmissionsScenarios>.*?</(\w+:)?EmissionsScenarios>",
        "",
        out,
        flags=re.S,
    )
    return re.sub(
        r"\s*<(\w+:)?SchedulesFilePath>[^<]*</(\w+:)?SchedulesFilePath>", "", out
    )
