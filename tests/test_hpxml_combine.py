"""Tests of the combination of the envelope and the equipment of two HPXML homes."""

from pathlib import Path

import pytest

from utah_ejpi.hpxml_combine import (
    combine_envelope_and_equipment,
    prepare_for_simulation,
)

DATA = Path(__file__).parent / "data" / "hpxml"


def _read(name: str) -> str:
    return (DATA / name).read_text(encoding="utf-8")


def test_combined_home_has_the_equipment_of_one_and_the_envelope_of_the_other():
    envelope = _read("bldg315_up16.xml")
    equipment = _read("bldg315_up04.xml")
    out = combine_envelope_and_equipment(envelope, equipment)
    assert "HeatPump1" in out
    assert ">5.0<" in out
    assert 'id="HeatingSystem1"' not in out


def test_fixed_capacities_are_removed_so_the_equipment_is_sized_again():
    out = combine_envelope_and_equipment(
        _read("bldg315_up16.xml"), _read("bldg315_up04.xml")
    )
    assert "<HeatingCapacity>41500.0" not in out
    assert "<CoolingCapacity>41500.0" not in out
    assert "<BackupHeatingCapacity>" not in out
    assert "<CapacityFractionOfNominal>" in out


def test_missing_distribution_is_an_error():
    equipment = _read("bldg315_up04.xml").replace(
        'idref="HVACDistribution1"', 'idref="Other"'
    )
    equipment = equipment.replace("idref='HVACDistribution1'", "idref='Other'")
    with pytest.raises(ValueError, match="distribution"):
        combine_envelope_and_equipment(_read("bldg315_up16.xml"), equipment)


def test_prepare_sets_weather_and_drops_emissions():
    text = (
        "<a><EPWFilePath>x.epw</EPWFilePath>"
        "<EmissionsScenarios><E/></EmissionsScenarios></a>"
    )
    out = prepare_for_simulation(text, "/w/z.epw")
    assert "/w/z.epw" in out and "Emissions" not in out
    with pytest.raises(ValueError):
        prepare_for_simulation("<a/>", "/w/z.epw")


def test_capacity_scale_multiplies_the_fixed_capacities():
    out = combine_envelope_and_equipment(
        _read("bldg315_up16.xml"), _read("bldg315_up04.xml"), capacity_scale=0.5
    )
    assert "<HeatingCapacity>20750.0<" in out
    assert "<BackupHeatingCapacity>15150.0<" in out
    with pytest.raises(ValueError, match="positive"):
        combine_envelope_and_equipment(
            _read("bldg315_up16.xml"), _read("bldg315_up04.xml"), capacity_scale=0.0
        )


def test_distribution_without_equipment_is_removed():
    ns = "http://hpxmlonline.com/2023/09"

    def home(plant: str, dists: str) -> str:
        return (
            f'<HPXML xmlns="{ns}"><Building><BuildingDetails><Systems><HVAC>'
            f"<HVACPlant>{plant}</HVACPlant>{dists}"
            "</HVAC></Systems></BuildingDetails></Building></HPXML>"
        )

    def dist(name: str) -> str:
        return f'<HVACDistribution><SystemIdentifier id="{name}"/></HVACDistribution>'

    envelope = home(
        '<HeatingSystem><DistributionSystem idref="D1"/></HeatingSystem>'
        '<CoolingSystem><DistributionSystem idref="D2"/></CoolingSystem>',
        dist("D1") + dist("D2"),
    )
    equipment = home(
        '<HeatPump><DistributionSystem idref="D1"/></HeatPump>', dist("D1")
    )
    out = combine_envelope_and_equipment(envelope, equipment)
    assert 'id="D1"' in out
    assert 'id="D2"' not in out


def test_distribution_is_matched_by_type_not_by_name():
    ns = "http://hpxmlonline.com/2023/09"

    def home(plant: str, dists: str) -> str:
        return (
            f'<HPXML xmlns="{ns}"><Building><BuildingDetails><Systems><HVAC>'
            f"<HVACPlant>{plant}</HVACPlant>{dists}"
            "</HVAC></Systems></BuildingDetails></Building></HPXML>"
        )

    def dist(name: str, kind: str) -> str:
        return (
            f'<HVACDistribution><SystemIdentifier id="{name}"/>'
            f"<DistributionSystemType><{kind}/></DistributionSystemType>"
            "</HVACDistribution>"
        )

    envelope = home(
        '<HeatingSystem><DistributionSystem idref="D1"/></HeatingSystem>',
        dist("D1", "HydronicDistribution") + dist("D2", "AirDistribution"),
    )
    equipment = home(
        '<HeatPump><DistributionSystem idref="D1"/></HeatPump>',
        dist("D1", "AirDistribution"),
    )
    out = combine_envelope_and_equipment(envelope, equipment)
    assert '<DistributionSystem idref="D2"' in out
    assert 'id="D1"' not in out
