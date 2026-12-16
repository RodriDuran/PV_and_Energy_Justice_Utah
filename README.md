# utah-ejpi

Heating and cooling energy of the dwellings of every census tract, built from
modeled dwellings (ResStock, EnergyPlus) linked to the housing counts of the
American Community Survey. It is the first block of a study of a just energy
transition for heating and cooling (energy poverty, rooftop solar and a justice
index per census tract). The package name is provisional.

The study is run for Utah first. Every method is chosen to work for any state of the
United States; the parts validated only in Utah are flagged in the documentation of
each function.

> **Status.** Work in progress. Implemented, tested and run for Utah: the energy block
> (what each tract needs to heat and cool its dwellings to a normative standard, how much
> more than it uses today, and the electricity of a heat pump that would supply it), the
> cost of the energy and the energy burden of the households, rooftop solar potential,
> the entry cost, yearly balance and benefit/neutral/cost label of heat pumps, envelope
> improvements, panels and heat pump with envelope together, access to credit by
> tract, the relief of the energy load under eight improvement scenarios, the
> recommended measure by tract, avoided emissions, the effect of the aid and rebate
> policies, and the sensitivity and validation of these results. The distributive
> dimension of justice is closed; the recognition dimension is under exploration and
> the procedural dimension and the justice index are not yet implemented.

## What it estimates

For each 2020 census tract (key `GEOID`, 11 characters):

1. **Housing stock.** Which modeled dwellings stand for each type of dwelling of the
   tract (tenure, year built, building type), with weights fitted to the Census
   counts.
2. **Energy used today.** Annual and hourly (8,760 hours) useful heating and cooling
   energy, with the climate of the tract.
3. **Energy needed and gap.** Each modeled dwelling is simulated again with a
   normative thermostat (at least 18 °C and at most 26 °C while someone is at home
   and awake, with 3 hours of pre-conditioning). The gap is the normative energy
   minus the energy of the current thermostat.
4. **Heat pump.** Electricity of a heat pump that supplies the useful energy, from
   the ResStock heat pump package simulated again, or from a coefficient of
   performance curve by outdoor temperature for the dwellings that have no package.
5. **Uncertainty.** Every quantity comes as a set of simulations that resample the
   donor dwellings, with the error of transferring a dwelling from another place
   estimated from a test on a known population.
6. **Cost and energy load.** Bill of each household with the tariff of its utility,
   net of the aid it receives, and an energy load that combines the cost burden
   and the thermal comfort that is not met (an Alkire-Foster count of the
   households in energy deprivation, smoothed for small tracts).
7. **Scenarios and relief.** Eight improvement scenarios (envelope, heat pump, dual
   fuel, heat pump with envelope, and rooftop panels alone or with each of them), each
   with the current use of the thermostat and with the normative one. The relief of a
   tract is the load today minus the load after the scenario. Also the entry cost,
   yearly balance, avoided emissions, the measure that suits each tract and the
   effect of the aid and rebate policies.

## Layout

```
src/utah_ejpi/   package modules (one per block of the study)
analysis/        numbered scripts that run the study for Utah by calling the package
tests/           pytest tests on small synthetic samples; no Internet needed
```

| Module | Content |
| --- | --- |
| `geography` | Master table of tracts and their link to ResStock geography |
| `housing_stock`, `resstock` | Housing stock of each tract; ResStock results in Census categories |
| `climate`, `energy_requirement`, `hourly` | Degree days, climate correction, hourly profiles |
| `uncertainty`, `gap_uncertainty` | Simulations by tract with the donors resampled |
| `comfort_gap`, `resimulation` | Normative thermostat, activity windows, edits of the EnergyPlus models |
| `heat_pump` | Efficiency curve of the heat pump and its electricity |
| `end_use_monthly`, `energy_cost`, `household_cost`, `service_territory` | Monthly energy by end use; tariffs, utility territories and the cost of the energy |
| `household_aid`, `household_tax`, `export_credit` | Aid to low-income households, household tax that limits the credits, rules for panel surplus |
| `justice_distributive`, `smoothing`, `energy_insecurity` | Energy load of the households, smoothing of small tracts, reported energy insecurity |
| `justice_recognition` | Recognition: non-energy deprivation of the households |
| `rooftop_pv` | Rooftop panel potential and generation by dwelling |
| `expected_year`, `climate_response` | Expected year 2026 and response of the energy to the climate |
| `investment_cost`, `hpxml_combine`, `tract_label`, `credit_access` | Entry cost of the improvements, heat pump with envelope in one home file, benefit/neutral/cost label, access to credit |
| `emissions`, `cooling_access`, `sensitivity`, `spatial` | Emission factors, electricity of an air conditioner for dwellings without cooling, comparison of a run with a reference run, spatial autocorrelation (Moran) |
| `validation`, `utils` | Comparisons with independent data; shared helpers |
| `download` | Download of the raw data sources |

Analysis scripts, to be run from the project root in numerical order (the docstring of
each script says what it needs, which flag enables it and what it writes; the
dependencies and times are in the method report):

| Scripts | Output |
| --- | --- |
| `01_download_data.py` | Raw data enabled in `config.py` |
| `02` to `05` | Link of tracts to ResStock, annual energy, reweighting, uncertainty |
| `06` to `10` | Normative thermostat and re-simulation, gap by tract, sensitivities, hourly profiles, climate test |
| `11`, `12` | Utility and tariff of each tract; cost of the energy |
| `13_validation.py` | Validation against Census, survey and utility data |
| `14` to `19` | Income calibration, energy burden, comfort, scenarios, energy insecurity, energy load |
| `20` to `26` | Rooftop panels, smoothing, snow, aid, bills with panels, expected year 2026 |
| `27` to `33` | Installation and entry cost, yearly balance, household tax, tract labels and their sensitivity |
| `34` to `36`, `40` | Heat pump with envelope: pilot, full run, balance and hourly series |
| `37`, `38` | Access to credit by tract; results by tenure |
| `39` | Recognition: non-energy deprivation |
| `41`, `42` | Sensitivity to the loan terms; sensitivity of the assumptions |
| `43` to `46` | Every version of every dwelling at the current and the normative thermostat; saving of the bill of each measure with the exact tariff; panels that feed the dwelling with the envelope and the heat pump; energy load of the tracts after each scenario and relief (`archive_models.py` lists the model files with their checksums) |
| `47`, `48` | Balance of the panels combined with a measure; maps of the labels |
| `49`, `50` | Common scale of the relief; income-based indicators after each scenario |
| `51`, `52` | Recommended measure by tract; avoided emissions |
| `53` to `55` | Size of the air conditioner; rural repair loan; federal home energy rebates |
| `56`, `57` | Sensitivity to inputs that are not verified; HEAT aid recomputed after each measure |
| `60_deposit.py` | Inventory of the files to deposit in a repository such as Zenodo |

## Installation

Python 3.10 or later.

```bash
pip install -e ".[dev]"
pytest
ruff check
```

Optional groups: `geo`, `climate`, `validation`. The tests use small synthetic
samples and never need Internet.

## Running the study

All settings are in `analysis/config.py`. Downloads and long computations are off by
default, each one a flag with a description of what it does, its approximate time
and its output. The simulation of every dwelling with EnergyPlus (`RUN_RESIMULATION`)
needs EnergyPlus 24.2 installed and takes several hours on a workstation.
The raw data are never shipped with the package; the download functions fail with an
informative message if a source is not available.

## Data sources

All have national coverage. American Community Survey 5-year estimates 2020 to 2024
(with margins of error), Census TIGER/Line geography and 2010 to 2020 relationship
files, NREL ResStock 2025 release 1 (weather year 2018), PRISM climate grids, the
Residential Energy Consumption Survey 2020, EIA sales totals, LEAD tool (Department
of Energy), the American Time Use Survey, the public home improvement loan
applications of the Home Mortgage Disclosure Act (access to credit), and, for the heat
pump with envelope together, OpenStudio and OpenStudio-HPXML. The catalog of every variable, its
source, universe and verification state is in
`src/utah_ejpi/data/variable_catalog.csv`. Each method cites its sources in the
`References` section of its docstring.

## Conventions

- Unit and key: census tract 2020, `GEOID`.
- American Community Survey: always with margin of error; coefficient of variation
  = margin / (1.645 × estimate); quality high below 12 %, medium 12 to 40 %, low
  above 40 %.
- Race is not used as a term of any index.
- Code, comments and docstrings in English, numpydoc style.

## License

GNU General Public License, version 3 or later. See `LICENSE`.

## Resumen en español

Paquete que estima, por cada tract censal de Estados Unidos (unidad parecida a un
radio censal), la energía de calefacción y refrigeración de las viviendas,
vinculando viviendas modeladas con ResStock (modelos de EnergyPlus del Departamento
de Energía) a los conteos de vivienda del Censo. Calcula la energía que se usa hoy,
la que haría falta para mantener 18 a 26 °C cuando hay alguien en casa, la brecha
entre ambas, la electricidad de una bomba de calor y la incertidumbre de cada
cifra. Se corre para Utah y se diseña para cualquier estado. Es el primer bloque de
un estudio de transición energética justa. Además calcula el costo de la energía y
la carga energética de los hogares, el potencial de paneles solares en techos, el
costo de entrada y el balance anual de ocho escenarios de mejora, el alivio de la
carga, la medida recomendada por tract y las emisiones evitadas. La dimensión
distributiva de la justicia está cerrada; las dimensiones de reconocimiento y
procedimental y el índice de justicia aún no están implementados.
