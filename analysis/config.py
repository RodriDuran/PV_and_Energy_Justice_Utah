"""Settings of the analysis layer.

Each ``DOWNLOAD_*`` flag turns on one download. All are ``False`` by default so
the evaluator decides what to run. Approximate size and time are given for
Utah only; the data already stored in ``data/raw`` are never overwritten.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"

# State of the run: USPS code and the two-digit Census (FIPS) code of the same state.
# Every analysis script reads them from here, so the pipeline runs for another state
# by changing these two lines (and the files that the downloads bring for it).
STATE = "UT"
STATE_FIPS = "49"
STATES = [STATE]

# States whose ResStock counties are used to fit the line that corrects the load of
# a dwelling from the climate of its weather station to the climate of a tract, for
# each use of energy. The state of the run is always one of them or the only one.
# Heating uses Utah and the cold states next to it, so that the coldest tracts of
# Utah fall inside the range of the fit; cooling uses the state alone because the
# cold states do not extend its range (see the method report, section 3.5). For
# another state, list states of the same climate region. Their baseline annual
# tables (about 5-12 MB each) are downloaded with DOWNLOAD_RESSTOCK.
# Year of the measured residential totals of the state (U.S. Energy Information
# Administration) that give the second reference level of the energy, and the
# households of the state in that year: American Community Survey 1-year, table
# B25002 occupied units, Utah 2018 (998,891; queried 2026-11-10). For another state
# or year, look up both. The sales workbook of the Energy Information Administration
# must include the year.
MEASURED_YEAR = 2018
# Year of the household survey (RECS) used for the comparison of end uses.
RECS_YEAR = 2020
MEASURED_YEAR_HOUSEHOLDS = 998891

# Exponent of the ratio of the climate line for the heating gap (the energy that
# would be used to reach the comfort standard minus the energy used today). The
# gap responds less to the climate than the energy of the dwelling does; the value
# is the exponent fitted with the physical simulations moved in temperature
# (``climate_response_exponents_<state>.csv`` of ``10_climate_shift.py``, row
# heating_gap, one exponent). It applies to the quantities of the heating gap that
# take the climate correction. The correction of cooling and of the energy of
# each use keeps the ratio of the line.
CLIMATE_EXPONENT_HEATING_GAP = 0.647
# Exponents of the cooling gap for the tracts colder and warmer than the station of
# the dwelling (rows cooling_gap, exponent_colder and exponent_warmer of the same
# file). The rule of adoption applied to the error of the weighted total change out
# of the sample (decision of 2026-12-06) adopts two exponents for the cooling gap; the
# first criterion (error of each dwelling) kept the line.
CLIMATE_EXPONENT_COOLING_GAP = (2.539, 1.163)

CLIMATE_FIT_STATES = {
    "heating": [STATE, "CO", "WY", "ID", "MT"],
    "cooling": [STATE],
}

# Tract boundaries 2020 (TIGER/Line and cartographic) and the official 2010-2020
# relationship file. About 100 MB for Utah plus the national files; minutes.
DOWNLOAD_GEOGRAPHY = False

# American Community Survey 5-year tables by tract (needs CENSUS_API_KEY in the
# environment). Utah only: about 100 MB in total; a few minutes.
DOWNLOAD_ACS = False
ACS_YEAR = 2024
ACS_HOUSING_TABLES = [
    "B25001",
    "B25002",
    "B25004",
    "B25017",
    "B25024",
    "B25034",
    "B25040",
    "B25041",
    "B25117",
    "B25127",
    "B25042",
    "B25009",
]
ACS_JUSTICE_TABLES = [
    "B19001",
    "B17001",
    "C17002",
    "B25132",
    "B25133",
    "B25088",
    "B25091",
    "B25070",
    "B23025",
    "B15003",
    "B18101",
    "B16002",
    "B01001",
    "B01002",
    "B25014",
    "B21001",
    "B27001",
    "B11010",
    "B11003",
    "B02001",
    "B03002",
    "B17024",
    "C18131",
]

# American Community Survey 5-year tables of the baseline year (2014-2018, in 2018
# dollars) by tract of the 2010 geography, for the state only: income, housing
# composition and occupied units that are compared with the 2020-2024 tables and
# moved to the 2020 tracts. They are read from the bulk summary file of the survey
# (about 32 MB for Utah, no API key; the programmatic interface requires a key). The
# monthly cost tables (B25132, B25133) did not exist before 2021, and B16002 is not
# in the 2018 survey. A few minutes.
DOWNLOAD_ACS_BASELINE = False
ACS_BASELINE_YEAR = 2018

# 2020 Census urban/rural population and housing units by tract (Utah: a few MB).
DOWNLOAD_DECENNIAL = False

# Base temperatures (degrees Celsius) of the degree days: the lower and upper
# limits of the thermal-comfort band of the study (World Health Organization
# 2018 for the cold limit; Tham et al. 2020 for the heat limit).
HEATING_BASE_C = 18.0
COOLING_BASE_C = 26.0

# Smallest number of modeled ResStock dwellings that a level of the fallback rule
# must supply for a type of dwelling in a tract. With 1 a type is looked for in a
# wider level only when it is empty (rule of the plan); larger values are for
# sensitivity runs.
MIN_DONORS = 1

# Uncertainty of the energy of each tract: number of simulations and the seed of
# the random generator (the same seed gives the same simulations).
N_DRAWS = 200
# Uncertainty of the annual bill of each tract (12_energy_cost.py, section B): the
# bill is computed at ten multipliers of the heating and of the cooling energy of
# every dwelling (about 17 runs of the bill of all the dwellings, tens of minutes)
# and the simulations of the energy of the tract (N_DRAWS) are carried to the bill
# by interpolation. Writes data/interim/tract_cost_draws_<mode>_ut.parquet and the
# summary in data/results/tables/tract_cost_uncertainty_<mode>_ut.csv.
RUN_BILL_UNCERTAINTY = False

# Bill with the energy that closes the comfort gap (12_energy_cost.py, section E, mode
# by year): two runs of the bill of all the dwellings (a few minutes each) with the
# heating and cooling energy of the standard (all the gap) and with only the energy
# that the dwelling lacks. Writes data/interim/dwelling_cost_validation_required_ut
# .parquet and dwelling_cost_validation_deficit_ut.parquet.
RUN_REQUIRED_COST = False

# Scenarios of climate and prices of the energy burden (16_scenarios.py): temperature
# shifts of the weather (degrees Celsius; negative is a colder year), windows in years
# of the largest observed rise of the residential prices, and the bills of every
# dwelling with the heating and cooling energy of each shifted climate
# (12_energy_cost.py, section F; one run of the bill of all the dwellings per shift,
# a few minutes each).
CLIMATE_SCENARIO_SHIFTS = (-4.0, -2.0, 2.0, 4.0)
PRICE_SCENARIO_YEARS = (1, 3)
RUN_SCENARIO_BILLS = False

# Census tables that give, by tenure, the heating fuel, the bedrooms and the household
# size of the dwellings of every tract, with the scope of the file that holds each
# one ("us": the table of the whole country; "state": the table of the state of the
# run). They are used by scripts 04_reweighting.py and 07_gap_by_tract.py.
COMPOSITION_TABLES = {
    "heating_fuel": ("B25117", "us"),
    "bedrooms": ("B25042", "state"),
    "household_size": ("B25009", "state"),
}
# Weights of the dwellings that also match the Census counts of the heating fuel, the
# bedrooms and the household size (script 04_reweighting.py). The composition error of
# script 07_gap_by_tract.py is the change of the mean of each tract with the Census
# shares of those variables, estimated by regression for every tract; these weights are
# kept as a control where they exist. Valid for any state with the same Census tables.
COMPOSITION_VARIANT = "type_fuel_bedrooms_size"
# Method that gives the dwellings of each tract: "base" (the modeled dwellings of the
# PUMA of the type) or "type_fuel" (weights fitted to the types and to the heating fuel
# of the Census, borrowing dwellings from near zones when a fuel has none; script
# 04_reweighting.py, ``adopt_weights``). With the fuel the tracts without gas network,
# where propane, wood and electricity heat, are no longer modeled as tracts with gas.
STOCK_METHOD = "type_fuel"
# Smallest weight that a modeled dwelling keeps in the reweighting of a tract, as a
# share of the tract's total weight (04_reweighting.py); the dwellings below it are
# dropped and the rest are rescaled to the households of the tract. 1e-4 was the first
# value; the lower value keeps the small types (mobile homes) that were being dropped.
# RUN_WEIGHT_THRESHOLD_CHECK fits the method of STOCK_METHOD again with the first value
# and compares the energy of the tracts (one fit, a few minutes) to show that the change
# does not move the results.
REWEIGHT_MIN_WEIGHT_SHARE = 1e-5
REWEIGHT_MIN_WEIGHT_SHARE_FIRST = 1e-4
RUN_WEIGHT_THRESHOLD_CHECK = False
# Wood heating: ResStock does not report the wood of its dwellings; their heating load
# is divided by this efficiency (the heat that ResStock delivers to its wood dwellings,
# 48.4 million Btu, over the 85.0 million Btu of wood that the households with wood as
# main heating fuel burn in the 2020 Residential Energy Consumption Survey; sensitivity
# 0.5 to 0.7).
WOOD_EFFICIENCY = 0.57
# Sensitivity to the cost of wood and propane (14_energy_burden.py, section C; one
# central run of the burden per case, a few minutes each, 6 cases per year). Stove
# efficiency alternatives; wood at the market price in dollars per million Btu of
# wood (cord of about 300 dollars with a range of 150 to 500 over about 20 million
# Btu per cord); years of the propane price whose lowest and highest value are used.
RUN_FUEL_SENSITIVITY = False
# Confidence of the result of each tract (14_energy_burden.py, section D): a tract is
# "low" when any column reaches its value in CONFIDENCE_LOW, "medium" when not low and
# any column reaches its value in CONFIDENCE_MEDIUM, and "high" otherwise. Columns:
# width of the 95 % interval of the share over 6 % (burden_interval_width), coefficient
# of variation of the annual bill (bill_cv), share of the households with propane or
# wood (wood_propane_share), share of the population in rural blocks (rural_share) and
# 1 when the effective number of dwellings of the reweighting is below
# CONFIDENCE_MIN_EFFECTIVE_N (small_effective_n). The values are a convention of the
# study to report with honesty, not a validated threshold.
CONFIDENCE_LOW = {
    "burden_interval_width": 0.20,
    "bill_cv": 0.10,
    "wood_propane_share": 0.25,
    "small_effective_n": 1.0,
}
CONFIDENCE_MEDIUM = {
    "burden_interval_width": 0.13,
    "bill_cv": 0.05,
    "wood_propane_share": 0.05,
    "rural_share": 0.5,
}
CONFIDENCE_MIN_EFFECTIVE_N = 30
# Share of the tracts with the highest value that forms the priority class of the
# probability of belonging to it (14_energy_burden.py, section E).
PRIORITY_SHARE = 0.10
WOOD_EFFICIENCY_RANGE = (0.5, 0.7)
WOOD_MARKET_PRICE = (7.5, 15.0, 25.0)
PROPANE_PRICE_YEARS = (2018, 2026)
# Propane bill (12_energy_cost.py, function _fuel_prices): True brings the price of
# propane so that the mean annual bill of the dwellings that heat with it equals the
# cost declared by the Utah households that heat with bottled or tank gas in the
# five-year microdata 2014-2018 (12 times the monthly gas cost, in 2018 dollars). The
# factor is computed with the 2018 prices and kept for every year. False leaves the
# price of the Energy Information Administration (the case "propane_uncorrected" of
# 14_energy_burden.py, section C, is the bill without the correction).
PROPANE_BILL_TO_DECLARED = True
# Tracts whose bills are computed together in 12_energy_cost.py: the annual results are
# per tract, so the blocks change only the memory used, not the numbers.
BILL_TRACTS_PER_BLOCK = 50
# Processes that compute blocks at the same time (each holds the bills of one block, a
# few gigabytes of memory); 1 computes them one after the other.
BILL_WORKERS = 6
PUMS_HEATING_FUEL_PROPANE = 2
# Quantities (gaps between the normative and the current energy) for which a slope of
# their own against the degree days is tried as the climate correction of the tract
# (script 07_gap_by_tract.py); it is applied only where it lowers the median error of
# the known-population test. The slope is fitted with the counties of the state alone.
GAP_ADDITIVE_CANDIDATES = ("gap_heating", "gap_cooling")
# Quantities that are the sum of two others in every tract (script 07_gap_by_tract.py):
# the gap is the sum of its parts and the normative energy is the energy used today
# plus the gap, each with its own climate correction, so that they add up.
DERIVED_QUANTITIES = {
    "gap_heating": ("gap_over_heating", "gap_under_heating"),
    "gap_cooling": ("gap_over_cooling", "gap_under_cooling"),
    "norm_heating": ("cur_heating", "gap_heating"),
    "norm_cooling": ("cur_cooling", "gap_cooling"),
}
# The gap of every dwelling is split in whether it has a gap (more than this many kWh
# a year; with 1 or 50 the conclusions are the same), the gap of those that have one
# and the rest. The three columns are named with these prefixes plus the use, are not
# corrected for climate and are mixed with the mean of the state (script
# 07_gap_by_tract.py).
GAP_THRESHOLD_KWH = 10.0
SPLIT_PREFIXES = ("gap_share_", "gap_over_", "gap_under_")
# Test of units as small as a tract: every zone is cut at random in parts of about
# this many dwellings, repeated with this many seeds.
MINI_TRACT_SIZE = 40
MINI_TRACT_SEEDS = 3
SEED = 2026

# 2020 Census occupied housing units by block (table H3) and the 2010-2020 block
# relationship file, used to split each tract among the ResStock PUMAs it
# overlaps. Needs CENSUS_API_KEY. Utah: about 71,000 blocks (a few MB, 29 county
# requests, a few minutes) and a 2 MB zip.
DOWNLOAD_BLOCKS = False

# 2020 census block boundaries (TIGER/Line, about 170 MB for Utah) and the block
# assignment file that gives the city of each block (1.3 MB). Used to assign each
# tract to the utilities and the tax jurisdictions that serve it.
DOWNLOAD_BLOCK_GEOGRAPHY = False

# ResStock 2025 release 1 (actual 2018 weather): documentation, tract lookup,
# annual results of the listed upgrades and county weather. About 500 MB.
DOWNLOAD_RESSTOCK = False

# States used to check whether the differences found in the state of the study repeat
# elsewhere (section I of 13_validation.py): the annual results of ResStock (about
# 5-30 MB each) and the residential totals of the Energy Information Administration of
# each one. The neighbors of Utah plus states of a very different climate. A few
# minutes.
COMPARISON_STATES = [
    "CO",
    "ID",
    "WY",
    "NV",
    "AZ",
    "NM",
    "MT",
    "MN",
    "TX",
    "WA",
    "OH",
    "NY",
]
DOWNLOAD_COMPARISON_STATES = False
RESSTOCK_UPGRADES = [0, 1, 4, 11, 12, 13, 14, 15, 16, 17]
# Hourly (15-minute) series per dwelling, 6-7 MB each. Empty by default.
RESSTOCK_TIMESERIES = []

# Hourly profile of every tract (8,760 hours; all end uses by fuel, loads, indoor
# and outdoor temperatures, share of dwellings outside the comfort limits), built
# from the 15-minute series of the modeled dwellings used by the tracts. Needs the
# series in data/raw/resstock/.../timeseries_ut_upgrade0 (about 26 GB for the 4,203
# dwellings of Utah). Takes tens of minutes, about 2 GB of memory, and writes one
# Parquet file of about 1 MB per tract in data/processed/hourly_profiles_ut.
BUILD_HOURLY_PROFILES = False

# Shape of the heating and cooling of each tract in the hourly profile: with True,
# each dwelling follows the response of its load to the hourly temperature of the
# tract (station series plus the daily difference of PRISM between the tract and
# the station), rescaled to the same annual energy; with False, the shape is that
# of the weather station of the county. Needs the 365 daily PRISM files of 2018.
# It adds the daily PRISM reading of the tracts (a few minutes) and a response fit
# per dwelling to the profile build.
HOURLY_SHAPE_BY_TEMPERATURE = True

# Monthly energy of every modeled dwelling in every tract it serves, by fuel and end
# use (about 40 combinations), with the climate factor and the shape of the hourly
# profiles; the input of the bill of each dwelling. Needs the same series as
# BUILD_HOURLY_PROFILES (about 26 GB for the 4,203 dwellings of Utah) and takes about
# as long (tens of minutes); writes one Parquet file of about 150 MB with one row per
# tract, dwelling and month in data/processed/end_use_monthly_ut.parquet.
BUILD_END_USE_MONTHLY = False

# Residential Energy Consumption Survey 2020 microdata and codebook. About 60 MB.
DOWNLOAD_RECS = False

# PRISM daily mean temperature, 4 km grid, one year: 365 files, about 1 GB; an
# hour or more because the service serves one day per request.
DOWNLOAD_PRISM = False
PRISM_YEAR = 2018

# Hourly demand of the electric balancing authorities (form EIA-930) for 2018, used
# to check the hour and the pattern of the hourly profiles. Two files, about 75 MB.
DOWNLOAD_EIA930 = False

# Measured residential consumption of the state (U.S. Energy Information
# Administration): natural gas and electricity totals, used to check the level of
# the modeled energy. Three small files, a few seconds.
DOWNLOAD_EIA_STATE_TOTALS = False

# Measured residential consumption of the state by month (U.S. Energy Information
# Administration): natural gas and electricity, used to check the seasonal pattern
# of the modeled energy. Two small files (about 2.3 MB), a few seconds.
DOWNLOAD_EIA_MONTHLY = False

# Low-Income Energy Affordability Data 2022 (U.S. Department of Energy). About
# 60 MB for Utah.
DOWNLOAD_LEAD = False

# American Community Survey public microdata (one record per household, with its income,
# the cost of electricity, gas and other fuels, and the characteristics of the dwelling)
# of the study state: the five years ending in PUMS_YEAR and that year alone, used to
# compare the incomes and the energy costs of ResStock with those of real households.
# Two files of about 8 and 2 MB (32 and 7 MB unzipped) and the data dictionary, a few
# seconds.
DOWNLOAD_PUMS = False
PUMS_YEAR = 2018

# Microdata of the five years ending in INCOME_TABLE_YEAR, the last year with the
# tract tables of household income (medians of the income bins in the dollars of
# that year). One file of about 8 MB (38 MB unzipped), a few seconds.
DOWNLOAD_PUMS_INCOME = False
# Person records (income by source, age, marital status) of the same two files
# (PUMS_YEAR and INCOME_TABLE_YEAR), used to estimate the federal income tax of each
# household. Two files of about 10 MB each (about 60 MB unzipped), a few seconds.
DOWNLOAD_PUMS_PERSONS = False
# Tables of age by income and of disability by income of the survey ending in
# INCOME_TABLE_YEAR (national files of about 240 MB each, read as a stream; the tracts
# of the state are kept). They give the groups of the aid of the expected year.
DOWNLOAD_ACS_TABLE_BASED = False
ACS_TABLE_BASED = ["B17024", "C18131"]
INCOME_TABLE_YEAR = 2024
# Households of the public microdata that stand for each dwelling when the tax that
# limits the credits for the equipment is assigned: the ones next to it in the order
# of income within its size class.
TAX_MATCH_NEIGHBORS = 60
# Years of the credits for the equipment that the tax limits (rules of the state are
# stored for these years only) and the survey file whose dollars each one uses.
TAX_YEARS = {2018: "pums_2018", 2023: f"pums_{INCOME_TABLE_YEAR}"}
# Year of the dollars of the incomes of the expected year: the income of the table
# is moved from INCOME_TABLE_YEAR to this year with the consumer price index
# (data/reference/cpi_u_annual.csv); the growth of the real income is not included.
INCOME_PRICE_YEAR = 2026
# Share of the installed cost of the envelope measures (attic and wall insulation, air
# sealing, duct insulation) on which the federal credit of 2018 is paid. The law pays
# 10 percent of the materials and not of the labor (IRS instructions of Form 5695,
# 2018); the cost table has no split, so 1.0 (the whole installed cost) is the upper
# bound of the credit and 0.5 the lower bound used in the sensitivity.
CREDIT_MATERIAL_SHARE = 1.0

# Rebates of the electric company for the households of the utilities that are neither
# Rocky Mountain Power nor partners of the municipal program UAMPS (about 8 percent of
# the households of Utah; their own programs are not loaded). "none": they get no
# rebate of the electric company (the central case); "rmp": they get the rebates of
# Rocky Mountain Power (the sensitivity, an upper bound of what their programs pay).
REBATE_GROUP_OTHER = "none"

# Air-conditioning prevalence by tract: Census Bureau LACE 2023 and Ahn and
# Uejio 2025 (national files). About 15 MB.
DOWNLOAD_AC_PREVALENCE = False

# Public project-level data of distributed solar (Berkeley Lab, August 2026 update):
# installed price before incentives, size, state and date of about 5.3 million systems.
# One zip of about 250 MB, a few minutes. Used for the installed price of rooftop panels
# in the state and the reference of the other states.
DOWNLOAD_TRACKING_THE_SUN = False

# Map of the areas that are not eligible for the rural housing programs of the
# Department of Agriculture (section 504 repair loans), edition of January 2024. One
# zip of about 11 MB, seconds. Used by 11_tariff_assignment.py (section E) and
# 54_rural_loan.py.
DOWNLOAD_USDA_ELIGIBILITY = False

# Re-simulation of the donor dwellings of ResStock with the normative thermostat
# (script 06_resimulation.py). Section A of the script (windows from the time use
# survey) always runs when its table is missing; the two flags below turn on the
# long computations. They need the program EnergyPlus 24.2 (about 180 MB, unpacked
# in ENERGYPLUS_DIR) and the files of the American Time Use Survey in data/raw/atus.
# RUN_RESIMULATION: every donor dwelling twice (own thermostat and normative) and,
# where the heat pump package applies, the package once. Utah: about 3,770 dwellings,
# 250 KB downloaded per model, about 1.5 GB written, 7 to 9 hours with 14 processes.
# RUN_RESIMULATION_VARIANTS: one dwelling in RESIMULATION_SAMPLE_EVERY with six
# variants of the thermostat; about 1.5 hours with 14 processes.
RUN_RESIMULATION = False
RUN_RESIMULATION_VARIANTS = False
RESIMULATION_SAMPLE_EVERY = 12
RESIMULATION_WORKERS = 14
ENERGYPLUS_DIR = (
    ROOT
    / "data"
    / "raw"
    / "software"
    / "energyplus_24.2.0"
    / "EnergyPlus-24.2.0-e7ecb2d53b-Windows-x86_64"
)
# Combined heat pump and envelope (34_combined_pilot.py): OpenStudio and the
# OpenStudio-HPXML release that match the published ResStock models (OpenStudio 3.9.0,
# HPXML schema 4.0), the size of the pilot sample and its seed. RUN_COMBINED_PILOT
# turns on the simulations (four per dwelling, a few minutes each, with
# COMBINED_WORKERS processes). Off by default.
OPENSTUDIO_DIR = (
    ROOT
    / "data"
    / "raw"
    / "openstudio"
    / "OpenStudio-3.9.0"
    / "OpenStudio-3.9.0+c77fbb9569-Windows"
)
OS_HPXML_DIR = (
    ROOT
    / "data"
    / "raw"
    / "openstudio"
    / "OpenStudio-HPXML-v1.9.1"
    / "OpenStudio-HPXML"
)
RUN_COMBINED_PILOT = False
# Every donor dwelling where both packages apply (35_combined_full.py): the base and
# the combined version are simulated (about 3,200 dwellings, a few hours with
# COMBINED_WORKERS processes), the design loads of the two packages come from a pass
# without simulation. Off by default.
RUN_COMBINED_FULL = False

# Hourly fuel use of the four versions of every donor dwelling, simulated again
# (40_combined_hourly.py): about four dwelling versions per ten seconds with the workers
# of COMBINED_WORKERS, several hours in all, output in data/interim/combined_hourly_ut.
RUN_COMBINED_HOURLY = False
COMBINED_PILOT_SIZE = 20
COMBINED_PILOT_SEED = 20261207
COMBINED_WORKERS = 6
# Hours before each block of required hours in which the normative thermostat is
# already on (the equipment works only if the dwelling is outside the band).
PRECONDITIONING_HOURS = 3.0
# False for a state or area that keeps standard time all year (Arizona except the
# Navajo Nation, Hawaii). The rule of daylight saving time is that of the United
# States and the year of the weather is 2018.
OBSERVES_DAYLIGHT_SAVING = True

# Shares of the dwellings without cooling equipment that are taken to have an
# evaporative cooler in the sensitivity of script 08_sensitivities.py. ResStock does
# not model evaporative coolers; the 2020 national residential energy survey would
# put them in about 7 % of the dwellings of the northern Mountain states (own
# division of a table), and the dwellings without cooling are 13 % of
# those of Utah.
EVAPORATIVE_SHARES = (0.0, 0.25, 0.5)

# Physical check of the correction for the climate of the tract (script
# 10_climate_shift.py): one dwelling in CLIMATE_SHIFT_SAMPLE_EVERY is simulated again,
# with the baseline and the normative thermostat, with the temperature of its weather
# file moved by each shift (degrees Celsius). Two simulations per dwelling and shift;
# Utah, 4 shifts and 1 dwelling in 12: about 80 minutes with 14 processes.
RUN_CLIMATE_SHIFT = False
CLIMATE_SHIFTS = (-4.0, -2.0, 2.0, 4.0)
# Larger drops of temperature, for the tracts that are much colder than the weather
# station of their county (in Utah 8 of 716 are more than 4 degrees colder in annual
# mean, by the heating degree days, and 2 more than 6; the largest is 6.4). They are
# simulated for the same dwellings and saved apart, so the shifts above are not
# repeated: 2 shifts, about 40 minutes with 14 processes.
CLIMATE_SHIFTS_COLD = (-8.0, -6.0)
CLIMATE_SHIFT_SAMPLE_EVERY = 12

# ---------------------------------------------------------------------------
# Energy cost: tariffs and assignment of each tract to utilities and taxes
# ---------------------------------------------------------------------------

# Folder with the reference tables of the state (tariff components, tax
# components, utility territories and the utility-city crosswalk).
TARIFF_REFERENCE = ROOT / "data" / "reference" / STATE.lower()

# Year used to validate the cost model with the tariffs of that year against what
# the utilities report to the EIA, and year of the EIA-861 survey whose average
# prices fill the utilities that have no tariff table.
TARIFF_VALIDATION_YEAR = 2018
EIA_CURRENT_YEAR = 2025

# Energy burden (bill over household income). Thresholds of the share of households
# over a burden: 6 percent (high) and 10 percent (severe) of the income, as defined in
# ``drehobl2020_energy_burden``; ratio of the mean annual cost declared by the
# households of the 2018 Census microdata to the modeled one (2,061 over 1,871
# dollars, section N of 13_validation.py), which is the second reference level of the
# bill; number of draws of the Census table within its margins of error; smallest
# number of modeled buildings of a tract below which the tract is flagged (3 of 710
# tracts of Utah have fewer than 30).
BURDEN_THRESHOLDS = (0.06, 0.10)
BILL_DECLARED_FACTOR = 1.102
BURDEN_DRAWS = 100

# Reference of the spread of the annual bill between households (sensitivity of the
# burden): states of the 2020 Residential Energy Consumption Survey whose detached
# owner-occupied homes give the coefficient of variation of the total annual cost (the
# eight states of the Census Mountain division), and the file of the survey. The
# modeled bills of the same group are less spread than the surveyed ones, so the
# sensitivity multiplies each bill by an independent factor of mean 1 whose
# coefficient of variation brings the modeled one to the reference.
RECS_SPREAD_STATES = ["UT", "CO", "AZ", "NV", "ID", "MT", "WY", "NM"]
RECS_FILE = RAW / "recs_2020" / "recs2020_public_v7.csv"
MIN_BURDEN_BUILDINGS = 30

# Indicators of comfort, under-demand and dwelling efficiency by tract
# (15_comfort_indicators.py): resamples of the modeled dwellings of each tract for the
# interval, and the seed of the generator.
INDICATOR_DRAWS = 200
INDICATOR_SEED = 0

# Energy load of the households (19_energy_load.py): burden threshold that makes a
# household count (6 percent of the income); weights of the cost and comfort
# components (0.6 and 0.4); share of the cost weight given to the households at the
# limit (a third); shares of the occupied hours outside 18-26 degrees Celsius that make
# the comfort severe (20 percent) and moderate (3 percent, the annual tolerance of
# EN 16798-2 taken as a declared convention, not validated); fraction of the normative
# heating energy below which the comfort is severe (half); income of a low-income
# household in multiples of the poverty line (1.5); score from which a counted
# household has a severe load (0.6). The poverty line of ``poverty_line`` is the one of
# the 48 contiguous states: valid for Utah, to be replaced for Alaska and Hawaii.
LOAD_COST_LIMIT = 0.06
LOAD_COST_WEIGHT = 0.6
LOAD_AT_LIMIT_FRACTION = 1.0 / 3.0
LOAD_SEVERE_HOURS = 0.20
LOAD_MODERATE_HOURS = 0.03
LOAD_UNDERDEMAND = 0.5
LOAD_LOW_INCOME_LINE = 1.5
LOAD_SEVERE_SCORE = 0.6

# Aid scenario under which the bills enter the load: "none" (no household receives
# aid), "observed" (the eligible households receive it with the participation
# observed in 2018; the base of the study) or "all" (every eligible household).
# ``24_aid_scenarios.py`` writes the aid of every dwelling. The aid is subtracted from
# the annual bill of every scenario of climate and prices.
LOAD_AID_SCENARIO = "observed"

# How the HEAT program measures the energy burden of a household (24_aid_scenarios.py):
# "policy" uses the table of monthly energy cost standards by heating fuel and type of
# dwelling (the HEAT policy manuals ``utdws2019b_heat_manual_oct2019`` and
# ``utdws2021_heat_manual`` of ``references.bib``), and in the baseline
# year, when the manual lets a household that pays all of its energy directly choose,
# the larger of its bill and the table; "bill" uses the modeled bill of each household,
# the reading of the study before 2026-12-14. Households with the heating fuel or the
# electricity included in the rent ("broad") or only the heating fuel ("strict") use
# the table. The baseline year takes the table of the cycle 2019-2020, the oldest copy
# of the tables that was found, and the expected year the one in force.
HEAT_BURDEN_READING = "policy"
HEAT_RENT_DEFINITION = "broad"

# Recompute the HEAT aid after each measure and repeat the relief of the load
# (57_heat_after_measure.py): the payment depends on the energy burden, which the
# measure changes. Two readings (the table of the program and the bill of the
# household), the baseline and the expected year, the eight scenarios and the two
# variants of each; about an hour and 64 relief calculations. Writes
# ``heat_after_measure_<state>.csv`` and ``heat_after_measure_state_<state>.csv``.
RUN_HEAT_AFTER_MEASURE = False
# Variants for the sensitivity of the load (section B of 19_energy_load.py): name and
# the arguments that differ from the values above. ``bill_factor`` multiplies every
# bill (1.102 is the second reference level of the bill, BILL_DECLARED_FACTOR).
LOAD_SENSITIVITIES = {
    "weights_50_50": {"cost_weight": 0.5},
    "weights_40_60": {"cost_weight": 0.4},
    "at_limit_quarter": {"at_limit_fraction": 0.25},
    "at_limit_half": {"at_limit_fraction": 0.5},
    "moderate_hours_6": {"moderate_hours": 0.06},
    "moderate_hours_20": {"moderate_hours": 0.20},
    "bill_declared_level": {"bill_factor": BILL_DECLARED_FACTOR},
    "low_income_100": {"low_income_line": 1.0},
    "low_income_200": {"low_income_line": 2.0},
}

# Smoothing of the load of the tracts (21_smoothing.py): anchor ("A" state value, "B"
# state dwellings with the income of the tract, "C" as B with the composition of the
# tract by type of dwelling) and whether shares and means are smoothed on the logit and
# log scales. Set after the validation by halves of section B: anchor B gives the
# smallest squared difference with the other half for the value of the tract, the share
# of counted households and their mean score; the scales do not change the value.
SMOOTHING = {"anchor": "B", "scaled": False}

# Snow records for the pixels of the photovoltaic chain (23_snow_stations.py). Daily
# station records of the Global Historical Climatology Network (NOAA) are downloaded
# into GHCND with the flag DOWNLOAD_GHCND (about 200 files and 680 MB for Utah, 5
# minutes); a station is used when snowfall and snow depth are reported on at least
# SNOW_MIN_COMPLETENESS of the days of the snow months (January to April and October to
# December) of every year of PV_YEARS; each pixel takes the station with the smallest
# distance in kilometers plus the elevation difference in meters over
# SNOW_ELEVATION_PENALTY (a 400 m difference weighs as 20 km at 20).
DOWNLOAD_GHCND = False
GHCND = RAW / "ghcnd"
PV_YEARS = [2018, 2019, 2020, 2021, 2022, 2023]
SNOW_MIN_COMPLETENESS = 0.9
SNOW_ELEVATION_PENALTY = 20.0

# Rooftop photovoltaic potential (20_rooftop_pv.py). The hourly energy per square meter
# of module of each pixel of the 4 km satellite grid is computed outside this package by
# the repository of Miguel Condori (https://github.com/MiguelC62/model-pv-utah), cloned
# in PV_REPO; its commit is recorded with the results. PV_SITES lists the pixels that
# have dwellings; PV_YEAR is the weather year (the baseline year of the study);
# PV_HOURLY holds its output, one folder per pixel; PV_REALIZATIONS is the number of
# repetitions of the suitability draw of the dwellings.
PV_REPO = RAW / "software" / "model-pv-utah"
PV_SITES = PV_REPO / "config" / "sites_t10_homes.csv"
PV_YEAR = 2018
PV_HOURLY = INTERIM / "pv_chain_2018"
PV_REALIZATIONS = 20
PV_SEED = 0

# Electricity bills of the dwellings with rooftop panels, hour by hour
# (``25_pv_bills.py``): it crosses the hourly consumption of every dwelling with the
# hourly generation of its system, ``PV_BILL_REPETITIONS`` draws of the roof, with
# ``PV_BILL_WORKERS`` processes (one tract at a time). About 3 to 5 minutes per
# repetition with one process, plus a few minutes once to read the hourly series
# (building_hourly_electricity file) and the yield of the pixels. Off by default.
RUN_PV_BILLS = False
PV_BILL_REPETITIONS = 5
PV_BILL_WORKERS = 6
PV_BILL_HOURLY = INTERIM / "pv_chain_2018_snow"
# Seasonal energy of the expected-year window (chain without hourly files, same options
# and snow stations as the baseline chain, years of EXPECTED_WINDOW).
# The window is covered by two runs of the chain, each with its number of years.
PV_EXPECTED_CHAINS = [
    (INTERIM / "pv_chain_2016_2019_snow", 4),
    (INTERIM / "pv_chain_2020_2025_snow", 6),
]
# Variants of the rooftop potential (section B of 20_rooftop_pv.py): name and what
# differs from the central case: the orientation shares of the pitched roofs, or the
# treatment of the dwellings that ResStock models with a flat roof as pitched ones.
PV_SENSITIVITIES = {
    "all_south": {"shares": {"south": 1.0, "east": 0.0, "west": 0.0}},
    "east_and_west": {"shares": {"south": 0.0, "east": 0.5, "west": 0.5}},
    "flat_roofs_as_pitched": {"flat_as_pitched": True},
}

# Date whose tariff is applied to the twelve months in the results with current
# tariffs. The adjustments of Rocky Mountain Power in force on this date are the
# values of April 2025 until the 2026 sheets are read.
TARIFF_DATE = "2026-11-18"

# Expected year (``26_expected_year.py``): the demand and the radiation of a later year
# from the modeled baseline year. ``EXPECTED_YEAR`` is the year of the results;
# ``EXPECTED_WINDOW`` the years whose mean climate is taken as the expected one;
# ``LEVEL_YEAR`` the year of the utilities' sales per customer (Energy Information
# Administration, form 861) compared with the baseline year to measure the change of
# the level of use beyond the climate (the last year with sales and climate).
# ``EXPECTED_HEATING_RESPONSE_SCALE`` is the response of the heating to the degree days
# that the measured gas sales show over the one of the model: elasticity 1.01 over 1.28
# (``docs/metodo.md``, evaluation against the measured totals); the cooling keeps the
# response of the model. Downloads are in ``DOWNLOAD_PRISM_YEARS``: the daily mean
# temperature of PRISM of each year (365 files, about 1 GB and one hour per year).
EXPECTED_YEAR = 2026

# Dates of the tables of HEAT energy cost standards (see ``HEAT_BURDEN_READING``).
HEAT_STANDARDS_DATE = {
    "baseline": "2019-12-01",
    "expected": f"{EXPECTED_YEAR}-06-01",
}

EXPECTED_WINDOW = list(range(2016, 2026))
LEVEL_YEAR = 2025
# Years of the level of the electricity of each company: the recent ones (after the
# change of level of 2020) are averaged; the earlier ones give the deviation of a
# company that stopped reporting. A company needs LEVEL_MIN_RECENT_YEARS recent years.
LEVEL_RECENT_YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
LEVEL_EARLIER_YEARS = [2016, 2017, 2019]
LEVEL_MIN_RECENT_YEARS = 3
EXPECTED_HEATING_RESPONSE_SCALE = 1.01 / 1.28
EXPECTED_COOLING_RESPONSE_SCALE = 1.0
# Pairs (heating, cooling) of response scales of the sensitivity of section E of
# 26_expected_year.py: the central pair and the alternatives.
RESPONSE_SENSITIVITY = [
    (EXPECTED_HEATING_RESPONSE_SCALE, EXPECTED_COOLING_RESPONSE_SCALE),
    (0.6, 1.0),
    (1.0, 1.0),
    (EXPECTED_HEATING_RESPONSE_SCALE, 0.5),
]
# Natural gas: no sales by company, so one level for the state from the gas sold per
# residential customer in each year of ``GAS_LEVEL_YEARS`` (the years with customers
# after the baseline year; the mean is the level and the spread between years is
# reported) over the baseline year, after the climate. The slope is the measured
# change of the gas per household for 1000 heating degree days (``docs/metodo.md``,
# evaluation against the measured totals) and the heating value converts cubic feet
# to kWh (the implicit one of the Energy Information Administration totals of 2018).
GAS_LEVEL_YEARS = [2016, 2017, 2019, 2020, 2021, 2022, 2023, 2024]
# Bill of the dwellings in the expected year (12_energy_cost.py, section G), with the
# tariffs of TARIFF_DATE: a few minutes. Off by default.
RUN_EXPECTED_COST = False
# Benefit, neutral or cost label of each tract (32_tract_labels.py): resamples of the
# dwellings of the tract, seed, and the share of resamples needed for a benefit or a
# cost label (decision of the author, 2026-12-06).
LABEL_DRAWS = 100
LABEL_SEED = 20261207
LABEL_THRESHOLD = 0.9
# Realization rate of the modeled saving behind the label (decision of the author,
# 2026-12-10): one line, the 51 percent of Illinois (christensen2023_wedge, 9,800
# homes). The label says whether the household still gains when only that share of
# the modeled saving is achieved. Other rates (38 percent in Michigan,
# fowlie2018_wap; 58 to 91 percent in other programs) are sensitivities, not cuts.
LABEL_REALIZATION = 0.51
# Maps of the balance, the share of households that gain and the bill saving by tract
# (48_label_maps.py): one figure of three maps per technology, year and case, about a
# minute, written to data/results/figures. Off by default.
RUN_LABEL_MAPS = False
# Coordinate system of the maps: NAD83 UTM zone 12N keeps Utah upright. Valid for Utah;
# choose the zone (or the State Plane system) of another state.
MAP_CRS = 26912
# Inventory and copy of the files to deposit in a repository such as Zenodo
# (60_deposit.py): per record, the list of files with their SHA-256 sums, the list of
# columns, and a copy of the small records into DEPOSIT_DIR (inside data/, which the Git
# repository ignores); a few minutes. The copy of the intermediate files adds about
# 4 GB and is off by default. Off by default.
RUN_DEPOSIT = False
DEPOSIT_DIR = ROOT / "data" / "deposit"
DEPOSIT_COPY_INTERMEDIATE = False
# Income-based indicators of the households after each scenario
# (50_scenario_income_indicators.py): share over 6 and 10 percent of the income, poor
# after energy and low income among the counted; about as long as 46_scenario_relief.py
# (several minutes per scenario). Writes three tables to data/results/tables. Off by
# default.
RUN_SCENARIO_INCOME_INDICATORS = False
# Cost of the comfort gap that each scenario leaves (subgasto; section B of
# 50_scenario_income_indicators.py): the bill of the home with the measure at the
# normative thermostat minus the bill at the current one, by tract and scenario; as
# long as the run of the indicators. Writes two tables to data/results/tables. Off by
# default.
RUN_SCENARIO_GAP_COST = False
# Seasonal efficiency (SEER, kBtu of cooling per kWh) of the air conditioner that a
# dwelling without cooling system gets in the normative version of the scenarios
# without heat pump (the ideal cooling system of the simulation uses no metered
# electricity). The federal minimum of the North region in force in each year: 13 SEER
# in 2018 and 13.4 SEER2 (equivalent to 14.0 SEER) in 2026.
AC_SEER = {2018: 13.0, 2023: 14.0, 2026: 14.0}

# Dual fuel system (a heat pump added to the gas or propane furnace of the home, which
# keeps working as the backup of the cold hours). The heat pump runs while the outdoor
# temperature is at or above the switchover temperature. The gas company requires a
# switchover setpoint of 40 degrees Fahrenheit or lower to pay its rebate; the highest
# allowed setting is used (the least use of the heat pump, so the lowest saving that
# still qualifies), by decision of the author of 2026-12-13 (conservative measure).
DUAL_FUEL_SWITCHOVER_F = 40.0

# Emissions avoided by each scenario (52_avoided_emissions.py): the change of the
# electricity of every dwelling is weighted hour by hour with the long-run marginal
# emission rate of Cambium 2023 (month-hour averages of the generation area of the
# state, linear interpolation between solve years, scenario EMISSIONS_SCENARIO), the
# change of gas, propane and oil with the factors of the Department of Energy, and the
# panels with the hourly yield of their site; the baseline year uses the combustion
# intensity of the area in that year (eGRID). Needs the Cambium file of Zenodo
# (record 14907943) unzipped in data/raw/emissions/cambium2023. About 10 minutes.
# Off by default.
RUN_AVOIDED_EMISSIONS = False
EMISSIONS_SCENARIO = "MidCase"
EMISSIONS_METRIC = "lrmer"
# 100-year global warming potentials of the Sixth Assessment Report of the IPCC (fossil
# methane and nitrous oxide); they reproduce the CO2e columns of the Cambium tables.
GWP_CH4 = 29.8
GWP_N2O = 273.0

# Access to credit by tract (37_credit_access.py): draws of the approval of the loan and
# seed (decision of the author, 2026-12-08: the approval of each dwelling is drawn with
# the denial rate of its class of income and the effect of its tract).
CREDIT_DRAWS = 100
CREDIT_SEED = 20261208

# Recognition dimension (39_recognition.py): repetitions of the score within the margins
# of error of the survey, and seed.
RECOGNITION_DRAWS = 100
RECOGNITION_SEED = 20261208
GAS_SLOPE_KWH_PER_1000_HDD = 5494.0
GAS_BTU_PER_CUBIC_FOOT = 1043.0
# Annual sales and customers by utility of the Energy Information Administration
# (form EIA-861), one zip of about 5 MB per year; the sales file of each year is kept.
DOWNLOAD_EIA861_YEARS = False
EIA861_YEARS = [2016, 2017, 2019, 2020, 2021, 2022, 2023]
DOWNLOAD_PRISM_YEARS = [2016, 2017, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
CLIMATE_YEARS = sorted({PV_YEAR, *EXPECTED_WINDOW})

# Intersecting the 71,000 census blocks of Utah with the utility territories
# takes about 3 minutes and writes a table of about 3 MB.
RUN_TERRITORY_SHARES = False

# Central reading of the envelope improvement (decision of the author, 2026-12-08):
# the high level of cost of the database and the saving multiplied by the realization
# rate of the programs of weatherization (51 percent in Illinois,
# christensen2023_wedge; 38 percent in Michigan, fowlie2018_wap; the range is 38 to
# 51 percent and the higher rate is the central one). The case at the central cost
# level with the whole modeled saving is the upper bound, reported apart. Used by
# 37_credit_access.py and 38_tenure_report.py.
ENVELOPE_READING_LEVEL = "high"
ENVELOPE_READING_REALIZATION = 0.51

# Every version of every modeled dwelling at the current and at the normative
# thermostat (43_scenario_runs.py): OpenStudio-HPXML writes the model, EnergyPlus 24.2
# runs it twice. RUN_SCENARIO_PILOT runs SCENARIO_PILOT_SIZE dwellings with both
# packages and compares them with the ResStock models of 06_resimulation.py (a few
# minutes per dwelling per process). RUN_SCENARIO_FULL runs every dwelling with at
# least one package (about 4,100; several hours with SCENARIO_WORKERS processes, tens
# of gigabytes written to data/interim/scenario_models_ut). Off by default.
RUN_SCENARIO_PILOT = False
RUN_SCENARIO_FULL = False
SCENARIO_PILOT_SIZE = 20
SCENARIO_WORKERS = 14

# Saving of the bill of every measure from the simulated energy, with the exact tariffs
# (44_scenario_savings.py, a few minutes per measure and variant). Off by default.
# SCENARIO_SAVINGS_BUILDINGS limits it to a list of dwellings (None: all).
RUN_SCENARIO_SAVINGS = False
SCENARIO_SAVINGS_BUILDINGS = None

# Rooftop panels that feed the dwelling with the envelope and the heat pump, at the
# current and the normative thermostat (45_scenario_pv.py, 10 to 25 minutes per
# scenario, variant and year). Off by default. SCENARIO_PV_BUILDINGS limits it to a list
# of dwellings (None: all).
RUN_SCENARIO_PV = False
SCENARIO_PV_BUILDINGS = None

# Folder where archive_models.py writes the zip file of the models and series of the
# simulations (a folder outside the project and outside the home folder of the user,
# for example another disk). None: only the manifest with the checksums is written.
MODELS_ARCHIVE_DIR = None

# Variant of the saving that the balances, labels, credit access and tenure report take
# (29, 32, 33, 36, 37, 38, 41; the saving of 44_scenario_savings.py with the exact
# tariffs): "current" keeps the thermostat behavior of the household, "normative" brings
# the home inside the comfort band. Each run writes its tables with the variant in the
# file name (see ``tagged``), so both versions are kept side by side.
SAVING_VARIANT = "current"


def tagged(stem: str) -> str:
    """Name of a result table of the balance chain for the variant of the saving."""
    return f"{stem}_{STATE.lower()}_{SAVING_VARIANT}.csv"


# Sensitivity of the load, the relief and the labels to the inputs that are not verified
# (56_input_sensitivity.py): the tariff of 2018, the sales tax, the HEAT formula, the
# electric credit, the efficiency of the air conditioner and the rebate of the ducts,
# one at a time and two joint runs, in an isolated copy of the project (about 4 GB of
# disk; roughly 6 to 8 hours per queue, two queues). Writes two tables to
# data/results/tables with --compare. Off by default.
RUN_INPUT_SENSITIVITY = False

# Federal home energy rebates of the Inflation Reduction Act, applied as if they were in
# force in 2026 (55_federal_rebates.py, about 20 minutes per variant of the saving):
# entry cost, balance and tract labels with and without the rebates, for the heat
# pump, the dual fuel heat pump and the envelope. Writes two tables to
# data/results/tables. The rebates are not in force in Utah, so the result is not part
# of the study scenarios. Off by default.
RUN_FEDERAL_REBATES = False

# Load of the tracts after every scenario and relief (46_scenario_relief.py, about 2
# minutes per scenario, variant and year). Off by default.
RUN_SCENARIO_RELIEF = False

# Balance and labels of the panels combined with an envelope or a heat pump
# (47_scenario_pv_balance.py, about 1 to 2 hours for the four scenarios and two years).
# Off by default.
RUN_SCENARIO_PV_BALANCE = False
