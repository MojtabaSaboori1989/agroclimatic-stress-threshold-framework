"""Paper-specific country settings; shared scientific engine is in config.py."""
from pathlib import Path
import os
import json

PACKAGE_ROOT = Path(__file__).resolve().parent
COUNTRY_PROFILES = {
    "Finland": {"regions": ("NF", "CF", "SF"), "aggregate": "WhF",
                "start_year": 1999, "end_year": 2022, "quantiles": (0.10, 0.90)},
    "Netherlands": {"regions": ("NNL", "WNL", "ENL", "SNL"), "aggregate": "WhNL",
                    "start_year": 1994, "end_year": 2022, "quantiles": (0.11, 0.89)},
}

CUSTOM_WORKSPACE = os.environ.get("PAPER2_CUSTOM_WORKSPACE")
if CUSTOM_WORKSPACE:
    CUSTOM_WORKSPACE = Path(CUSTOM_WORKSPACE).resolve()
    CUSTOM_PLAN = json.loads((CUSTOM_WORKSPACE / "study_manifest.json").read_text(encoding="utf-8"))
    COUNTRY_PROFILES["Custom"] = {"regions": tuple(CUSTOM_PLAN["regions"]), "aggregate": None,
        "quantiles": tuple(CUSTOM_PLAN["quantiles"])}
else:
    CUSTOM_PLAN = None

def canonical_country(value):
    if CUSTOM_WORKSPACE and value.strip().lower() == "custom":
        return "Custom"
    aliases = {"fi": "Finland", "fin": "Finland", "finland": "Finland",
               "nl": "Netherlands", "ned": "Netherlands", "netherlands": "Netherlands"}
    try:
        return aliases[value.strip().lower()]
    except KeyError:
        raise ValueError(f"Unknown country {value!r}; use Finland or Netherlands.") from None

def country_root(country):
    if CUSTOM_WORKSPACE and canonical_country(country) == "Custom":
        return CUSTOM_WORKSPACE
    return PACKAGE_ROOT / "countries" / canonical_country(country)

def selected_country():
    # The launcher always sets this explicitly. Direct script use defaults to NL
    # for compatibility with the supplied Dutch package.
    if CUSTOM_WORKSPACE:
        return "Custom"
    return canonical_country(os.environ.get("PAPER2_COUNTRY", "Netherlands"))
