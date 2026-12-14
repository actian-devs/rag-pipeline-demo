"""hydrogen_properties.py -- small reference module on the properties and uses
of hydrogen, following the FuseSchool "Properties of Hydrogen" lesson.

Covers: hydrogen as a colourless, odourless diatomic gas, the least dense of
all gases; the reactivity series and displacement of hydrogen from acids; the
squeaky-pop hydrogen test; the H in the pH scale; industrial uses (ammonia,
cyclohexane, methanol, hydrogen sulphide removal, hydrogenation of vegetable
oils); and the carbon dioxide produced by coal, oil, natural gas and hydrogen
as fuels.
"""
from dataclasses import dataclass

# --------------------------------------------------------------------------
# Basic properties of hydrogen
# --------------------------------------------------------------------------
ELEMENT_SYMBOL = "H"
ATOMIC_NUMBER = 1                      # first element in the periodic table
DIATOMIC_FORMULA = "H2"                # hydrogen exists as a diatomic gas
MOLECULAR_WEIGHT = 2                   # 1 + 1 = 2, the least dense of all gases
STATE_AT_ROOM_TEMPERATURE = "colourless, odourless gas"

# The low density made hydrogen a natural choice for filling airships, until
# the Hindenburg airship caught fire on the 6th of May 1937.
HINDENBURG_FIRE_DATE = "1937-05-06"


# --------------------------------------------------------------------------
# Reactivity series: most reactive at the top, least reactive at the bottom.
# Metals above hydrogen normally react with acids to form hydrogen; metals
# below hydrogen do not displace hydrogen from acids.
# --------------------------------------------------------------------------
REACTIVITY_SERIES = [
    "potassium", "sodium", "calcium", "magnesium", "aluminium", "carbon",
    "zinc", "iron", "tin", "lead", "hydrogen", "copper", "silver", "gold",
    "platinum",
]

# Metals whose reaction with acids is limited for a specific reason.
# lead: forms an insoluble salt in sulfuric or hydrochloric acid, so little
#       reaction occurs.
# aluminium: well above hydrogen, but covered with a tight layer of oxide
#       that protects it from acid corrosion.
LIMITED_ACID_REACTION = {
    "lead": "forms an insoluble salt, so little reaction occurs",
    "aluminium": "protected by a tight oxide layer",
}


class UnknownMetalError(ValueError):
    """Raised when a metal is not listed in REACTIVITY_SERIES."""


def displaces_hydrogen(metal: str) -> bool:
    """Return True if the metal sits above hydrogen in the reactivity series.

    Metals above hydrogen (zinc with hydrochloric acid, for example) displace
    hydrogen from acids. Unreactive metals below hydrogen do not.
    """
    m = metal.strip().lower()
    if m not in REACTIVITY_SERIES:
        raise UnknownMetalError(f"{metal!r} is not in the reactivity series")
    return REACTIVITY_SERIES.index(m) < REACTIVITY_SERIES.index("hydrogen")


def reaction_note(metal: str) -> str:
    """One-line description of how the metal behaves with dilute acids."""
    m = metal.strip().lower()
    if m in LIMITED_ACID_REACTION:
        return f"{m}: {LIMITED_ACID_REACTION[m]}"
    if displaces_hydrogen(m):
        return f"{m}: reacts with acids to form hydrogen"
    return f"{m}: does not displace hydrogen from acids"


def reacts_with_water(metal: str) -> bool:
    """The most reactive metals react with water itself, sodium for example.

    Here 'most reactive' means the three metals at the top of the series.
    """
    m = metal.strip().lower()
    if m not in REACTIVITY_SERIES:
        raise UnknownMetalError(f"{metal!r} is not in the reactivity series")
    return REACTIVITY_SERIES.index(m) < 3


# Example displacement reaction shown in the lesson.
ZINC_HYDROCHLORIC_ACID = "Zn + 2HCl = ZnCl2 + H2"
SODIUM_WATER = "2Na + 2H2O = 2NaOH + H2"


# --------------------------------------------------------------------------
# Hydrogen test: expose the gas to a flame.
# --------------------------------------------------------------------------
def hydrogen_test(squeaky_pop: bool, condensation_in_tube: bool) -> str:
    """Interpret the flame test for hydrogen.

    Hydrogen ignites with a squeaky pop, and condensation is seen in the tube
    as water is formed.
    """
    if squeaky_pop and condensation_in_tube:
        return "hydrogen confirmed"
    if squeaky_pop:
        return "squeaky pop heard, check for condensation"
    return "no hydrogen detected"


# --------------------------------------------------------------------------
# The H in the pH scale denotes hydrogen: it represents the concentration of
# hydrogen ions (more strictly, hydroxonium ions, H3O+) in water.
# --------------------------------------------------------------------------
PH_NEUTRAL = 7


def is_acidic(ph: float) -> bool:
    """A solution below pH 7 is acidic; the hydroxonium ion makes acids reactive."""
    return ph < PH_NEUTRAL


# --------------------------------------------------------------------------
# Uses of hydrogen in the chemical industry
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class IndustrialUse:
    product: str
    purpose: str


INDUSTRIAL_USES = [
    IndustrialUse("ammonia", "agricultural fertilizer"),
    IndustrialUse("cyclohexane", "plastics and pharmaceuticals"),
    IndustrialUse("methanol", "plastics and pharmaceuticals"),
    IndustrialUse("hydrogen sulphide", "formed when removing sulphur from fuels "
                                       "during oil refining (bad-egg smelling gas)"),
    IndustrialUse("margarine", "hydrogenating vegetable oils to form fats"),
]


def uses_for(purpose_keyword: str) -> list[str]:
    """Return the products whose purpose mentions the keyword."""
    k = purpose_keyword.lower()
    return [u.product for u in INDUSTRIAL_USES if k in u.purpose.lower()]


# --------------------------------------------------------------------------
# Fuels: relative carbon dioxide produced when combined with oxygen.
# Coal and crude oil produce the most; natural gas less; hydrogen only forms
# water when it burns, so it could be the clean fuel for the future, provided
# it is generated from water using replenishable energy.
# --------------------------------------------------------------------------
CO2_RANKING = ["coal", "crude oil", "natural gas", "hydrogen"]   # most -> least


def cleaner_fuel(a: str, b: str) -> str:
    """Return whichever of two fuels produces less carbon dioxide."""
    ia, ib = CO2_RANKING.index(a.lower()), CO2_RANKING.index(b.lower())
    return CO2_RANKING[max(ia, ib)]


if __name__ == "__main__":
    for metal in ("zinc", "lead", "aluminium", "copper", "sodium"):
        print(reaction_note(metal), "| reacts with water:", reacts_with_water(metal))
    print(hydrogen_test(squeaky_pop=True, condensation_in_tube=True))
    print("acidic at pH 3:", is_acidic(3))
    print("made for plastics:", uses_for("plastics"))
    print("cleaner of coal vs natural gas:", cleaner_fuel("coal", "natural gas"))
