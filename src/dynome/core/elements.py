"""Element data: atomic number, standard atomic weight (Da) and van der Waals radius (nm)."""
from __future__ import annotations

# symbol: (atomic number, mass in Da, radius in nm used for surface area).
# Radii are van der Waals (Bondi) values; Na, Mg, K, Ca and Cl use ionic radii, since those
# elements appear in biomolecular systems as ions.
_DATA = {
    "H": (1, 1.007947, 0.120), "D": (1, 2.014102, 0.120), "He": (2, 4.003, 0.140),
    "Li": (3, 6.9412, 0.182), "Be": (4, 9.0121823, 0.153), "B": (5, 10.8117, 0.192),
    "C": (6, 12.01078, 0.170), "N": (7, 14.00672, 0.155), "O": (8, 15.99943, 0.152),
    "F": (9, 18.99840325, 0.147), "Ne": (10, 20.17976, 0.154), "Na": (11, 22.989769282, 0.102),
    "Mg": (12, 24.30506, 0.086), "Al": (13, 26.98153868, 0.184), "Si": (14, 28.08553, 0.210),
    "P": (15, 30.9737622, 0.180), "S": (16, 32.0655, 0.180), "Cl": (17, 35.4532, 0.181),
    "Ar": (18, 39.9481, 0.188), "K": (19, 39.09831, 0.138), "Ca": (20, 40.0784, 0.114),
    "Sc": (21, 44.9559126, 0.211), "Ti": (22, 47.8671, 0.200), "V": (23, 50.94151, 0.200),
    "Cr": (24, 51.99616, 0.200), "Mn": (25, 54.9380455, 0.200), "Fe": (26, 55.8452, 0.200),
    "Co": (27, 58.9331955, 0.200), "Ni": (28, 58.69342, 0.163), "Cu": (29, 63.5463, 0.140),
    "Zn": (30, 65.4094, 0.139), "Ga": (31, 69.7231, 0.187), "Ge": (32, 72.641, 0.211),
    "As": (33, 74.921602, 0.185), "Se": (34, 78.963, 0.190), "Br": (35, 79.9041, 0.185),
    "Kr": (36, 83.7982, 0.202), "Rb": (37, 85.46783, 0.303), "Sr": (38, 87.621, 0.249),
    "Y": (39, 88.905852, 0.200), "Zr": (40, 91.2242, 0.200), "Nb": (41, 92.906382, 0.200),
    "Mo": (42, 95.942, 0.200), "Ru": (44, 101.072, 0.200), "Rh": (45, 102.905502, 0.200),
    "Pd": (46, 106.421, 0.163), "Ag": (47, 107.86822, 0.172), "Cd": (48, 112.4118, 0.158),
    "In": (49, 114.8183, 0.193), "Sn": (50, 118.7107, 0.217), "Sb": (51, 121.7601, 0.206),
    "Te": (52, 127.603, 0.206), "I": (53, 126.904473, 0.198), "Xe": (54, 131.2936, 0.216),
    "Cs": (55, 132.90545192, 0.343), "Ba": (56, 137.3277, 0.268), "W": (74, 183.841, 0.200),
    "Pt": (78, 195.0849, 0.175), "Au": (79, 196.9665694, 0.166), "Hg": (80, 200.592, 0.155),
    "Pb": (82, 207.21, 0.202), "U": (92, 238.028913, 0.186),
}
_UNKNOWN = (0, 0.0, 0.200)


class Element:
    """A chemical element. Compare by symbol; ``Element.get('C')`` returns a shared instance."""

    __slots__ = ("symbol", "number", "mass", "radius")
    _cache: dict[str, "Element"] = {}

    def __init__(self, symbol: str):
        self.symbol = symbol
        self.number, self.mass, self.radius = _DATA.get(symbol, _UNKNOWN)

    @classmethod
    def get(cls, symbol: str) -> "Element":
        symbol = normalize_symbol(symbol)
        if symbol not in cls._cache:
            cls._cache[symbol] = cls(symbol)
        return cls._cache[symbol]

    def __repr__(self) -> str:
        return f"Element({self.symbol!r})"

    def __eq__(self, other) -> bool:
        return isinstance(other, Element) and other.symbol == self.symbol

    def __hash__(self) -> int:
        return hash(self.symbol)


def normalize_symbol(symbol: str) -> str:
    symbol = (symbol or "").strip()
    return symbol[:1].upper() + symbol[1:].lower() if symbol else ""


def guess_symbol(atom_name: str, resname: str = "") -> str:
    """Infer an element symbol from a PDB atom name when the element column is blank."""
    name = "".join(c for c in atom_name if c.isalpha())
    if not name:
        return ""
    two = normalize_symbol(name[:2])
    # In biomolecular residues a leading C/N/O/H/S/P is the element (CA is carbon, not calcium).
    if two in _DATA and two == normalize_symbol(resname) :
        return two  # ions such as NA, CL, MG, ZN, CA in a residue of the same name
    one = name[0].upper()
    if one in _DATA:
        return one
    return two if two in _DATA else ""


def mass(symbol: str) -> float:
    return _DATA.get(symbol, _UNKNOWN)[1]


def radius(symbol: str) -> float:
    return _DATA.get(symbol, _UNKNOWN)[2]
