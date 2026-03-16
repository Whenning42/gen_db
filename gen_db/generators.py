import itertools

import numpy as np

from gen_db.generation import Distribution


class PostalCodes(Distribution):
    def __init__(self):
        pass

    def sample(self, n: int):
        return np.random.choice(np.arange(n), n, replace=False)


class CombinatorialNames(Distribution):
    """Sample with replacement from a cross-product of word lists."""

    def __init__(self, *word_lists, fmt=None):
        self.pool = list(itertools.product(*word_lists))
        self.fmt = fmt or (lambda parts: " ".join(parts))

    def sample(self, n: int):
        chosen = np.random.choice(len(self.pool), size=n, replace=True)
        return np.array([self.fmt(self.pool[i]) for i in chosen])


# fmt: off
CITY_PREFIXES = [
    "Spring", "Oak", "Cedar", "River", "Lake", "Pine", "Stone", "Fair",
    "Green", "Silver", "Red", "Shadow", "Clear", "Iron", "Maple", "Willow",
    "Eagle", "Fox", "Elk", "Ash", "Bright", "Crow", "Deer", "Frost",
    "Gold", "Hawk", "Ivy", "Mill", "North", "Sage", "Sand", "Storm",
    "West", "Wolf", "Briar", "Copper", "Drift", "Glen", "Hollow", "Flint",
]
CITY_SUFFIXES = [
    "ville", "town", "field", "ford", "burg", "dale", "wood", "port",
    "view", "land", "mont", "creek", "ridge", "haven", "bridge", "stead",
    "falls", "worth", "grove", "crest", "spring",
]

COMPANY_MODS = [
    "Apex", "Nova", "Core", "Prime", "Omni", "Vex", "Neo", "Ultra",
    "Vertex", "Quantum", "Cryo", "Aether", "Helix", "Flux", "Slate",
    "Forge", "Pulse", "Stratos", "Zenith", "Ionic",
]
COMPANY_NOUNS = [
    "Tech", "Dyne", "Corp", "Sys", "Labs", "Works", "Gen", "Logic",
    "Wave", "Link", "Grid", "Arc", "Ware", "Net", "Soft", "Data",
    "Mind", "Forge", "Bit", "Stack",
]
COMPANY_SUFFIXES = ["", " Inc", " Co", " Ltd", " Group", " Solutions"]

FIRST_NAMES = [
    "James", "Mary", "John", "Sarah", "Robert", "Linda", "David", "Karen",
    "Michael", "Susan", "Daniel", "Laura", "Thomas", "Emily", "Joseph",
    "Anna", "Charles", "Grace", "Henry", "Claire", "George", "Helen",
    "Edward", "Alice", "Arthur", "Ruth", "Frank", "Rose", "Jack", "Nora",
    "William", "Emma", "Oliver", "Sophia", "Benjamin", "Chloe", "Samuel",
    "Lily", "Nathan", "Ella", "Peter", "Mia", "Simon", "Ivy", "Oscar",
    "Hazel", "Leo", "Violet", "Felix", "Ruby",
]
LAST_NAMES = [
    "Smith", "Jones", "Brown", "Clark", "Hall", "Young", "King", "Wright",
    "Scott", "Adams", "Baker", "Carter", "Davis", "Evans", "Green",
    "Harris", "Lewis", "Moore", "Reed", "Stone", "Taylor", "Walker",
    "Ward", "Bell", "Cole", "Ford", "Grant", "Hart", "Lane", "Ross",
    "Miles", "Dunn", "Blake", "Price", "Wells", "Fox", "Hunt", "Marsh",
    "Hale", "Cross", "Frost", "Drake", "Payne", "Nash", "Owen", "Barton",
    "Holt", "Pearce", "Gibbs", "Watts",
]

STREET_NUMBERS = [str(i) for i in range(1, 1001)]
STREET_NAMES = [
    "Main", "Oak", "Pine", "Maple", "Cedar", "Elm", "Park", "Lake",
    "Hill", "River", "Spring", "Walnut", "Cherry", "Birch", "Willow",
    "Sunset", "Highland", "Forest", "Valley", "Ridge",
]
STREET_TYPES = ["St", "Ave", "Blvd", "Dr", "Ln", "Rd", "Way", "Ct", "Pl"]
STREET_DIRS = ["", "N", "S", "E", "W"]

HOBBIES = [
    "Hiking", "Painting", "Chess", "Gardening", "Photography", "Cycling",
    "Cooking", "Reading", "Fishing", "Yoga", "Woodworking", "Running",
    "Knitting", "Gaming", "Surfing", "Archery", "Pottery", "Dancing",
    "Birdwatching", "Climbing",
]

PRODUCT_CATEGORIES = [
    "Electronics", "Clothing", "Furniture", "Food", "Tools", "Toys",
    "Books", "Sports", "Automotive", "Health",
]

PRODUCT_ADJS = [
    "Ultra", "Pro", "Mega", "Prime", "Swift", "Eco", "Smart", "Flex",
    "Turbo", "Max", "Lite", "Nova", "Vivid", "Pure", "Bold",
    "Silk", "Weave", "Blend", "Glaze", "Matte", "Linen", "Frost",
    "Fizz", "Buzz", "Zest", "Glow", "Crisp", "Bloom", "Flash", "Drift",
]
PRODUCT_NOUNS = [
    "Widget", "Gadget", "Cell", "Disc", "Core", "Coil", "Ring", "Pad",
    "Band", "Cube", "Chip", "Link", "Sync", "Pulse", "Pixel", "Node",
    "Paste", "Crystal", "Pen", "Stick", "Rack", "Brush", "Clasp", "Spool",
    "Crate", "Jar", "Pouch", "Sheet", "Bolt", "Tile", "Cap",
]
# fmt: on


CityNames = CombinatorialNames(
    CITY_PREFIXES,
    CITY_SUFFIXES,
    fmt=lambda p: p[0] + p[1],
)

CompanyNames = CombinatorialNames(
    COMPANY_MODS,
    COMPANY_NOUNS,
    COMPANY_SUFFIXES,
    fmt=lambda p: f"{p[0]}{p[1]}{p[2]}",
)

PersonNames = CombinatorialNames(
    FIRST_NAMES,
    LAST_NAMES,
    fmt=lambda p: f"{p[0]} {p[1]}",
)

StreetAddresses = CombinatorialNames(
    STREET_NUMBERS,
    STREET_DIRS,
    STREET_NAMES,
    STREET_TYPES,
    fmt=lambda p: f"{p[0]} {p[1]} {p[2]} {p[3]}".replace("  ", " "),
)

ProductNames = CombinatorialNames(
    PRODUCT_ADJS,
    PRODUCT_NOUNS,
    fmt=lambda p: f"{p[0]} {p[1]}",
)
