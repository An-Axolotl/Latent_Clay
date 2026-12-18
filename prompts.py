"""Shared evaluation prompts for both prototypes (cylinder-map diffusion and TRELLIS)."""

# The user's three reference prompts (+ explicit variants of the rock reference photo)
REFS = [
    "natural rock marble vase",
    "soft spiral tall slender vase",
    "flared heavy bottomed vase",
    "white carved flat pebble stone vase",
    "charcoal chiselled flat rock vase",
]

# One prompt per vase in the collage reference (row by row, left to right)
COLLAGE = [
    "yellow and orange mottled glaze teardrop vase with a long neck",
    "pale blue mottled celadon teardrop vase with a narrow neck",
    "glossy white long-necked bottle vase",
    "reddish brown streaky flame glaze teardrop vase",
    "black ginger jar with horizontal throwing lines",
    "dark bronze metallic lustre teardrop bottle vase",
    "white with pink blush long-necked pear vase",
    "speckled teal grey ovoid vase with a narrow neck",
    "glossy white ovoid vase with a short neck",
    "pale blue ovoid vase with fine vertical ribs",
    "copper and blue iridescent raku teardrop vase",
    "white and grey cylindrical vase with horizontal stripes",
    "red barrel vase with fine horizontal lines",
    "black metallic lustre bud vase with a narrow neck",
    "pale celadon crackle glaze round squat vase",
    "pale blue wheel-thrown tall bottle vase with throwing lines",
    "black ovoid vase with white dots",
    "brown and cream horizontally striped pear vase",
    "white ovoid vase with black ink splatter at the base",
    "red wheel-thrown ovoid vase with fine horizontal ridges",
    "white tall ovoid vase with fine horizontal ridges",
    "rust copper raku crackle pear vase",
]

# Openwork / 3D-print references added later (spiral prints, tulip lattice, lattice collection, calla fold, fiverr set)
NEW = [
    "teal 3D printed tall vase with swept fins",
    "orange criss-cross spiral lattice vase with a solid swoosh",
    "white organic lattice tulip vase with a petal rim",
    "fine diamond lattice gourd vase",
    "white bell vase with round holes",
    "tall tapered cone vase with diamond holes",
    "large-cell lattice ovoid vase",
    "white sphere orb with round holes",
    "white folded petal calla lily vase",
    "green low-poly faceted vase",
    "yellow low-poly pot",
    "cream vase with leaf-shaped cut-outs",
    "lilac asymmetric organic vase with a slanted opening",
    "green stacked cone vase",
    "grey cylinder vase with a blue interior",
    "pink orb vase with a short neck",
    "white spiky star vase",
    "white square grid lattice vase",
    "white voronoi openwork vase",
]

ALL = REFS + COLLAGE + NEW

# v3 (outer shell, period forms, motif lattices, symmetric holes, fins), added after the 46 above
NEW3 = [
    "ancient Greek black-figure amphora with two handles",
    "Greek red-figure calyx krater",
    "Greek hydria with three handles",
    "Greek oinochoe jug with a trefoil mouth",
    "white lily vase with petals wrapping an inner vase",
    "white calla lily wrap vase",
    "Ming blue and white meiping vase",
    "Chinese blue and white moon flask",
    "oxblood red gu vase",
    "vase with a hexagonal honeycomb outer cage",
    "white vase with triangle cut-outs",
    "vase with rows of star cut-outs",
    "vase with wavy curved slots",
    "teal 3D printed vase with bold swept fins",
    "white tulip vase with a petal rim flaring outwards",
    "white symmetric voronoi openwork vase",
    "blue and white ginger jar with lug handles",
    "Roman terracotta amphora with two handles",
    "black-figure kantharos with tall handles",
    "Roman glass unguentarium",
    "Chinese celadon crackle pear-shaped vase with a flared mouth",
    "jun ware square cong vase",
    "vase with fish-scale openwork",
    "famille rose porcelain baluster vase",
]
ALL3 = ALL + NEW3


# r4: origami paper, layered flowing lines, rectangular window slabs, raised relief textures (Dec 17 refs)
NEW4 = [
    "white origami pleated paper lantern vase with a zigzag rim",
    "tall white origami pleated vase flaring at the top",
    "squat white diamond pleated origami vase",
    "sage green and yellow ombre vase with a layered wave texture",
    "cream and charcoal two-tone teardrop vase with flowing layered lines",
    "white rectangular slab vase with a see-through window and concentric rectangular ridges",
    "flat square cream vase with a square window and a round neck",
    "cream vase with a raised criss-cross diamond relief",
    "white honeycomb textured round vase",
    "white melon-lobed vase",
    "fine vertical ribbed cream bottle vase",
    "matte charcoal tall bottle vase",
    "white ovoid vase with swept raised lines",
    "grey cylinder vase with raised stars",
    "cream fluted bottle vase with added swept grooves on top",
    "sage green melon-lobed vase with embossed hexagons",
]
ALL4 = ALL3 + NEW4
