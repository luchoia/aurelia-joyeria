"""Prompts de generación (texto en inglés para el modelo)."""

SCENE = (
    "Luxury fine-jewellery editorial campaign photograph, 16:9 landscape, photographed with a medium-format camera and "
    "a 100mm lens at f/8, camera at table height looking straight at the side of the hand. "
    "A slender woman's LEFT forearm and hand rest relaxed on a honed cream travertine tabletop. The forearm enters from "
    "the left edge of the frame at mid height and lies horizontally across the left 40% of the frame; the wrist is at "
    "about 22-33% from the left edge; the back of the hand faces the camera and rises slightly; the four long fingers "
    "extend to the right, gently curved downward, fingertips resting on the stone at about 75-86% from the left edge. "
    "The far edge of the tabletop is a straight horizontal line at about 49% of the frame height. Behind it is a softly "
    "lit warm beige plaster wall with a gentle diagonal gradient of warm sunlight. Warm late-morning sunlight from the "
    "upper left casts soft natural contact shadows of the hand on the stone. Natural light-medium skin with fine "
    "realistic texture, nude almond-shaped manicure. Calm, minimal, premium, photorealistic, tack-sharp, no text, no logo."
)

JEWELLERY = (
    "She wears exactly four bracelets stacked on the wrist, spaced slightly apart from forearm toward hand, each seen "
    "as a vertical band around the wrist: "
    "(1) a yellow gold paperclip chain bracelet of elongated oval links whose front faces are pave-set with small diamonds; "
    "(2) a yellow gold station bracelet of pave oval links with two four-prong round brilliant diamonds set along it; "
    "(3) a slim mirror-polished yellow gold oval hinged bangle with one small diamond-set cylindrical collar near the top; "
    "(4) a white gold hinged bangle, slightly wider, set across its upper arch with three tight rows of micro-pave diamonds "
    "(this one is closest to the hand). "
    "She wears exactly six rings: "
    "on the INDEX finger base a yellow gold solitaire with a bright high-set oval diamond; "
    "on the MIDDLE finger base a white gold crown four-prong round brilliant solitaire; "
    "on the RING finger base two stacked thin bands side by side, one yellow gold diamond band and one white gold diamond band; "
    "on the LITTLE finger base a petite yellow gold solitaire on a slender pave band; "
    "on the MIDDLE finger between the first and second knuckle a yellow gold arc ring with a small solitaire and diamond shoulders; "
    "on the RING finger above the second knuckle a slim plain yellow gold midi ring with one tiny diamond. "
    "The thumb is tucked under the hand and not visible. Diamonds sparkle with small crisp highlights."
)

DAY_FULL = SCENE + " " + JEWELLERY

NIGHT_EDIT = (
    "Relight and restage this exact photograph as an evening scene in an intimate dim cocktail lounge. Keep the hand, "
    "forearm, every piece of jewellery, the pose, the camera, the framing and every contour EXACTLY the same pixel for "
    "pixel; do not move, resize, add or remove anything on the hand. Replace the plaster wall with a dark, out-of-focus "
    "lounge interior: deep burgundy velvet banquettes, dark wood panelling, a back bar with bottles, warm amber candle "
    "bokeh and small practical lamps. Replace the cream travertine with a polished dark burgundy-brown stone tabletop "
    "with subtle mineral veining and soft reflections, its far edge at the same height. Warm low-key light from the "
    "front-left gives the skin a warm glow and makes the gold and diamonds sparkle. Same photographic quality."
)

BARE_EDIT = (
    "Remove ALL jewellery from this photograph: every bracelet and every ring. Where each piece was, reconstruct "
    "natural continuous skin with the same tone, texture, pores and lighting, and remove the shadows and reflections the "
    "jewellery cast on the skin and on the table. Keep EVERYTHING else exactly identical pixel for pixel: the hand, "
    "fingers, nails, pose, background, table, lighting, colour and framing. Do not move or resize anything."
)
