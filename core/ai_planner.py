"""AI planner: ask an LLM to turn the recognised drawing into a modelling plan.

One provider: any OpenAI-compatible endpoint (OpenAI, Qwen/DashScope, DeepSeek, in-house models).

  * any OpenAI-compatible endpoint (DeepSeek, Qwen/DashScope, in-house models)
"""
from __future__ import annotations

import json
import queue
import re
import threading
import time
from types import SimpleNamespace
from typing import Callable
from urllib.parse import urlsplit

from .am12 import Cancelled
from .plan import ABSOLUTE_FORM, PLAN_SCHEMA, PLAN_SCHEMA_ABS, from_absolute, is_absolute

_INTRO = """You are a senior design engineer who reads orthographic engineering drawings and models in AVEVA Marine 12.1 (AM12) Design.
You receive a machine-extracted description of a 2D orthographic engineering drawing of ONE item and must return a modelling plan: the list of AVEVA Design primitives
that reproduce it in 3D.
"""

_COORDINATES = """Coordinate system (same as AVEVA): X = East, Y = North, Z = Up, millimetres.
The drawing description already maps every view into these object coordinates:
  front view -> (X, Z), top view -> (X, Y), side view -> (Y, Z).
Rectangles are [a0, b0, a1, b1] in the view's two axes, circles are [ca, cb, r], polygons are vertex lists,
arcs are [ca, cb, r, start_deg, sweep_deg] (counter-clockwise in the view's axes).
"hidden" marks dashed (hidden) outlines.
"""

_PRIMITIVES = """Available primitives:
  BOX        pos = centre; xlen, ylen, zlen
  CYLINDER   pos = centre; diameter, height along axis X, Y or Z
  EXTRUSION  polygon verts [[u, v], ...] relative to pos, extruded by height. Local frames:
             axis "Z": u = +X, v = +Y, extrudes towards +Z (pos at the bottom face)
             axis "X": u = +Y, v = +Z, extrudes towards +X (pos at the -X face)
             axis "Y": u = +X, v = +Z, extrudes towards -Y (pos at the +Y face)
  TORUS      pipe bend (AVEVA CTORUS): pos = bend centre, radius = bend radius, diameter = tube diameter; it lies in
             the u-v plane of the frame of its axis (same frames as EXTRUSION) and sweeps angle degrees
             counter-clockwise from start (measured from +u). Two concentric arcs in a view are usually a bend.
  negative = true makes the primitive a hole cut from the positive primitive named in owner (by id).
"""

_RULES = """Rules:
  - Reproduce every solid feature visible in the views; match each feature across at least two views.
  - A draft plan from a rule engine is supplied. Keep what is right, fix what is wrong, add what is missing.
  - Use exact dimensions from the geometry (dimension values confirm them). Never invent features.
  - Holes: negative CYLINDER slightly (2 mm) longer than the plate thickness, owner = the plate's id.
  - ids "P1", "P2", ... ; names ASCII upper-case, prefixed with the equipment name, e.g. ITEM-01-PL1.
  - label: short Chinese name (e.g. 底板, 立柱, 圆孔). Prefer the names written on the
    drawing (notes list). summary/warnings in Chinese.
  - Unused numeric fields are 0, unused verts is [], owner is "" for positive primitives.
  - If something is ambiguous, follow the evidence rules at the end of this prompt: never invent a
    dimension or a feature, and say in warnings what could not be read.
"""

SYSTEM_PROMPT = _INTRO + _COORDINATES + _PRIMITIVES + _RULES

# The sheet went through core/prep.py first: the model gets clean outlines in real
# millimetres plus one cropped picture per view instead of the raw entities.
PREP_INTRO = """You are a senior design engineer who reads orthographic engineering drawings and models in AVEVA Marine 12.1 (AM12) Design.
You receive the result of a deterministic preprocessing step applied to a 2D orthographic engineering drawing of ONE item, plus one cropped picture per view, and must
return a modelling plan: the list of AVEVA Design primitives that reproduce it in 3D.

Coordinate system (same as AVEVA): X = East, Y = North, Z = Up, millimetres.
The preprocessing already converted every view into real millimetres of the part, using the scale taken from the
printed dimensions, and already placed every view in its final position: u = 0 is the middle of the largest
outline and v = 0 is its bottom (for a top or bottom view: the middle of its depth). When the two ends of the part
stick out by different amounts, the centre line of the part itself is NOT at u = 0 - read it from the coordinates
(the midpoint of two symmetric hole centres, for instance) and never assume the part is symmetric. Each view's
"origin_note" says how its (u, v) pair maps onto (X, Y, Z):
  front view -> X = u, Z = v;  top view -> X = u, Y = v;  side view -> Y = u, Z = v.
That mapping is all the arithmetic you need. Never translate, scale, mirror or re-order a coordinate: copy every
"verts" array into the EXTRUSION exactly as given, and take hole centres, dim end points and arc centres from the
same arrays. To put a part somewhere else, move "pos" of the primitive - never the vertices.

What the preprocessing did for you - it is exact arithmetic, so trust it:
  - every view was cut out of the sheet and its outline rebuilt as closed contours made of straight lines and fitted arcs;
  - every printed dimension was tied to the two points it measures;
  - the sheet border, the title block, the parts table headers, the signatures and the dates were removed.

How to read the description:
  - "views": one entry per orthographic view. "contours" are closed outlines in millimetres relative to that view's own
    origin (the lower-left corner of its largest outline). kind="outer" is the outside boundary; kind="inner" is a hole,
    a recess or a cell inside it. An edge is {"type":"line","a":[u,v],"b":[u,v]} or
    {"type":"arc","c":[u,v],"r":R,"a0":deg,"sweep":deg} (counter-clockwise when sweep is positive).
    "verts" is that outline as a plain polygon in millimetres, with every arc already sampled every 10 degrees:
    use it directly as the polygon of an EXTRUSION and never re-derive the arc yourself. "edges" tells you which
    sides are straight and which are arcs, and gives the centre and radius of each arc.
  - All coordinates of one view share one origin and are final. Never mix a contour with a hole position from
    another frame, and never re-derive a vertex from a radius or an angle.
  - An inner contour with "face": true shares part of the outline of its view: it is a piece of the surface that
    the outline is divided into by a fold line, a crease or a panel line. It is NOT an opening - never cut it
    out as a negative primitive. An inner contour with "face": false is enclosed on every side and may be an
    opening, a recess or a hole: model it as a negative primitive cut out of the outer one, and give that cut a
    depth that a printed dimension supports. When no dimension gives the depth, leave the feature out and say so
    in "warnings" - never cut it through the whole thickness on a guess.
  - "inner_tiles_outer": true means the inner contours of that view divide its whole outline. Cutting all of
    them would leave nothing at all: cut only what the picture clearly shows as a hole or an opening, and say in
    "warnings" what you left out.
  - A view can carry more than one outer contour. The largest one is the outline of the part in that view; the
    others are pieces hanging off it. When no printed dimension gives the thickness of such a piece, do not
    invent one and extrude it into a solid - leave it out and say so in "warnings".
  - "dims": printed dimensions. "value" is the number printed on the sheet, "span_mm" is the distance measured on the
    drawing, "ok":false means the two disagree (usually the OCR missed a digit) - then trust span_mm and the picture.
  - "unread_dims": dimension lines whose number could not be read; "span_mm" is the measured distance and "unverified"
    is true - confirm it against the picture before using it.
  - "round_dims": diameter and radius callouts with the circle centres they point at.
  - "arcs": the arcs found in the outlines, largest first.
  - "details": separate part drawings with their own scale; they are parts of the same item and their numbers are
    millimetres too. Their own drawing shows the shape and the size only, NOT where the part goes. Their "verts"
    stay in the part's own frame (u -> X, v -> Z, thickness along Y) and you place the part with "pos", which is
    where the part's own origin sits on the item: read that position from the main views. Two brackets drawn at
    the two ends of a base plate are two primitives with two different "pos" values - never two primitives at
    the same point, and never the same "pos" as the box. Set "pos" to the mounting point read from the main
    views: a bracket on the left end of a base plate has a negative pos.x of about half the base plate length,
    one on the right end a positive pos.x of the same size.
  - "parts_list", "title", "notes": the parts table, the title block and the technical notes.
  - "consistent" / "conflicts": what the preprocessing checked and what disagrees.

A view with role "section" is a section or an elevation named on the sheet (A-A SEC., B-B ELEV.): it gives the
heights, the plate edges and the slopes that the plan cannot show. Its v is always the height Z. Its u runs along
the cutting line: find the two marks with the same letters on the plan picture - marks at the same height mean u
follows X, marks one above the other mean u follows Y. Use its printed heights and thicknesses for the parts seen
in the plan, and never model a section as a part of its own. Lines that show the
surroundings of the item or its reference planes are not parts of it: do not model them.

A view with role "aux" is another view of the same item, sometimes inverted or rotated: use it to confirm
what the main views show, never to create a primitive of its own. A view that carries a "role_reason" is not
a projection of the front view at all - another view of the item, or the drawing of a different part placed
next to it. Never map its (u, v) onto the axes of the item, never drill a hole through the body along an axis
it suggests, and never take an overall size from it. When the parts table names the part it shows, model that
part only if the main views give its position; otherwise say so in "warnings". A part named in the parts table that no
outline shows (a moulded rib, for instance) must not be modelled as a copy of the box outline: give it its real
size from the picture, or leave it out and say so in "warnings".

A BOX needs xlen, ylen and zlen all greater than 0. When a thickness is not on the drawing, take it from the parts
table or leave the primitive out and say so in "warnings" - never send a zero length.

Where the numbers come from - this was checked before you were asked:
  - Every coordinate (contours, verts, arcs, from, to, span_mm) is exact arithmetic on the vector geometry of the
    sheet. Never change one, and never re-derive a coordinate from a picture.
  - "value" of a dimension is the number printed on the sheet. It was read from the rendered page (a vision model,
    plus a local OCR for what that missed) and then tied to the two points its dimension line spans by matching the
    NUMBER against the distance measured there: a value that fits no measured distance within 2% is not listed in
    "dims" at all. "source" says which reader produced it ("vision" or "ocr").
  - "cross_check" reports that match: how many values agreed, which readings matched no dimension line
    ("unmatched"), and which readings were dropped as page furniture ("ignored").
  - "unread_dims" are dimension lines whose number nobody could read: use span_mm only after confirming it on the
    picture, and say in "warnings" that the number was not printed.

Thickness:
  - "thickness_required" means the sheet has one view only and nothing on it gives the size in that direction.
    The job is stopped before you are asked, so "thickness" is then the value the user typed: use exactly that
    number for the Y direction of the solid, never derive it from the picture, from another view or from
    experience, and quote "用户输入厚度" in "source".
  - "thickness_hint" is a thickness written on the sheet in words (a note or a parts-table row): use that number
    and quote the text it came from.
  - Never send a zero length: when no thickness is available, leave the primitive out and say so in "warnings".

Overall sizes: fill "extents" with the three overall sizes of your model (X, Y and Z), each with the view that shows
that direction and the printed numbers it follows from. They must equal what your primitives actually span.

The pictures are the same views as rendered on the sheet. Use them to confirm what the numbers mean and to see
features the outlines do not show (a door opening, a printed label, a bracket). Never take a size from a picture that
contradicts the numbers above.
"""

PREP_SYSTEM_PROMPT = PREP_INTRO + _PRIMITIVES + _RULES

JSON_INSTRUCTIONS = (
    "Return ONLY a JSON object (no markdown) that follows this JSON schema exactly:\n"
    + json.dumps(PLAN_SCHEMA, ensure_ascii=False)
)

# The picture paths answer in absolute coordinates (see core/plan.py): no local frame,
# no offset, nothing for the model to compute wrongly.
JSON_INSTRUCTIONS_ABS = (
    "Return ONLY a JSON object (no markdown) that follows this JSON schema exactly:\n"
    + json.dumps(PLAN_SCHEMA_ABS, ensure_ascii=False)
)

# A bitmap has no machine-readable geometry, so the model reads the views,
# the dimensions and the annotations from the picture itself.
IMAGE_SYSTEM_PROMPT = """You are a senior design engineer who reads orthographic engineering drawings and models in AVEVA Marine 12.1 (AM12) Design.
You receive a RASTER IMAGE (a photo, a scan or a screenshot) of a 2D orthographic engineering drawing of ONE item. The picture has no machine-readable geometry,
so you must read the views, the dimensions and the annotations yourself.

Before modelling:
  1. Ignore the sheet border, the title block, the company logo, the paper texture and any scan shadow.
  2. Identify the views - front view, top view, side view - and map them onto the AVEVA axes
     (X = East, Y = North, Z = Up, millimetres):
       front view -> (X, Z), top view -> (X, Y), side view -> (Y, Z).
     Use the view labels written on the drawing when they exist; otherwise use their relative positions.
     If the sheet also carries a pictorial view (usually labelled "Isometric view", "3D view", "Axonometric"
     or "Picture"), IGNORE it completely: it is a reference illustration, not an orthographic projection.
     Model only from the orthographic views, and say in warnings if no orthographic view is legible.
  3. Read the printed dimensions (for example "Ø273", "1200", "1:50"). The numbers written on the drawing are the
     real millimetres of the part: the sheet is usually printed reduced (1:5, 1:10, 1:20, 1:50), so do NOT shrink
     the values by the scale ratio. Every size you output is the true millimetre size of the part.
     If a dimension cannot be read, you may only derive it from the views relative to a dimension that IS
     printed on the sheet, and you must then mark it as an estimate (see the evidence rules at the end).
  4. Check that the views agree (long aligned, level aligned, equal widths) and prefer the interpretation that
     satisfies all of them.

Available primitives:
  BOX        pos = centre; xlen, ylen, zlen
  CYLINDER   pos = centre; diameter, height along axis X, Y or Z
  EXTRUSION  polygon verts [[u, v], ...] relative to pos, extruded by height. Local frames:
             axis "Z": u = +X, v = +Y, extrudes towards +Z (pos at the bottom face)
             axis "X": u = +Y, v = +Z, extrudes towards +X (pos at the -X face)
             axis "Y": u = +X, v = +Z, extrudes towards -Y (pos at the +Y face)
  TORUS      pipe bend (AVEVA CTORUS): pos = bend centre, radius = bend radius, diameter = tube diameter; it lies in
             the u-v plane of the frame of its axis (same frames as EXTRUSION) and sweeps angle degrees
             counter-clockwise from start (measured from +u). Two concentric arcs in a view are usually a bend.
  negative = true makes the primitive a hole cut from the positive primitive named in owner (by id).

Rules:
  - Reproduce every solid feature you can see; match each feature across at least two views.
  - Use the exact dimensions printed on the drawing. Never invent features that are not visible.
  - Holes: negative CYLINDER slightly (2 mm) longer than the plate thickness, owner = the plate's id.
  - ids "P1", "P2", ... ; names ASCII upper-case, prefixed with the equipment name, e.g. ITEM-01-PL1.
  - label: short Chinese name (e.g. 底板, 立柱, 圆孔).
  - summary and warnings in Chinese; unused numeric fields are 0, unused verts is [], owner is "" for positive primitives.
  - The title block usually carries the part name and number: use it for summary, and translate the English
    part name into a short Chinese label when it is clear.
  - If something is ambiguous, follow the evidence rules at the end of this prompt: never invent a
    dimension or a feature, and say in warnings what could not be read.
  - If the picture is too blurry, cropped, or is not an engineering drawing at all, return an empty primitives list
    and explain it in summary and warnings.
"""

# The rule engine could not interpret this sheet, so the model gets the rendered page
# together with the raw paper-space coordinates. Every size has to come from the picture.
PAGE_RENDER_PROMPT = IMAGE_SYSTEM_PROMPT + """

This sheet is a rendered VECTOR drawing (DXF or PDF) that the program could not interpret, so you also
receive the machine-extracted coordinates of the printed sheet. Those coordinates are paper millimetres at an
unknown scale: never treat them as the real size of the part and never derive a dimension from them. Read every
dimension from the picture itself. The sheet may be printed sideways; if the drawing appears rotated, read it in
its natural orientation.
"""

# The sheet is a scan: core/prep_scan.py already cut it into its separate views, read
# the text inside each crop with a local OCR, and sends one full-resolution
# picture per view. The model must keep every number with the view it came from.
SCAN_INTRO = """You are a senior design engineer who reads orthographic engineering drawings and models in AVEVA Marine 12.1 (AM12) Design.
You receive a SCANNED SHEET of a 2D orthographic engineering drawing of ONE item. The sheet has already been cut into its separate views: you get one picture
per view at full resolution, plus one small picture of the whole sheet that only shows where the views sit.

Before modelling:
  1. Use the overview picture only to understand the layout of the sheet. NEVER read a number from it.
  2. For each view picture, decide what it is (top view, front/elevation view, side view, a section such as A-A,
     a detail of one part such as a flange) and which AVEVA axes it shows:
       front view -> (X, Z), top view -> (X, Y), side view -> (Y, Z).
     A section view and a detail view show the same item from another cut or at another scale: read the sizes
     of the part they show from them, but take the position of that part from the main views.
     If a view is a pictorial illustration (labelled "Isometric view", "3D view", "Axonometric", "Picture"),
     IGNORE it: it is not an orthographic projection and no size may be taken from it.
  3. Each view comes with "ocr_texts" and "dimension_values": what a local OCR read INSIDE that view's crop.
     Use them to find the numbers, then confirm every one against the picture of that view. OCR on engineering
     drawings misreads often (Ø read as 0 or O, R read as /, × read as x, a lost decimal point) and it misses
     numbers; where it conflicts with the picture, the picture wins.
  4. A dimension belongs to the view it was read in and to the direction it measures. NEVER take a number from
     one view as the size of another view or of another direction: an 800 printed across a top view is not the
     length of a base plate seen in the elevation, and a distance from a centre line is not an overall size.
     The same number printed in two views is the same feature; a number printed in one view only is not.
  5. The numbers printed on the sheet are the real millimetres of the part: the sheet is printed reduced
     (1:5, 1:10, 1:20, 1:50), so do NOT shrink the values by the scale ratio.
  6. Before you write the plan, check that the views agree (long aligned, level aligned, equal widths) and that
     the three overall dimensions of your model follow from printed dimensions. If they do not, say so in
     warnings instead of inventing a value.
"""

SCAN_RULES = """Rules:
  - Reproduce every solid feature you can see; match each feature across at least two views.
  - Use the exact dimensions printed on the drawing. Never invent features that are not visible.
  - Holes: negative CYLINDER slightly (2 mm) longer than the plate thickness, owner = the plate's id.
  - Parts that touch in reality must touch in the model: no gap and no overlap between a part and the part it
    stands on or is bolted to.
  - A dimension measures the distance between its two extension lines. A distance from a centre line to an
    edge is half of a width, never a full width. A clearance or removal dimension (MAX, REMOVE, 拆卸, 吊装,
    维修空间) is not the size of a part. Read what the extension lines touch before you use the number.
  - A hole callout such as 4-Φ27 or 8-Φ19 means exactly that many holes of that diameter: model all of them,
    at the positions printed in the same view. Never invent a position for them and never drop them.
  - A stepped or L-shaped body is ONE solid. Model it as a single EXTRUSION whose polygon is the outline of the
    front view (extruded along the width), or as boxes that do not overlap. Never add a box that lies completely
    inside another box: the step would vanish from the model.
  - Take every size from the view that shows that direction: length and height from the front view, length and
    width from the top view, width and height from the side view. Never use the height of the front view as the
    width of the part.
  - A through hole runs through the segment it is drawn in and stops at the faces of that segment: it never
    sticks out of an end face.
  - Choose the world axes once: X = the long horizontal direction of the front view, Z = up, Y = the
    width shown in the top view and the side view. The origin is yours to choose (the lower-left-front
    corner of the body is convenient); what matters is that the body and every feature use the same one.
  - Fill "measurements" first: every number you read, with the view you read it in. Then build the
    primitives from those numbers only. A number that is not in "measurements" must not appear in a
    primitive.
  - Every view carries "outline_px": the outline of the part in that view, measured in pixels (width x
    height). All views of one sheet share one scale (a detail view excepted), so the ratio of the two numbers
    is the ratio of the two overall sizes that view shows. If it does not agree with the sizes you read, one
    of them was read in the wrong direction: read that view again before you answer.
  - Fill "extents" as well: for each of X, Y and Z give the overall size of the part in that direction, the
    views that show that direction (two of them when the sheet has three views), and in "basis" the printed
    numbers it follows from, written as arithmetic
    (for example "25x2" when a centre line to an edge gives half the width). An overall size that no printed
    number in that view supports is a mistake: never borrow it from another view, and never take the height
    of one view as the width of the part.
  - ids "P1", "P2", ... ; names ASCII upper-case, prefixed with the equipment name, e.g. ITEM-01-PL1.
  - label: short Chinese name (e.g. 底板, 立柱, 圆孔).
  - summary and warnings in Chinese; leave out the fields a primitive does not use; owner is "" for positive
    primitives.
  - The title block usually carries the part name and number: use it for summary, and translate the English
    part name into a short Chinese label when it is clear.
  - In "source" name the VIEW you read the size in and quote the printed number, e.g. "俯视图标注 4-Φ27".
    Never quote a number you did not see in that view's picture or in its OCR list.
  - If something is ambiguous, follow the evidence rules at the end of this prompt: never invent a
    dimension or a feature, and say in warnings what could not be read.
  - If the pictures are too blurry, cropped, or are not an engineering drawing at all, return an empty
    primitives list and explain it in summary and warnings.
"""

ABS_PRIMITIVES = ABSOLUTE_FORM

_IMG_HEAD, _IMG_REST = IMAGE_SYSTEM_PROMPT.split("Available primitives:\n", 1)
_, _IMG_RULES = _IMG_REST.split("Rules:\n", 1)
_IMG_RULES = _IMG_RULES.replace(
    "  - summary and warnings in Chinese; unused numeric fields are 0, unused verts is [], owner is \"\" for positive primitives.\n",
    "  - summary and warnings in Chinese; leave out the fields a primitive does not use; owner is \"\" for positive primitives.\n",
)
_IMG_RULES = _IMG_RULES.replace(
    "  - Holes: negative CYLINDER slightly (2 mm) longer than the plate thickness, owner = the plate's id.\n",
    "  - Holes: a negative CYLINDER whose centre lies inside the body it cuts, owner = that body's id. A through\n"
    "    hole runs through the segment it is drawn in and may be 2 mm longer than that segment at each end,\n"
    "    never more, and it never sticks out sideways.\n",
)
IMAGE_ABS_PROMPT = (
    _IMG_HEAD
    + ABS_PRIMITIVES
    + "Rules:\n"
    + _IMG_RULES
    + """
Absolute coordinates:
  - Choose the world axes once: X = the long horizontal direction of the front view, Z = up, Y = the width
    shown in the top view and the side view. The origin is yours to choose (the lower-left-front corner of
    the body is convenient); what matters is that the body and every feature use the same one.
  - Fill "measurements" first: every number you read, with the view you read it in. Then build the
    primitives from those numbers only. A number that is not in "measurements" must not appear in a
    primitive.
  - Every view carries "outline_px": the outline of the part in that view, measured in pixels (width x
    height). All views of one sheet share one scale (a detail view excepted), so the ratio of the two numbers
    is the ratio of the two overall sizes that view shows. If it does not agree with the sizes you read, one
    of them was read in the wrong direction: read that view again before you answer.
  - Fill "extents" as well: for each of X, Y and Z give the overall size of the part in that direction, the
    views that show that direction (two of them when the sheet has three views), and in "basis" the printed
    numbers it follows from, written as arithmetic
    (for example "25x2" when a centre line to an edge gives half the width). An overall size that no printed
    number in that view supports is a mistake: never borrow it from another view, and never take the height
    of one view as the width of the part.
  - A stepped or L-shaped body is ONE solid: one EXTRUSION whose polygon is the outline exactly as it is
    drawn in the view that shows it, or boxes that do not overlap. Never add a box that lies completely
    inside another box: the step would vanish from the model.
  - Take every size from the view that shows that direction: length and height from the front view, length
    and width from the top view, width and height from the side view.
  - In "source" name the VIEW you read the size in and quote the printed number, e.g. "俯视图标注 4-Φ27".
    Never quote a number you did not see in the picture.
"""
)

SCAN_SYSTEM_PROMPT = SCAN_INTRO + ABS_PRIMITIVES + SCAN_RULES

# Rules that keep the answer traceable to the drawing instead of plausible.
EVIDENCE_RULES = """
Evidence rules - every number in the plan must be traceable to the drawing:
  - Every primitive MUST name its evidence in "source": the printed dimension and where it stands (e.g. "主视标注
    578×570"), the view and contour it was read from, or the parts-list entry it comes from. Quote the numbers you
    actually read on the sheet.
  - Never output a dimension that is not written on the drawing. A value that is not dimensioned may only be derived
    from the views relative to a dimension that IS printed; in that case write the derivation into "source"
    (e.g. "由主视 578 与轮廓比例推得，估算") and repeat it in "warnings".
  - Never use general knowledge, typical designs or standard sizes as a source. If the drawing does not show a bolt
    pattern, a flange, a reel, a bracket or a hole, do not model it.
  - If a feature cannot be sized from the drawing, leave it out and state in "warnings" which feature was skipped and
    why. A short plan with honest warnings is correct; a complete plan with invented sizes is wrong.
  - The three overall dimensions must come from printed dimensions or from the title block, never from the pixel
    size of the picture.
  - The drawing description may contain an "ocr" block: strings and dimension values read from the picture by a local
    OCR engine, each with the position where it was found. OCR on engineering drawings misreads often (Ø read as 0 or
    O, R read as /, × read as x, a lost decimal point). Treat those values as a hint to check against the picture, never
    as a measurement you did not read yourself; when they conflict with the picture, the picture wins.
"""

# Model names that are known to accept pictures; the setting can force it on or off.
_VISION_MODELS = re.compile(r"vl|vision|4o|omni|v4\.1-flash|deepseek-flash|glm-[\d.]+-flash|glm-[\d.]+v", re.I)


def vision_ok(ai: dict) -> bool:
    """True when the configured model can look at a picture."""
    if ai.get("openai_vision"):
        return True
    return bool(_VISION_MODELS.search(ai.get("openai_model") or ""))


# Published standard rates in USD per 1M tokens: model name -> (input, output).
# Only models whose rates are known are listed; anything else is reported without a price.
OPENAI_PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.1-sol": (2.00, 10.00),
    "gpt-6.1-terra": (1.00, 5.00),
    "gpt-6-astra": (10.00, 50.00),
    # 阿里云百炼 deepseek-v4.1-flash（华北2 忙时价，闲时减半）；前缀匹配覆盖 -1017 / -1214
    "deepseek-v4.1-flash": (0.283, 1.131),
    # DeepSeek 官方接口（忙时价，闲时减半）
    "deepseek-flash": (0.30, 1.20),
    # 智谱（缓存命中更便宜，这里按未命中估）
    "glm-5.3-flash": (0.15, 0.50),
}


def _api_message(exc) -> str:
    """The provider's own explanation, so the UI shows why a call was rejected."""
    text = str(getattr(exc, "message", "") or exc).strip()
    return text[:180] or "未知错误"


def _usage_dict(usage) -> dict:
    return {
        "input_tokens": getattr(usage, "input_tokens", None) or getattr(usage, "prompt_tokens", 0) or 0,
        "output_tokens": getattr(usage, "output_tokens", None) or getattr(usage, "completion_tokens", 0) or 0,
        "total_tokens": getattr(usage, "total_tokens", 0) or 0,
    }


def estimate_cost(model: str, usage: dict) -> float | None:
    """Estimate the call price in USD; None when the model rate is unknown."""
    best = None
    for name, (rate_in, rate_out) in OPENAI_PRICES.items():
        if model == name or model.startswith(name + "-"):
            if best is None or len(name) > len(best[0]):
                best = (name, rate_in, rate_out)
    if best is None:
        return None
    _, rate_in, rate_out = best
    cost = usage["input_tokens"] / 1e6 * rate_in + usage["output_tokens"] / 1e6 * rate_out
    return round(cost, 8)


class AIError(Exception):
    """Raised with a user-facing (Chinese) message.

    ``raw`` keeps what the model actually answered when the answer could not be parsed,
    and ``usage`` its token counts, so a failed call is neither invisible nor free.
    """

    def __init__(self, message: str, raw: str = "", usage: dict | None = None):
        super().__init__(message)
        self.raw = raw
        self.usage = usage


def _sdk(name: str):
    from importlib import import_module
    try:
        return import_module(name)
    except ImportError as exc:
        raise AIError(f"无法加载可选 AI 组件 {name}，请完整解压运行包。") from exc


def _user_message(context: dict, draft: dict | None, equipment_name: str, part_hint: str,
                  repair: str = "") -> str:
    parts = [
        f"Equipment name to use: {equipment_name}",
        f"Part name from title block: {part_hint}",
        "Drawing description (JSON):",
        json.dumps(context, ensure_ascii=False, separators=(",", ":")),
    ]
    if draft:
        slim = {k: draft[k] for k in ("part_name", "equipment_name", "summary", "warnings", "primitives") if k in draft}
        parts += ["Rule-engine draft plan (JSON):", json.dumps(slim, ensure_ascii=False, separators=(",", ":"))]
    else:
        parts.append("No draft plan: the rule engine could not interpret this drawing.")
    if repair:
        parts.append("Your previous answer was rejected by the validator: " + repair +
                     "\nReturn the same plan with exactly that problem fixed, nothing else changed.")
    return "\n\n".join(parts)


MAX_ANSWER = 32768
EFFORT = "low"                  # how hard a model thinks where thinking is asked for


def thinking_options(ai: dict, limit: int = MAX_ANSWER, on: bool | None = None) -> dict:
    """The request fields that switch the long reasoning of DeepSeek models off (or on).

    The reasoning is billed and counted as output: left on by accident it used up the whole
    answer limit of a sheet and the plan came back cut off. DeepSeek and 百炼 name the switch
    differently, and an unknown name is silently ignored.
    """
    on = bool(ai.get("openai_thinking")) if on is None else on
    if (ai.get("openai_model") or "").lower().startswith("glm-5"):
        # the newer GLM models always think, how long is what can be chosen; they refuse "disabled"
        return {"extra_body": {"thinking": {"type": "enabled", "clear_thinking": not on}, "reasoning_effort": EFFORT if on else "low"}}
    host = urlsplit(ai.get("openai_base_url") or "").hostname or ""
    if host == "api.deepseek.com":
        # without reasoning the default limit is only 8K, too short for a plan
        return {"extra_body": {"thinking": {"type": "enabled" if on else "disabled"}}, **({} if on else {"max_tokens": limit})}
    if "deepseek" in (ai.get("openai_model") or "").lower() and not on:
        return {"extra_body": {"enable_thinking": False}}
    return {}


def _complete_part(text: str) -> dict | None:
    """A cut-off JSON answer up to its last complete list entry, or None."""
    stack, cut, quoted, escaped = [], None, False, False
    start = text.find("{")
    for i, ch in enumerate(text[start:], start) if start >= 0 else ():
        if quoted:
            quoted, escaped = (escaped or ch != '"'), (ch == "\\" and not escaped)
        elif ch == '"':
            quoted = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack or stack.pop() != ch:
                return None
            if ch == "}" and stack == ["}", "]"]:
                cut = i + 1
    if cut is None:
        return None
    try:
        return json.loads(text[start:cut] + "]}")
    except json.JSONDecodeError:
        return None


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
            try:
                # a comma after the last entry is the usual slip of small models
                return json.loads(re.sub(r",(\s*[}\]])", r"\1", text[start:end + 1]))
            except json.JSONDecodeError:
                pass
    raise AIError("AI 返回的内容不是有效的 JSON 建模方案")


# ------------------------------------------------------------------ OpenAI-compatible (DeepSeek / Qwen / in-house)
def _client(settings: dict):
    openai = _sdk("openai")
    ai = settings["ai"]
    if not ai.get("openai_api_key"):
        raise AIError("未配置大模型 API Key（系统设置 → AI 模型）")
    if not ai.get("openai_base_url") or not ai.get("openai_model"):
        raise AIError("未配置大模型接口地址或模型名称（系统设置 → AI 模型）")
    # A drawing with a rendered page plus OCR text can take several minutes to answer,
    # and the gateway sometimes drops the connection; give it room and let it retry.
    return openai.OpenAI(api_key=ai["openai_api_key"], base_url=ai["openai_base_url"], timeout=600, max_retries=2)


def _pictures(images: list[dict]) -> list[dict]:
    content = []
    for im in images:
        caption = im.get("caption") or ("Picture of the whole sheet (layout only - do not read any number from it):"
                   if im.get("role") == "overview"
                   else f"Picture of {im.get('label', '')} (one view of the item, read its dimensions here):")
        content.append({"type": "text", "text": caption})
        content.append({"type": "image_url", "image_url": {"url": f"data:{im['media_type']};base64,{im['data']}"}})
    return content


def plan_with_openai_compatible(settings: dict, context: dict, draft: dict | None, equipment_name: str,
                                part_hint: str, on_progress: Callable[[int, int], None] | None = None,
                                image: dict | None = None, image_mode: str = "raster",
                                repair: str = "", images: list[dict] | None = None) -> dict:
    ai = settings["ai"]
    client = _client(settings)
    text = _user_message(context, draft, equipment_name, part_hint, repair)
    if images:
        if not vision_ok(ai):
            raise AIError("当前大模型不支持识图。请在「系统设置 → AI 模型」中打开「大模型识图」，"
                          "或上传 DXF / PDF 图纸。")
        if image_mode == "scan":
            system = SCAN_SYSTEM_PROMPT + "\n\n" + EVIDENCE_RULES + "\n\n" + JSON_INSTRUCTIONS_ABS
        else:
            system = PREP_SYSTEM_PROMPT + "\n\n" + EVIDENCE_RULES + "\n\n" + JSON_INSTRUCTIONS
        user_content = [{"type": "text", "text": text}, *_pictures(images)]
    elif image:
        if not vision_ok(ai):
            raise AIError("当前大模型不支持识图。请在「系统设置 → AI 模型」中打开「大模型识图」，"
                          "或上传 DXF / PDF 图纸。")
        if image_mode == "page":
            system = PAGE_RENDER_PROMPT + "\n\n" + EVIDENCE_RULES + "\n\n" + JSON_INSTRUCTIONS
        else:
            system = IMAGE_ABS_PROMPT + "\n\n" + EVIDENCE_RULES + "\n\n" + JSON_INSTRUCTIONS_ABS
        user_content = [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": f"data:{image['media_type']};base64,{image['data']}"}},
        ]
    else:
        system = SYSTEM_PROMPT + "\n\n" + EVIDENCE_RULES + "\n\n" + JSON_INSTRUCTIONS
        user_content = text
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    data = _ask(client, ai, messages, on_progress)
    if image_mode in ("scan", "raster") and is_absolute(data):
        # the model answered in absolute coordinates: do the arithmetic here, not in its head
        data = from_absolute(data)
    return data


def correct_plan(settings: dict, provider: str, message: str, images: list[dict],
                 on_progress: Callable[[int, int], None] | None = None) -> dict:
    """Ask for corrections to a plan the program has compared with the sheet (see plan_review)."""
    if provider != "openai":
        raise AIError(f"未知的 AI 提供方：{provider}")
    ai = settings["ai"]
    content = [{"type": "text", "text": message}]
    if images and vision_ok(ai):
        content += _pictures(images)
    system = PREP_SYSTEM_PROMPT + "\n\n" + EVIDENCE_RULES + """
In this request you do not write a new plan: you only return corrections, in the JSON form the user describes."""
    return _ask(_client(settings), ai, [{"role": "system", "content": system}, {"role": "user", "content": content}],
                on_progress)


def choose(settings: dict, text: str, images: list[dict], schema: dict, *, thinking: bool = False,
           role: str = "你是工程制图审图员，熟悉正投影视图。", limit: int = 4096) -> dict:
    """A multiple choice question: {"answer", "engine", "usage", "cost_usd"}.

    DeepSeek can be held to a JSON schema by a strict tool call (beta address). Other endpoints, and
    any that refuse the request, get the same question in plain JSON mode; the caller checks the answer.
    """
    ai = {**settings["ai"], "openai_thinking": thinking}
    # a short answer: do not wait ten minutes for a connection that hangs
    client = _client(settings).with_options(timeout=300 if thinking else 120, max_retries=1)
    content = [{"type": "text", "text": text}, *_pictures(images)]
    messages = [{"role": "system", "content": role + "严格按要求只返回 JSON。"},
                {"role": "user", "content": content}]
    if (urlsplit(ai.get("openai_base_url") or "").hostname or "") == "api.deepseek.com" and not thinking:
        openai = _sdk("openai")
        tool = {"type": "function", "function": {"name": "answer", "strict": True, "parameters": schema,
                                                 "description": "提交每个编号的判断"}}
        try:
            reply = client.with_options(base_url="https://api.deepseek.com/beta").chat.completions.create(
                model=ai["openai_model"], messages=messages, tools=[tool], temperature=0.3,
                tool_choice={"type": "function", "function": {"name": "answer"}}, **thinking_options(ai, limit))
            calls = reply.choices[0].message.tool_calls or []
            data = json.loads(calls[0].function.arguments) if calls else _extract_json(reply.choices[0].message.content or "")
            out = {"answer": data, "engine": f"openai:{ai['openai_model']}", "strict": bool(calls)}
            if reply.usage is not None:
                out["usage"] = _usage_dict(reply.usage)
                cost = estimate_cost(ai["openai_model"], out["usage"])
                if cost is not None:
                    out["cost_usd"] = cost
            return out
        except (openai.AuthenticationError, openai.RateLimitError) as exc:
            raise AIError("大模型 API Key 无效" if isinstance(exc, openai.AuthenticationError) else "大模型调用频率受限或余额不足") from exc
        except (openai.APIError, AIError, ValueError, LookupError, AttributeError, TypeError):
            pass                         # the strict mode is a beta: ask in the ordinary way
    data = _ask(client, ai, messages, None)
    return {"answer": data, "engine": data.get("engine"), "strict": False,
            **{k: data[k] for k in ("usage", "cost_usd") if k in data}}


SILENT = 90                      # seconds without a single character: the connection is dead, ask again


def _streamed(request, stop, enough, silent=None):
    """The chunks of an answer as they come. *stop*() is asked all the time, also while nothing comes; *enough*() ends the answer early."""
    line, held, over, silent = queue.Queue(), [], threading.Event(), silent or SILENT

    def read():
        try:
            stream = request()
            held.append(stream)
            for chunk in stream:
                if over.is_set():
                    return
                line.put(("chunk", chunk))
            line.put(("end", None))
        except Exception as exc:                # handed over to the caller, whatever it is
            line.put(("error", exc))

    threading.Thread(target=read, daemon=True).start()
    heard = time.monotonic()
    try:
        while True:
            if stop():
                raise Cancelled()
            if enough():
                return
            try:
                kind, item = line.get(timeout=0.25)
            except queue.Empty:
                if time.monotonic() - heard > silent:
                    raise TimeoutError(f"{silent:g} 秒没有任何回应") from None
                continue
            heard = time.monotonic()
            if kind == "error":
                raise item
            if kind == "end":
                return
            yield item
    finally:
        over.set()

        def shut():
            for stream in held:
                try:
                    stream.close()
                except Exception:               # it is no longer wanted, however it ends
                    pass
        threading.Thread(target=shut, daemon=True).start()


def uses_responses(ai: dict) -> bool:
    """OpenAI's own reasoning models take tools only at the Responses address; everybody else speaks Chat Completions."""
    return (urlsplit(ai.get("openai_base_url") or "").hostname or "") == "api.openai.com" \
        and not (ai.get("openai_model") or "").lower().startswith(("gpt-3", "gpt-4", "chatgpt-"))


def _response_input(messages: list[dict]) -> list[dict]:
    """The conversation in the form of the Responses API. An answer of the model goes back as it came, reasoning included."""
    out = []
    for m in messages:
        if m["role"] == "tool":
            out.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]})
        elif m.get("output_items"):
            out += m["output_items"]
        elif m["role"] == "assistant":
            if m.get("content"):
                out.append({"role": "assistant", "content": m["content"]})
            out += [{"type": "function_call", "call_id": c["id"], **c["function"]} for c in m.get("tool_calls") or []]
        elif isinstance(m["content"], str):
            out.append({"role": m["role"], "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": [
                {"type": "input_text", "text": c["text"]} if c["type"] == "text" else
                {"type": "input_image", "image_url": c["image_url"]["url"], "detail": "auto"} for c in m["content"]]})
    return out


class _ResponseStream:
    """The events of a Responses stream, handed on as the chunks of a chat stream. ``items`` collects the output as it is."""

    def __init__(self, stream, items: list):
        self.stream, self.items = stream, items

    def close(self):
        self.stream.close()

    def __iter__(self):
        def chunk(content=None, call=None, finish=None, usage=None):
            delta = SimpleNamespace(content=content, tool_calls=[call] if call else None, reasoning_content=None)
            return SimpleNamespace(usage=usage, choices=[SimpleNamespace(delta=delta, finish_reason=finish)])

        def call(event, arguments, item=None):
            return SimpleNamespace(index=event.output_index, id=item and item.call_id, function=SimpleNamespace(name=item and item.name, arguments=arguments))

        for event in self.stream:
            kind = event.type
            if kind == "response.output_text.delta" or kind == "response.refusal.delta":
                yield chunk(event.delta)
            elif kind == "response.output_item.added" and event.item.type == "function_call":
                yield chunk(call=call(event, "", event.item))
            elif kind == "response.function_call_arguments.delta":
                yield chunk(call=call(event, event.delta))
            elif kind == "response.output_item.done":
                self.items.append(event.item.model_dump(mode="json", exclude_none=True))
            elif kind in ("response.completed", "response.incomplete"):
                yield chunk(finish="stop" if kind == "response.completed" else "length", usage=event.response.usage)
            elif kind in ("response.failed", "error"):
                error = event if kind == "error" else event.response.error
                code, why = getattr(error, "code", None) or "", getattr(error, "message", None) or "没有说明原因"
                if code in ("server_error", "rate_limit_exceeded"):
                    raise TimeoutError(why)                      # passes: ask again
                raise AIError(f"大模型接口返回错误：{why[:180]}")


def converse(settings: dict, messages: list[dict], tools: list[dict], on_progress=None, on_wait=None, *, stop=lambda: False,
             patience: float | None = None) -> tuple[dict, dict]:
    """One turn of a conversation with tools: (the assistant message to append as it is, {"engine", "finish", "usage", "cost_usd"}).

    The reasoning is part of the message: models that think between tool calls want it back unchanged.
    ``patience``: seconds it may think before the first word of an answer; then it is cut off, "finish" is "cut".
    """
    openai = _sdk("openai")
    ai = {**settings["ai"], "openai_thinking": True}
    client = _client(settings)
    responses = uses_responses(ai)
    if responses:
        extra = {"reasoning": {"effort": EFFORT}}
        given = _response_input(messages)
        functions = [{"type": "function", "strict": False, **t["function"]} for t in tools]
    else:
        extra = {"stream_options": {"include_usage": True}, **thinking_options(ai)}
    # this address says nothing while the model thinks, so silence is not yet a dead connection
    silent = max(SILENT, (patience or 0) + 30) if responses else SILENT
    last = None
    for attempt in range(6):
        text, thought, calls, usage, finish = [], [], {}, None, None
        begun, cut, items = time.monotonic(), [], []

        def enough():
            if patience and not text and not calls and time.monotonic() - begun > patience:
                cut.append(True)
            return bool(cut)

        def request():
            if responses:
                return _ResponseStream(client.responses.create(model=ai["openai_model"], input=given, tools=functions, stream=True, store=False,
                                                               include=["reasoning.encrypted_content"], **extra), items)
            return client.chat.completions.create(model=ai["openai_model"], messages=messages, tools=tools, stream=True, **extra)
        try:
            for chunk in _streamed(request, stop, enough, silent):
                usage = getattr(chunk, "usage", None) or usage
                if not chunk.choices:
                    continue
                finish = chunk.choices[0].finish_reason or finish
                part = chunk.choices[0].delta
                piece = getattr(part, "reasoning_content", None)
                if isinstance(piece, str):
                    thought.append(piece)
                if part.content:
                    text.append(part.content)
                for c in part.tool_calls or []:
                    row = calls.setdefault(c.index or 0, {"id": "", "name": "", "arguments": ""})
                    row["id"] = c.id or row["id"]
                    if c.function:
                        row["name"] = c.function.name or row["name"]
                        row["arguments"] += c.function.arguments or ""
                if on_progress:
                    on_progress(sum(map(len, text)) + sum(len(r["arguments"]) for r in calls.values()), sum(map(len, thought)))
            if cut:
                finish = "cut"
            break
        except openai.AuthenticationError as exc:
            raise AIError("大模型 API Key 无效") from exc
        except openai.NotFoundError as exc:
            raise AIError(f"模型 {ai['openai_model']} 不存在或接口地址错误") from exc
        except openai.BadRequestError as exc:
            if not responses and "reasoning_effort" in str(exc) and "extra_body" not in extra and "reasoning_effort" not in extra and attempt <= 2:
                # a GPT model behind another address: with tools it answers there only without reasoning
                extra["reasoning_effort"] = "none"
                last = exc
                continue
            # an endpoint that does not know a field gets the request without it
            name = next((n for n in extra if n in str(exc)), next(iter(extra), None))
            if name is None or attempt > 2:
                raise AIError(f"大模型接口拒绝了请求：{_api_message(exc)}") from exc
            extra.pop(name)
            last = exc
        except (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError, TimeoutError) as exc:
            last, pause = exc, min(60, 5 * 2 ** attempt)
            if on_wait:
                on_wait(f"大模型接口没有应答或限流（{type(exc).__name__}），{pause} 秒后重试")
            until = time.monotonic() + pause
            while time.monotonic() < until:
                if stop():
                    raise Cancelled() from None
                time.sleep(0.25)
        except openai.APIStatusError as exc:
            raise AIError(f"大模型接口返回错误（{exc.status_code}）：{_api_message(exc)}") from exc
        except openai.APIError as exc:                 # an error in the middle of the stream
            raise AIError(f"大模型接口返回错误：{_api_message(exc)}") from exc
    else:
        raise AIError(f"大模型接口多次没有应答：{_api_message(last)}") from last
    message = {"role": "assistant", "content": "".join(text)}
    if thought:
        message["reasoning_content"] = "".join(thought)
    if calls:
        message["tool_calls"] = [{"id": r["id"] or f"call_{n}", "type": "function", "function": {"name": r["name"], "arguments": r["arguments"] or "{}"}}
                                 for n, r in sorted(calls.items())]
    if items and not cut:
        message["output_items"] = items
    info = {"engine": f"openai:{ai['openai_model']}", "finish": finish}
    if usage is not None:
        info["usage"] = _usage_dict(usage)
        cost = estimate_cost(ai["openai_model"], info["usage"])
        if cost is not None:
            info["cost_usd"] = cost
    return message, info


def _ask(client, ai: dict, messages: list[dict], on_progress) -> dict:
    """One streamed request; the JSON answer with "engine", "usage" and "cost_usd" added."""
    openai = _sdk("openai")
    # Request parameters differ between providers and model generations: gpt-6-luna rejects
    # temperature != 1, some compatible endpoints reject response_format or stream_options.
    # Drop the offending parameter and retry instead of failing the whole job.
    request_kwargs = {"response_format": {"type": "json_object"}, "temperature": 0.1,
                      "stream_options": {"include_usage": True}}
    # DeepSeek 默认带思维链；思维链按输出计费，关掉既省额度也省时间。接口不接受时会被下面的降级链丢掉。
    request_kwargs.update(thinking_options(ai))
    drop_order = tuple(n for n in ("extra_body", "max_tokens") if n in request_kwargs) + \
        ("temperature", "stream_options", "response_format")

    def run() -> tuple[str, object | None, str | None]:
        stream = client.chat.completions.create(model=ai["openai_model"], messages=messages,
                                                stream=True, **request_kwargs)
        chunks = []
        thought = 0
        usage = finish = None
        for chunk in stream:
            raw_usage = getattr(chunk, "usage", None)
            if raw_usage is not None:
                usage = raw_usage
            if not chunk.choices:
                continue
            finish = getattr(chunk.choices[0], "finish_reason", None) or finish
            part = chunk.choices[0].delta
            # a thinking model sends its reasoning first; only its length is used, to show activity
            reasoning = getattr(part, "reasoning_content", None) or getattr(part, "reasoning", None)
            delta = part.content or ""
            if isinstance(reasoning, str):
                thought += len(reasoning)
            if delta:
                chunks.append(delta)
            if on_progress and (delta or isinstance(reasoning, str)):
                on_progress(sum(len(c) for c in chunks), thought)
        return "".join(chunks), usage, finish

    spent = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    usage = None
    try:
        last_error = None
        dropped_tries = 0
        for _ in range(len(drop_order) + 1):
            try:
                text, usage, finish = run()
                for key, n in (_usage_dict(usage) if usage is not None else {}).items():
                    spent[key] += n
                if finish == "length" and ai.get("openai_thinking") and "thinking" in request_kwargs.get("extra_body", {}):
                    # it reasoned until the limit was reached: ask once more for the answer alone
                    request_kwargs.pop("extra_body")
                    request_kwargs.update(thinking_options(ai, on=False))
                    ai = {**ai, "openai_thinking": False}
                    continue
                break
            except openai.APIConnectionError as exc:
                # 网关偶尔在返回前断开连接：重试几次，别让整条作业白跑。
                dropped_tries += 1
                last_error = exc
                if dropped_tries > 3:
                    raise
                time.sleep(4 * dropped_tries)
            except openai.BadRequestError as exc:
                last_error = exc
                message = str(getattr(exc, "message", "") or exc)
                dropped = False
                for name in drop_order:
                    if name in message and name in request_kwargs:
                        request_kwargs.pop(name)
                        dropped = True
                        break
                if not dropped:
                    for name in drop_order:
                        if name in request_kwargs:
                            request_kwargs.pop(name)
                            dropped = True
                            break
                if not dropped:
                    raise
        else:
            raise last_error
    except openai.AuthenticationError as exc:
        raise AIError("大模型 API Key 无效") from exc
    except openai.NotFoundError as exc:
        raise AIError(f"模型 {ai['openai_model']} 不存在或接口地址错误") from exc
    except openai.RateLimitError as exc:
        raise AIError("大模型调用频率受限或余额不足") from exc
    except openai.APIStatusError as exc:
        raise AIError(f"大模型接口返回错误（{exc.status_code}）") from exc
    except openai.APIConnectionError as exc:
        raise AIError(f"无法连接大模型接口，请检查网络与接口地址（{_api_message(exc)}）") from exc
    try:
        data = _extract_json(text)
    except AIError as exc:
        data = _complete_part(text)
        if data is None:
            why = "AI 的回答太长，被接口截断，没有得到方案" if finish == "length" else str(exc)
            raise AIError(why, raw=text, usage=spent if usage is not None else None) from exc
        data["truncated"] = True
    if not isinstance(data, dict):
        raise AIError("AI 返回的内容不是有效的 JSON 建模方案", raw=text, usage=spent if usage is not None else None)
    data["engine"] = f"openai:{ai['openai_model']}"
    if usage is not None:
        data["usage"] = spent
        cost = estimate_cost(ai["openai_model"], data["usage"])
        if cost is not None:
            data["cost_usd"] = cost
    return data


def make_plan(settings: dict, provider: str, **kwargs) -> dict:
    if provider == "openai":
        return plan_with_openai_compatible(settings, **kwargs)
    raise AIError(f"未知的 AI 提供方：{provider}")


def test_connection(settings: dict, provider: str) -> dict:
    """Send a tiny request; returns {message, usage?, cost_usd?} or raises AIError."""
    if provider == "openai":
        openai = _sdk("openai")
        ai = settings["ai"]
        if not ai.get("openai_api_key"):
            raise AIError("未填写 API Key")
        model = (ai.get("openai_model") or "").strip()
        if not model:
            raise AIError("未选择模型名称。请先在「系统设置 → AI 模型」中选择或输入模型名。")
        client = openai.OpenAI(api_key=ai["openai_api_key"], base_url=ai["openai_base_url"], timeout=30, max_retries=0)
        messages = [{"role": "user", "content": "Reply OK"}]
        # Newer models reject max_tokens, so degrade: max_tokens -> max_completion_tokens -> no limit.
        last: Exception | None = None
        for extra in ({"max_tokens": 8}, {"max_completion_tokens": 8}, {}):
            try:
                resp = client.chat.completions.create(model=model, messages=messages, **extra)
                out = {"message": f"连接成功 · {resp.model}"}
                raw_usage = getattr(resp, "usage", None)
                if raw_usage is not None:
                    out["usage"] = _usage_dict(raw_usage)
                    cost = estimate_cost(model, out["usage"])
                    if cost is not None:
                        out["cost_usd"] = cost
                return out
            except openai.BadRequestError as exc:
                last = exc
                continue
            except openai.AuthenticationError as exc:
                raise AIError("API Key 无效") from exc
            except openai.NotFoundError as exc:
                raise AIError("模型不存在或接口地址错误") from exc
            except openai.APIConnectionError as exc:
                raise AIError("无法连接接口，请检查网络与地址") from exc
            except openai.APIStatusError as exc:
                raise AIError(f"接口返回错误（{exc.status_code}）：{_api_message(exc)}") from exc
        raise AIError(f"接口返回错误：{_api_message(last)}")
    raise AIError(f"未知的 AI 提供方：{provider}")
