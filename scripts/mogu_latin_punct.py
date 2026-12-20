"""
Style-matched ASCII Latin (A-Z, a-z), Numerals (0-9 tabular & proportional),
and Full CJK Punctuation (+ vertical alternates) builder for Mogu OS fonts.
Uses skia-pathops union + quadratic B-spline fitting for clean TrueType outlines.
"""
import math
import pathops
from fontTools.pens.ttGlyphPen import TTGlyphPen

ASCENT = 880

def _union(paths):
    out = pathops.Path()
    if paths:
        pathops.union(paths, out.getPen(), fix_winding=True)
    return out


def _diff(subj, clip):
    out = pathops.Path()
    pathops.difference(subj, clip, out.getPen(), fix_winding=True)
    return out

DESCENT = -120

# Clean single-line stroke definitions in 1000-UPM (x in [0, adv], y in [0, 720] Y-up)
_DIGIT_STROKES = {
    "0": (540, [[(270, 680), (140, 620), (100, 480), (100, 220), (140, 80), (270, 20), (400, 80), (440, 220), (440, 480), (400, 620), (270, 680)]]),
    "1": (540, [[(160, 560), (280, 680), (280, 30)], [(150, 30), (410, 30)]]),
    "2": (540, [[(115, 540), (165, 650), (280, 680), (395, 640), (425, 530), (390, 400), (110, 30), (435, 30)]]),
    "3": (540, [[(120, 580), (200, 675), (340, 675), (420, 575), (410, 455), (310, 375), (210, 370)], [(310, 375), (425, 300), (435, 165), (360, 45), (235, 20), (110, 85)]]),
    "4": (540, [[(355, 30), (355, 680), (95, 230), (455, 230)]]),
    "5": (540, [[(410, 670), (150, 670), (130, 390), (260, 430), (390, 390), (435, 250), (395, 95), (270, 20), (125, 75)]]),
    "6": (540, [[(405, 620), (305, 680), (185, 640), (115, 490), (105, 220), (155, 75), (280, 20), (405, 85), (430, 225), (380, 360), (265, 395), (125, 320)]]),
    "7": (540, [[(105, 670), (440, 670), (215, 30)]]),
    "8": (540, [[(270, 375), (150, 440), (135, 565), (205, 665), (335, 665), (405, 565), (390, 440), (270, 375), (130, 290), (110, 155), (180, 35), (360, 35), (430, 155), (410, 290), (270, 375)]]),
    "9": (540, [[(135, 80), (235, 20), (355, 60), (425, 210), (435, 480), (385, 625), (260, 680), (135, 615), (110, 475), (160, 340), (275, 305), (415, 380)]]),
}

_UPPER_STROKES = {
    "A": (640, [[(90, 30), (320, 685), (550, 30)], [(180, 255), (460, 255)]]),
    "B": (600, [[(120, 30), (120, 680), (350, 680), (465, 620), (475, 505), (410, 400), (120, 380)], [(370, 380), (490, 315), (505, 175), (420, 50), (120, 30)]]),
    "C": (620, [[(515, 580), (430, 670), (295, 685), (165, 615), (105, 455), (105, 245), (165, 85), (295, 20), (435, 35), (520, 125)]]),
    "D": (640, [[(120, 30), (120, 680), (330, 680), (475, 605), (535, 445), (535, 265), (475, 105), (330, 30), (120, 30)]]),
    "E": (560, [[(465, 680), (125, 680), (125, 30), (475, 30)], [(125, 365), (420, 365)]]),
    "F": (540, [[(455, 680), (125, 680), (125, 30)], [(125, 365), (410, 365)]]),
    "G": (650, [[(530, 580), (440, 670), (305, 685), (170, 615), (105, 455), (105, 245), (170, 85), (310, 20), (465, 45), (535, 145), (535, 330), (355, 330)]]),
    "H": (640, [[(125, 680), (125, 30)], [(515, 680), (515, 30)], [(125, 370), (515, 370)]]),
    "I": (320, [[(160, 680), (160, 30)], [(85, 680), (235, 680)], [(85, 30), (235, 30)]]),
    "J": (460, [[(340, 680), (340, 200), (305, 75), (210, 20), (110, 50), (75, 145)]]),
    "K": (600, [[(125, 680), (125, 30)], [(500, 680), (135, 330)], [(245, 430), (520, 30)]]),
    "L": (530, [[(125, 680), (125, 30), (465, 30)]]),
    "M": (760, [[(115, 30), (115, 680), (380, 145), (645, 680), (645, 30)]]),
    "N": (650, [[(125, 30), (125, 680), (525, 30), (525, 680)]]),
    "O": (680, [[(340, 685), (190, 625), (110, 465), (110, 245), (190, 85), (340, 20), (490, 85), (570, 245), (570, 465), (490, 625), (340, 685)]]),
    "P": (580, [[(125, 30), (125, 680), (365, 680), (475, 615), (490, 495), (450, 380), (350, 335), (125, 335)]]),
    "Q": (680, [[(340, 685), (190, 625), (110, 465), (110, 245), (190, 85), (340, 20), (490, 85), (570, 245), (570, 465), (490, 625), (340, 685)], [(380, 180), (585, -35)]]),
    "R": (600, [[(125, 30), (125, 680), (365, 680), (475, 615), (490, 495), (445, 385), (345, 345), (125, 345)], [(330, 345), (505, 30)]]),
    "S": (560, [[(465, 595), (385, 675), (245, 685), (130, 620), (110, 505), (170, 410), (380, 340), (470, 245), (475, 120), (380, 30), (225, 20), (100, 95)]]),
    "T": (580, [[(70, 680), (510, 680)], [(290, 680), (290, 30)]]),
    "U": (640, [[(125, 680), (125, 225), (170, 80), (320, 20), (470, 80), (515, 225), (515, 680)]]),
    "V": (620, [[(90, 680), (310, 30), (530, 680)]]),
    "W": (820, [[(80, 680), (225, 30), (410, 520), (595, 30), (740, 680)]]),
    "X": (600, [[(105, 680), (495, 30)], [(495, 680), (105, 30)]]),
    "Y": (580, [[(90, 680), (290, 345), (490, 680)], [(290, 345), (290, 30)]]),
    "Z": (560, [[(95, 680), (465, 680), (95, 30), (475, 30)]]),
}

_LOWER_STROKES = {
    "a": (500, [[(120, 430), (215, 480), (340, 470), (395, 380), (395, 30)], [(395, 265), (220, 255), (115, 200), (100, 105), (165, 25), (295, 25), (395, 110)]]),
    "b": (520, [[(115, 695), (115, 30)], [(115, 370), (215, 470), (345, 475), (425, 385), (435, 225), (395, 85), (295, 20), (185, 40), (115, 120)]]),
    "c": (470, [[(395, 395), (320, 470), (205, 475), (115, 390), (95, 240), (125, 95), (225, 20), (345, 35), (405, 110)]]),
    "d": (520, [[(405, 695), (405, 30)], [(405, 370), (305, 470), (175, 475), (95, 385), (85, 225), (125, 85), (225, 20), (335, 40), (405, 120)]]),
    "e": (490, [[(105, 260), (405, 260), (400, 375), (330, 465), (215, 475), (120, 395), (95, 245), (130, 95), (235, 20), (365, 45), (405, 100)]]),
    "f": (340, [[(285, 675), (210, 695), (150, 645), (140, 540), (140, 30)], [(65, 460), (265, 460)]]),
    "g": (510, [[(395, 465), (395, -55), (355, -145), (255, -185), (135, -160), (105, -105)], [(395, 375), (305, 470), (185, 470), (105, 380), (95, 235), (135, 95), (235, 30), (345, 50), (395, 130)]]),
    "h": (520, [[(115, 695), (115, 30)], [(115, 355), (205, 465), (335, 470), (405, 395), (405, 30)]]),
    "i": (260, [[(130, 465), (130, 30)], [(130, 615), (130, 650)]]),
    "j": (270, [[(155, 465), (155, -60), (125, -150), (50, -175)], [(155, 615), (155, 650)]]),
    "k": (490, [[(115, 695), (115, 30)], [(400, 465), (125, 225)], [(220, 305), (420, 30)]]),
    "l": (260, [[(130, 695), (130, 30)]]),
    "m": (760, [[(105, 465), (105, 30)], [(105, 365), (185, 465), (300, 465), (370, 385), (370, 30)], [(370, 365), (450, 465), (565, 465), (635, 385), (635, 30)]]),
    "n": (520, [[(115, 465), (115, 30)], [(115, 355), (205, 465), (335, 470), (405, 395), (405, 30)]]),
    "o": (520, [[(260, 475), (145, 420), (95, 295), (95, 195), (145, 70), (260, 20), (375, 70), (425, 195), (425, 295), (375, 420), (260, 475)]]),
    "p": (520, [[(115, 465), (115, -175)], [(115, 370), (215, 470), (345, 475), (425, 385), (435, 225), (395, 85), (295, 20), (185, 40), (115, 120)]]),
    "q": (520, [[(405, 465), (405, -175)], [(405, 370), (305, 470), (175, 475), (95, 385), (85, 225), (125, 85), (225, 20), (335, 40), (405, 120)]]),
    "r": (360, [[(115, 465), (115, 30)], [(115, 330), (185, 455), (290, 470)]]),
    "s": (440, [[(360, 415), (290, 470), (175, 470), (105, 415), (105, 335), (175, 280), (315, 235), (375, 170), (365, 80), (285, 20), (155, 20), (90, 75)]]),
    "t": (350, [[(155, 610), (155, 130), (185, 40), (265, 25), (305, 40)], [(70, 460), (275, 460)]]),
    "u": (520, [[(115, 465), (115, 145), (150, 50), (255, 20), (355, 60), (405, 145)], [(405, 465), (405, 30)]]),
    "v": (480, [[(80, 465), (240, 30), (400, 465)]]),
    "w": (680, [[(70, 465), (185, 30), (340, 385), (495, 30), (610, 465)]]),
    "x": (480, [[(90, 465), (390, 30)], [(390, 465), (90, 30)]]),
    "y": (480, [[(80, 465), (245, 55)], [(400, 465), (185, -135), (120, -175), (80, -175)]]),
    "z": (450, [[(90, 465), (365, 465), (90, 30), (370, 30)]]),
}

_ASCII_PUNCT_STROKES = {
    ".": (280, [[(140, 55), (140, 75)]]),
    ",": (280, [[(155, 85), (145, 20), (105, -60)]]),
    "!": (280, [[(140, 680), (140, 215)], [(140, 55), (140, 75)]]),
    "?": (460, [[(115, 560), (175, 665), (295, 675), (375, 595), (365, 475), (245, 365), (235, 230)], [(235, 55), (235, 75)]]),
    ":": (280, [[(140, 415), (140, 435)], [(140, 55), (140, 75)]]),
    ";": (280, [[(145, 415), (145, 435)], [(155, 85), (145, 20), (105, -60)]]),
    "-": (360, [[(85, 330), (275, 330)]]),
    "(": (340, [[(255, 705), (155, 550), (120, 355), (155, 160), (255, -25)]]),
    ")": (340, [[(85, 705), (185, 550), (220, 355), (185, 160), (85, -25)]]),
    "/": (400, [[(310, 695), (90, -20)]]),
    "'": (240, [[(120, 690), (110, 535)]]),
    '"': (360, [[(115, 690), (105, 535)], [(245, 690), (235, 535)]]),
}


def _stroke_poly_path(pts, r, cap_steps=6):
    """Build a smooth rounded-cap Skia Path for a polyline of half-width r."""
    p = pathops.Path()
    if len(pts) < 2:
        return p
    # If single short dot segment
    if len(pts) == 2 and math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]) < r * 0.8:
        cx = 0.5 * (pts[0][0] + pts[1][0])
        cy = 0.5 * (pts[0][1] + pts[1][1])
        ring = [(cx + r * 1.15 * math.cos(2 * math.pi * k / 12), cy + r * 1.15 * math.sin(2 * math.pi * k / 12)) for k in range(12)]
        p.moveTo(*ring[0])
        for x, y in ring[1:]:
            p.lineTo(x, y)
        p.close()
        return pathops.simplify(p, fix_winding=True)

    # Build individual rounded capsule segments and union cleanly
    seg_paths = []
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        dx, dy = x1 - x0, y1 - y0
        ln = math.hypot(dx, dy)
        if ln < 1e-4:
            continue
        tx, ty = dx / ln, dy / ln
        nx, ny = -ty, tx
        sp = pathops.Path()
        ring = []
        # End cap at (x1, y1)
        for k in range(cap_steps + 1):
            a = 0.5 * math.pi - math.pi * k / cap_steps
            ring.append((x1 + (tx * math.cos(a) + nx * math.sin(a)) * r, y1 + (ty * math.cos(a) + ny * math.sin(a)) * r))
        # Start cap at (x0, y0)
        for k in range(cap_steps + 1):
            a = -0.5 * math.pi - math.pi * k / cap_steps
            ring.append((x0 + (tx * math.cos(a) + nx * math.sin(a)) * r, y0 + (ty * math.cos(a) + ny * math.sin(a)) * r))
        sp.moveTo(*ring[0])
        for rx, ry in ring[1:]:
            sp.lineTo(rx, ry)
        sp.close()
        seg_paths.append(pathops.simplify(sp, fix_winding=True))
    if not seg_paths:
        return p
    return _union(seg_paths)


def _circle_path(cx, cy, r, steps=16):
    p = pathops.Path()
    p.moveTo(cx + r, cy)
    for k in range(1, steps):
        a = 2.0 * math.pi * k / steps
        p.lineTo(cx + r * math.cos(a), cy + r * math.sin(a))
    p.close()
    return pathops.simplify(p, fix_winding=True)


def _build_cjk_punct_paths(r_scale=1.0):
    """Build 22 full CJK punctuation glyphs + 14 vertical alternates (Y-up 1000 UPM)."""
    r = max(14.0, min(32.0, 21.0 * r_scale))
    out = {}  # name -> (codepoint_or_None, advance, path)

    # Fullwidth period 。 (U+3002): hollow calligraphic ring
    outer = _circle_path(260, 150, 78 * max(0.82, min(1.18, r_scale)))
    inner = _circle_path(260, 150, 38 * max(0.80, min(1.15, r_scale)))
    out["ideographicperiod"] = (0x3002, 1000, _diff([outer], [inner]))
    outer_v = _circle_path(740, 680, 78 * max(0.82, min(1.18, r_scale)))
    inner_v = _circle_path(740, 680, 38 * max(0.80, min(1.15, r_scale)))
    out["ideographicperiod.vert"] = (None, 1000, _diff([outer_v], [inner_v]))

    # Fullwidth comma ， (U+FF0C) & ideographic comma 、 (U+3001)
    out["fullwidthcomma"] = (0xFF0C, 1000, _stroke_poly_path([(260, 200), (245, 115), (170, 25)], r * 1.15))
    out["fullwidthcomma.vert"] = (None, 1000, _stroke_poly_path([(740, 720), (725, 635), (650, 545)], r * 1.15))
    out["ideographiccomma"] = (0x3001, 1000, _stroke_poly_path([(195, 235), (305, 110)], r * 1.25))
    out["ideographiccomma.vert"] = (None, 1000, _stroke_poly_path([(685, 735), (785, 610)], r * 1.25))

    # Centered middle dot · (U+00B7)
    out["middot"] = (0x00B7, 500, _circle_path(250, 380, 54 * max(0.80, min(1.22, r_scale))))

    # Fullwidth ！ ？ ： ；
    out["fullwidthexclam"] = (0xFF01, 1000, _union([_stroke_poly_path([(500, 740), (500, 260)], r * 1.1), _circle_path(500, 115, r * 1.35)]))
    out["fullwidthquestion"] = (0xFF1F, 1000, _union([
        _stroke_poly_path([(340, 610), (415, 725), (555, 735), (645, 645), (630, 515), (500, 400), (495, 255)], r * 1.05),
        _circle_path(495, 115, r * 1.30),
    ]))
    out["fullwidthcolon"] = (0xFF1A, 1000, _union([_circle_path(260, 510, r * 1.3), _circle_path(260, 165, r * 1.3)]))
    out["fullwidthsemicolon"] = (0xFF1B, 1000, _union([_circle_path(260, 510, r * 1.3), _stroke_poly_path([(265, 210), (250, 120), (175, 30)], r * 1.15)]))

    # Brackets & Quotes (horizontal + vertical alternates)
    # 「 」 (U+300C, U+300D)
    out["cornerbracketleft"] = (0x300C, 1000, _stroke_poly_path([(780, 740), (460, 740), (460, 340)], r))
    out["cornerbracketright"] = (0x300D, 1000, _stroke_poly_path([(220, 40), (540, 40), (540, 440)], r))
    out["cornerbracketleft.vert"] = (None, 1000, _stroke_poly_path([(200, 260), (200, 620), (620, 620)], r))
    out["cornerbracketright.vert"] = (None, 1000, _stroke_poly_path([(800, 540), (800, 180), (380, 180)], r))

    # 『 』 (U+300E, U+300F)
    out["whitecornerbracketleft"] = (0x300E, 1000, _union([
        _stroke_poly_path([(780, 740), (430, 740), (430, 320)], r * 0.85),
        _stroke_poly_path([(780, 640), (530, 640), (530, 320)], r * 0.85),
    ]))
    out["whitecornerbracketright"] = (0x300F, 1000, _union([
        _stroke_poly_path([(220, 40), (570, 40), (570, 460)], r * 0.85),
        _stroke_poly_path([(220, 140), (470, 140), (470, 460)], r * 0.85),
    ]))
    out["whitecornerbracketleft.vert"] = (None, 1000, _union([
        _stroke_poly_path([(200, 260), (200, 640), (640, 640)], r * 0.85),
        _stroke_poly_path([(300, 260), (300, 540), (640, 540)], r * 0.85),
    ]))
    out["whitecornerbracketright.vert"] = (None, 1000, _union([
        _stroke_poly_path([(800, 540), (800, 160), (360, 160)], r * 0.85),
        _stroke_poly_path([(700, 540), (700, 260), (360, 260)], r * 0.85),
    ]))

    # （ ） (U+FF08, U+FF09)
    out["fullwidthparenleft"] = (0xFF08, 1000, _stroke_poly_path([(710, 770), (560, 600), (510, 380), (560, 160), (710, -10)], r))
    out["fullwidthparenright"] = (0xFF09, 1000, _stroke_poly_path([(290, 770), (440, 600), (490, 380), (440, 160), (290, -10)], r))
    out["fullwidthparenleft.vert"] = (None, 1000, _stroke_poly_path([(160, 220), (330, 370), (500, 420), (670, 370), (840, 220)], r))
    out["fullwidthparenright.vert"] = (None, 1000, _stroke_poly_path([(160, 580), (330, 430), (500, 380), (670, 430), (840, 580)], r))

    # 《 》 (U+300A, U+300B)
    out["anglebracketleft"] = (0x300A, 1000, _union([
        _stroke_poly_path([(640, 740), (390, 380), (640, 20)], r * 0.92),
        _stroke_poly_path([(800, 740), (550, 380), (800, 20)], r * 0.92),
    ]))
    out["anglebracketright"] = (0x300B, 1000, _union([
        _stroke_poly_path([(360, 740), (610, 380), (360, 20)], r * 0.92),
        _stroke_poly_path([(200, 740), (450, 380), (200, 20)], r * 0.92),
    ]))
    out["anglebracketleft.vert"] = (None, 1000, _union([
        _stroke_poly_path([(160, 260), (500, 510), (840, 260)], r * 0.92),
        _stroke_poly_path([(160, 100), (500, 350), (840, 100)], r * 0.92),
    ]))
    out["anglebracketright.vert"] = (None, 1000, _union([
        _stroke_poly_path([(160, 540), (500, 290), (840, 540)], r * 0.92),
        _stroke_poly_path([(160, 700), (500, 450), (840, 700)], r * 0.92),
    ]))

    # 【 】 (U+3010, U+3011): authentic filled lenticular brackets
    def _poly_path(ring):
        pp = pathops.Path()
        pp.moveTo(*ring[0])
        for px, py in ring[1:]:
            pp.lineTo(px, py)
        pp.close()
        return pathops.simplify(pp, fix_winding=True)

    out["lenticularleft"] = (0x3010, 1000, _poly_path([(780, 780), (560, 780), (450, 620), (420, 380), (450, 140), (560, -20), (780, -20), (780, 55), (650, 155), (610, 380), (650, 605), (780, 705)]))
    out["lenticularright"] = (0x3011, 1000, _poly_path([(220, 780), (440, 780), (550, 620), (580, 380), (550, 140), (440, -20), (220, -20), (220, 55), (350, 155), (390, 380), (350, 605), (220, 705)]))
    out["lenticularleft.vert"] = (None, 1000, _poly_path([(120, 140), (120, 360), (280, 470), (500, 500), (720, 470), (880, 360), (880, 140), (805, 140), (705, 270), (500, 310), (295, 270), (195, 140)]))
    out["lenticularright.vert"] = (None, 1000, _poly_path([(120, 660), (120, 440), (280, 330), (500, 300), (720, 330), (880, 440), (880, 660), (805, 660), (705, 530), (500, 490), (295, 530), (195, 660)]))

    # — (U+2014), … (U+2026), ～ (U+FF5E), “ ” (U+201C, U+201D)
    out["emdash"] = (0x2014, 1000, _stroke_poly_path([(40, 380), (960, 380)], r))
    out["emdash.vert"] = (None, 1000, _stroke_poly_path([(500, 820), (500, -40)], r))
    out["ellipsis"] = (0x2026, 1000, _union([_circle_path(200, 380, r * 1.3), _circle_path(500, 380, r * 1.3), _circle_path(800, 380, r * 1.3)]))
    out["ellipsis.vert"] = (None, 1000, _union([_circle_path(500, 680, r * 1.3), _circle_path(500, 380, r * 1.3), _circle_path(500, 80, r * 1.3)]))
    out["fullwidthtilde"] = (0xFF5E, 1000, _stroke_poly_path([(110, 360), (260, 465), (420, 430), (580, 330), (740, 305), (890, 405)], r))
    out["quotedblleft"] = (0x201C, 500, _union([_stroke_poly_path([(210, 740), (150, 620), (160, 535)], r * 0.95), _stroke_poly_path([(360, 740), (300, 620), (310, 535)], r * 0.95)]))
    out["quotedblright"] = (0x201D, 500, _union([_stroke_poly_path([(140, 710), (185, 620), (130, 520)], r * 0.95), _stroke_poly_path([(290, 710), (335, 620), (280, 520)], r * 0.95)]))
    return out


def build_non_cjk_glyphs(r_scale, path_to_tt_fn, target_r=18.0):
    """
    Build style-matched Latin, Numerals (tabular + proportional), ASCII punct,
    and Full CJK Punctuation (+ vertical alternates).
    Returns: (glyph_order_list, cmap_dict, glyf_dict, hmtx_dict, vmtx_dict, vert_map)
    """
    # Scale Latin stem thickness harmoniously with the calligrapher's median stroke radius
    base_r = max(18.0, min(36.0, target_r * 1.38 * r_scale))
    glyph_order = []
    cmap = {}
    glyf = {}
    hmtx = {}
    vmtx = {}
    vert_map = {}

    def _add(gname, cp, adv, sk_path):
        ttg, bounds = path_to_tt_fn(sk_path)
        glyph_order.append(gname)
        if cp is not None:
            cmap[cp] = gname
        glyf[gname] = ttg
        lsb = int(round(bounds[0])) if bounds is not None else 0
        tsb = int(round(ASCENT - bounds[3])) if bounds is not None else 120
        hmtx[gname] = (int(adv), lsb)
        vmtx[gname] = (1000, tsb)

    # Space
    glyph_order.append("space")
    cmap[0x0020] = "space"
    glyf["space"] = TTGlyphPen(None).glyph()
    hmtx["space"] = (500, 0)
    vmtx["space"] = (1000, 0)

    # Numerals 0-9 (tabular default + .pnum proportional alternates)
    for ch, (adv, strokes) in _DIGIT_STROKES.items():
        paths = [_stroke_poly_path(s, base_r) for s in strokes]
        u = _union(paths)
        gname = f"digit{ch}"
        _add(gname, ord(ch), adv, u)
        # Proportional narrow variant for digit1
        if ch == "1":
            _add("digit1.pnum", None, 400, u)

    # Uppercase A-Z
    for ch, (adv, strokes) in _UPPER_STROKES.items():
        paths = [_stroke_poly_path(s, base_r * 1.04) for s in strokes]
        _add(ch, ord(ch), adv, _union(paths))

    # Lowercase a-z
    for ch, (adv, strokes) in _LOWER_STROKES.items():
        paths = [_stroke_poly_path(s, base_r * 0.96) for s in strokes]
        _add(ch, ord(ch), adv, _union(paths))

    # ASCII punctuation
    _ap_names = {
        ".": "period", ",": "comma", "!": "exclam", "?": "question",
        ":": "colon", ";": "semicolon", "-": "hyphen", "(": "parenleft",
        ")": "parenright", "/": "slash", "'": "quotesingle", '"': "quotedbl",
    }
    for ch, (adv, strokes) in _ASCII_PUNCT_STROKES.items():
        paths = [_stroke_poly_path(s, base_r * 0.94) for s in strokes]
        _add(_ap_names[ch], ord(ch), adv, _union(paths))

    # Full CJK Punctuation + vertical alternates
    cjk_p = _build_cjk_punct_paths(r_scale=r_scale * (target_r / 18.0))
    for gname, (cp, adv, sk_path) in cjk_p.items():
        _add(gname, cp, adv, sk_path)
        if gname.endswith(".vert"):
            base_g = gname[:-5]
            vert_map[base_g] = gname

    return glyph_order, cmap, glyf, hmtx, vmtx, vert_map
