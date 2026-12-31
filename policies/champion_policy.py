"""Green Hill and beyond. Follow measured inputs while the route matches RAM.

The first tick has no position on legacy retro. The next tick identifies the
start. Each plan carries periodic checks of act and position. An unexpected
life loss, large deviation or the end of the known route hands control to
the live movement controller.
"""


def get_action(state):
    global _drive
    if "_drive" not in globals():
        _drive = {"frame": 0, "plan": None}
        return "RIGHT"

    _drive["frame"] += 1
    frame = _drive["frame"]
    level = (state.get("zone", 0), state.get("act", 0))
    x, y = state.get("x_pos", 0), state.get("y_pos", 0)
    lives = state.get("lives", 3)
    if frame == 1:
        _drive["lives"] = lives
        route = _routes().get(level)
        if route:
            inputs, checks = route
            moves = inputs.split()
            _drive["plan"] = {
                "moves": moves,
                "checks": checks.split(),
                "index": 1,
                "button": moves[0][0],
                "until": int(moves[0][1:]),
            }

    plan = _drive["plan"]
    if plan is None:
        return _steer(state, _drive)
    on_path = lives >= _drive["lives"]
    _drive["lives"] = lives
    if frame == 1 or frame % 180 == 0:
        checkpoint = frame // 180
        if checkpoint < len(plan["checks"]):
            zone, act, px, py = map(int, plan["checks"][checkpoint].split(","))
            on_path = on_path and level == (zone, act) and abs(x - px) <= 48 and abs(y - py) <= 64

    if frame >= plan["until"]:
        if plan["index"] >= len(plan["moves"]):
            on_path = False
        else:
            token = plan["moves"][plan["index"]]
            plan["index"] += 1
            plan["until"] += int(token[1:])
            plan["button"] = token[0]

    if not on_path:
        _drive["plan"] = None
        return _steer(state, _drive)
    return {
        "R": "RIGHT", "J": "RIGHT,B", "D": "RIGHT,DOWN", "L": "LEFT",
        "K": "LEFT,B", "B": "B", "N": "",
    }[plan["button"]]


def _steer(state, drive):
    """Use momentum, fresh jump presses and a run-up when progress stops."""
    x = state.get("x_pos", 0)
    level = (state.get("zone"), state.get("act"))
    speed = state.get("x_velocity", 0)
    vertical = state.get("y_velocity", 0)
    if level != drive.get("level") or x < drive.get("best", x) - 600:
        drive.update(level=level, best=x, stalled=0, phase=0, hold=0)
    drive["phase"] += 1
    if x > drive["best"]:
        drive["best"] = x
        drive["stalled"] = 0
    else:
        drive["stalled"] += 1
    stalled = drive["stalled"]
    if stalled > 60:
        # Release B before jumping. A continuous held input cannot jump twice.
        recovery = (stalled - 61) % 144
        if recovery < 25:
            return "LEFT"
        if recovery < 64:
            return "RIGHT"
        if recovery < 107:
            return "RIGHT,B"
        return "RIGHT"
    if drive["hold"] > 0:
        drive["hold"] -= 1
        return "RIGHT,B"
    if state.get("level_end_bonus"):
        return "RIGHT"
    if drive["phase"] % 48 == 0 or stalled == 10 or (
        state.get("vision_context") in ("DANGER", "PIT", "SPIKES", "ENEMY")
        and abs(vertical) < 1 and drive["phase"] % 8 == 0
    ):
        drive["hold"] = 23
        return "RIGHT,B"
    if speed >= 5 and vertical >= 1:
        return "RIGHT,DOWN"
    return "RIGHT"


def _routes():
    """Each token gives a button combination and duration in emulator frames.

    The second string checks zone, act, x and y at frame 1 and every 180
    frames thereafter. Inputs include the common first RIGHT frame.
    """
    return {
        # GreenHillZone.Act1
        (0, 0): (
            (
                "R1 J15 R39 J54 R30 J58 R64 J24 R108 J40 R24 J36 R62 J46 R15 J39 R57 J31 R54 J40 R48 J60 "
                "R48 J54 R75 J45 R30 J10 R53 J55 R48 J15 R45 J40 R15 J33 R94 J54 R112 J36 R102 J7 R52 J55 "
                "R1199 J30 R40 J48 R88 J54 R5 J49 R88 J15 R119 J34 R23 J45 R5 J35 R9 J39 R40 K32 J16 R15 "
                "J60 R45 J60 R15 J45 R40 J60 R60 J7 R47 J54 K24 J24 L16 J32 R88 J60 R24 J16 R54 J7 R47 J40 "
                "R48 J63 R208 J33 R40 J40 R78 J24 K32 J22 R732 J7 R42 J54 L21 R48 J28 K37 R30 J110 R12 J51 "
                "R32 J48 L24 R27 J23 R31 J49 K47 R38 B47 D13 K14 R52 J48 D56 R26 J82 K37 R34 J40 R65 J51 R3 "
                "J25 R35 L31 R31 J26 R11 J74 L40 J45 R21 J29 K29 R46 J34 K11 R34 J19 R16 J60 R24 J52 K7 R46 "
                "J49 R9 J23 R15 J25 K18 J26 R66 K19 R29 J23 R87 J15 R33 L42 R64 J29 L13 R51 J41 R9 J52 B33 "
                "D28 K36 J9 K42 R32 J53 R20 J38 R12 B12 K14 B14 J14 N9 B5 N9 B3 N14 K14 N18 B6 R14 K10 L12 "
                "J12 B12 R10 N8 K42 N9 K1 J10 N4 B8 N2 K10 N5 K17 L26 N22 J4 N20 B8 N4 K6 N9 J1 L10 K14 L14 "
                "K10 L12 R12 N12 B14 N5 K21 N11 B1 N12 L14 N4 B6 K10 B10 N7 J3 L12 J22 R12 N12 K20 L38 N260 "
                "R66 J24 L12 N48 R1058 J19 R88 J54 B54 R49 J31 L24 J36 R12"
            ),
            (
                "0,0,80,944 0,0,597,831 0,0,1635,886 0,0,2229,844 0,0,2659,732 0,0,3063,696 0,0,3877,846 "
                "0,0,3983,873 0,0,4776,771 0,0,5567,581 0,0,6268,695 0,0,7689,603 0,0,8735,940 "
                "0,0,9767,1199 0,0,9767,1199 0,0,9767,1199 0,0,9767,1199 0,1,0,0 0,1,83,252 0,1,838,294 "
                "0,1,1465,263 0,1,2309,684 0,1,2308,632 0,1,2406,503 0,1,3220,671 0,1,3848,638 0,1,4176,620 "
                "0,1,5194,556 0,1,5948,487 0,1,6814,693 0,1,8188,845 0,1,8199,940 0,1,8231,943 0,1,8231,943 "
                "0,2,0,0 0,2,80,944 0,2,268,886 0,2,825,876 0,2,1674,947 0,2,2010,788 0,2,2166,640 "
                "0,2,3155,684 0,2,3625,625 0,2,4349,940 0,2,5086,765 0,2,5708,784 0,2,6637,870 0,2,7276,782 "
                "0,2,8127,780 0,2,9004,885 0,2,9163,876 0,2,10086,895 0,2,10459,940 0,2,10837,809 "
                "0,2,10860,829 0,2,10791,799 0,2,10858,861 0,2,10846,940 0,2,10874,940 0,2,11304,943 "
                "0,2,11304,943 0,2,11304,943 0,2,11304,943 0,2,11304,943 2,0,0,0 2,0,257,620 2,0,798,614"
            ),
        ),
        # GreenHillZone.Act2
        (0, 1): (
            (
                "R6 J55 R9 J45 R64 J16 R30 J30 R30 J24 R15 J45 R60 J40 R5 J89 R22 J58 R48 K32 J16 R93 J35 "
                "R40 J48 R30 J10 R9 J51 R30 J18 R15 J33 R30 J24 R84 J24 R48 J48 R24 J36 R15 J33 R48 J40 R40 "
                "J34 R198 J30 R168 J7 R981 J54 L21 R48 J28 K37 R30 J110 R12 J51 R32 J48 L24 R27 J23 R31 J49 "
                "K47 R38 B47 D13 K14 R52 J48 D56 R26 J82 K37 R34 J40 R65 J51 R3 J25 R35 L31 R31 J26 R11 J74 "
                "L40 J45 R21 J29 K29 R46 J34 K11 R34 J19 R16 J60 R24 J52 K7 R46 J49 R9 J23 R15 J2 R28 J108 "
                "R19 J35 K42 R48 K29 R51 J36 L13 R52 J28 L24 R63 J34 R36 K25 R63 J38 R9 J27 R56 K17 R54 J48 "
                "R3 N12 B12 K24 J12 K10 R10 L12 J14 N29 B5 N5 K9 N30 B4 N12 K26 J12 L14 K10 J10 K14 L10 N10 "
                "R14 N13 K1 N12 L10 K10 B14 K14 B10 J12 R12 J10 L14 J10 K36 J12 N1 J35 N7 K3 N12 B2 R14 B10 "
                "J12 R14 B10 K10 N12 K2 B14 L12 N3 K11 J12 N8 J6 K12 R12 N14 R10 J12 N6 K6 R10 N12 L14 K14 "
                "N8 B2 L14 K14 L12 J14 R10 B26 N10 L12 N6 K20 N18 K10 B12 N10 B4 K20 L14 K12 N1 B11 J12 R24 "
                "N4 B10 L14 J10 N5 J9 K12 N12 J10 N9 J1 R14 J24 L10 R337 J48 L12 N48 R1182 J25 R94 J114 L32 "
                "J28 R59 J55 R9 J51 R5 J55 R48 J7 R77 J36 R15 J39 R30 J24 K24 J24 R5 J43 R40 L32 J37 R39 "
                "J96 R100"
            ),
            (
                "0,1,80,252 0,1,599,262 0,1,1252,249 0,1,2261,492 0,1,2258,620 0,1,2639,509 0,1,3449,549 "
                "0,1,4291,611 0,1,5309,653 0,1,6035,461 0,1,6254,515 0,1,7094,622 0,1,8231,943 0,1,8231,943 "
                "0,1,8231,943 0,1,8231,943 0,2,0,0 0,2,94,943 0,2,376,902 0,2,1029,726 0,2,1733,881 "
                "0,2,1959,618 0,2,2384,632 0,2,3247,690 0,2,3760,881 0,2,4573,852 0,2,5265,882 0,2,5854,878 "
                "0,2,6856,940 0,2,7293,855 0,2,7987,624 0,2,8523,768 0,2,9017,931 0,2,9452,868 "
                "0,2,10384,940 0,2,10848,849 0,2,10789,813 0,2,10845,780 0,2,10802,867 0,2,10836,789 "
                "0,2,10774,930 0,2,10636,776 0,2,10888,940 0,2,10895,940 0,2,11304,943 0,2,11304,943 "
                "0,2,11304,943 0,2,11304,943 0,2,11304,943 2,0,0,0 2,0,129,613 2,0,809,606 2,0,1267,486 "
                "2,0,1518,401 2,0,2011,397 2,0,3011,596 2,0,3472,622 2,0,4033,656"
            ),
        ),
        # GreenHillZone.Act3
        (0, 2): (
            (
                "R55 J54 L21 R48 J28 K37 R30 J110 R12 J51 R32 J48 L24 R27 J23 R31 J49 K47 R38 B47 D13 K14 "
                "R52 J48 D56 R26 J82 K37 R34 J40 R65 J51 R3 J25 R35 L31 R31 J26 R11 J74 L40 J45 R21 J29 K29 "
                "R46 J34 K11 R34 J19 R16 J60 R24 J52 K7 R46 J49 R9 J23 R15 J25 K18 J26 R66 K19 R29 J23 R87 "
                "J15 R33 L42 R64 J29 L13 R51 J41 R9 J52 B33 D28 K36 J9 K42 R32 J53 R20 J38 R12 B12 K14 B14 "
                "J14 N9 B5 N9 B3 N14 K14 N18 B6 R14 K10 L12 J12 B12 R10 N8 K42 N9 K1 J10 N4 B8 N2 K10 N5 "
                "K17 L26 N22 J4 N20 B8 N4 K6 N9 J1 L10 K14 L14 K10 L12 R12 N12 B14 N5 K21 N11 B1 N12 L14 N4 "
                "B6 K10 B10 N7 J3 L12 J22 R12 N12 K20 L38 N260 R66 J24 L12 N48 R1084 J19 R88 J54 B54 R49 "
                "J31 L24 J36 R48 J15 R45 J7 R53 J60 R40 J40 L24 J16 R96 J40 R2 J52 R15 J33 R30 J10 R60 J36 "
                "R48 J54 R40 J54 R117 J51 R30 J10 R15 J45 R60 J48"
            ),
            (
                "0,2,80,944 0,2,235,939 0,2,765,876 0,2,1682,947 0,2,2042,755 0,2,2122,651 0,2,3097,684 "
                "0,2,3569,620 0,2,4288,939 0,2,5057,788 0,2,5674,791 0,2,6578,914 0,2,7231,789 0,2,8109,780 "
                "0,2,8953,829 0,2,9132,879 0,2,10029,942 0,2,10399,940 0,2,10833,784 0,2,10859,869 "
                "0,2,10771,802 0,2,10829,825 0,2,10846,940 0,2,10860,940 0,2,11304,943 0,2,11304,943 "
                "0,2,11304,943 0,2,11304,943 0,2,11304,943 2,0,0,0 2,0,101,561 2,0,805,606 2,0,909,606 "
                "2,0,1331,572 2,0,1333,573 2,0,1458,421 2,0,1461,432 2,0,2228,551 2,0,3246,617"
            ),
        ),
        # LabyrinthZone.Act1
        (1, 0): (
            (
                "R41 J60 L24 J36 R48 J54 R9 J31 R30 J30 R60 J34 R11 J55 R15 J39 R15 J50 K23 R40 J24 K56 B47 "
                "D17 R50 J39 L36 R34 J29 R53 J21 L26 R41 J24 R65 J20 R59 J24 R6 J32 N41 J28 K21 R41 J37 R26 "
                "J46 R17 J50 L20 R56 J45 R22 J37 N53 R62 L41 D15 J111 R24 J51 K29 J46 L34 R57 J87 R8 J18 "
                "R10 J50 N41 J38 R16 J32 K22 R41 J32 R17"
            ),
            (
                "1,0,96,108 1,0,629,172 1,0,1068,172 1,0,1263,228 1,0,1496,198 1,0,1356,350 1,0,1525,407 "
                "1,0,1621,492 1,0,1909,444 1,0,1941,357 1,0,2253,200 1,0,2805,607 1,0,3139,861 "
                "1,0,3258,1176 1,0,3413,1245 1,0,3597,1225"
            ),
        ),
        # LabyrinthZone.Act2
        (1, 1): (
            (
                "R10 J65 R14 B54 R64 J16 R123 J33 R9 J66 R39 J7 R77 J16 R60"
            ),
            (
                "1,1,80,236 1,1,495,213 1,1,1413,548 1,1,1388,554"
            ),
        ),
        # LabyrinthZone.Act3
        (1, 2): (
            (
                "R25 J30 R9 J39 R30 J24 R9 J15 R1 J50 R11 J41 R2 J16 K46 R48 K16 R17"
            ),
            (
                "1,2,80,748 1,2,500,691 1,2,1687,1658"
            ),
        ),
        # MarbleZone.Act1
        (2, 0): (
            (
                "R16 J45 R88 J54 B54 R49 J31 L24 J36 R48 J15 R45 J7 R53 J60 R40 J40 L24 J16 R96 J40 R2 J52 "
                "R15 J33 R30 J10 R60 J60 R5 J35 L40 R15 J33 R48 J108 R48"
            ),
            (
                "2,0,48,614 2,0,676,492 2,0,1165,585 2,0,1422,445 2,0,1772,401 2,0,2482,535 2,0,2965,716 "
                "2,0,3311,604 2,0,3986,591"
            ),
        ),
        # MarbleZone.Act2
        (2, 1): (
            (
                "R61 J40 R30 J18 R188 J48 L16 J38 K24 J36 R48"
            ),
            (
                "2,1,48,614 2,1,628,538 2,1,1386,788 2,1,1653,1036"
            ),
        ),
        # MarbleZone.Act3
        (2, 2): (
            (
                "R61 J48 R5 J55 R30 J58 R30 J30 R9 J39 R63 J33"
            ),
            (
                "2,2,48,358 2,2,631,423 2,2,1607,609"
            ),
        ),
        # ScrapBrainZone.Act1
        (5, 0): (
            (
                "R10 J39 R118 J16 R15 J39 R40 J40 R54 J26 L44 J33 R31 J36 N46 J47 N41 D33 K34 R62 J86 R21 "
                "J45 R5 J51 R46"
            ),
            (
                "5,0,48,1164 5,0,825,1106 5,0,1301,1100 5,0,1424,1104 5,0,1817,1196 5,0,2277,1301"
            ),
        ),
        # ScrapBrainZone.Act2
        (5, 1): (
            (
                "R16 J39 R48 J15 R45 J7 R24 J43 R58 L27 R40 J54 L35 R61 J31 R58"
            ),
            (
                "5,1,48,1868 5,1,788,1735 5,1,1346,1676 5,1,1700,1593"
            ),
        ),
        # SpringYardZone.Act1
        (4, 0): (
            (
                "R41 J103 R139 J34 R35 J25 B102 R108 J40 R298 J15 R137 K17 R8 J16 B13 J22 K48 D40 L58 B10 "
                "D14 K41 B44 R46 L25 R42 J39 K13 R34 J49 N29 J46 K10 R54 J31 R61 J22 R28 J105 L39 R39 J30 "
                "K10 R28 J73 K18 R42 J72 L38 R33 J52 R2 J32 N20 R27 K17 R63 J40 K36 R59 J39 L21 R25 J25 R26 "
                "J23 K36 J50 R11 J52 R5 J17 R23 N28 J12 R21 J25 R18 J46 N18 D41 R26 J28 R9 J32"
            ),
            (
                "4,0,48,957 4,0,683,953 4,0,707,766 4,0,821,382 4,0,1211,254 4,0,1516,415 4,0,1648,228 "
                "4,0,1916,360 4,0,1827,423 4,0,1972,505 4,0,2635,870 4,0,3289,957 4,0,3774,1079 "
                "4,0,4244,1125 4,0,4574,1163 4,0,5046,1087 4,0,5283,1165 4,0,5727,1157 4,0,6090,934 "
                "4,0,6739,891"
            ),
        ),
        # SpringYardZone.Act2
        (4, 1): (
            (
                "R41 J67 R165 J10 B108 K32 J28 K24 J24 B40 R30 J30 R30 J10 R55 J32 R62 J39 R49 J31 R30 J18 "
                "R15 J25 R24 J30 R100 J54 R69 J45 R108 J54 R2 J46 R24 J37 R56 J45 R162 L24 J16 R15 J33 R80 "
                "J40 R88 J48 R140 K24 J30 K16 J44 B48 R54 L54 R48 L40 R15 J25 R24 J36 R40 J48 R94 J48 R9 "
                "J66 R63 J16 R48 B48 R15 J33 R57 J39 R72 J30 R65 J55 R9 J31 R24 J36 R48 J60 R107 J55 R102 "
                "J55 R218 J55 R48 J15 R153 K32 J28 R735 J40 R80 J60 R96 J60 R282 K16 J32 K24 J24 R130 J30 "
                "R114 J48 R9 J51 R2 J58 R30 J30 R60"
            ),
            (
                "4,1,48,445 4,1,708,445 4,1,757,445 4,1,801,528 4,1,1698,1345 4,1,2186,1343 4,1,2502,1357 "
                "4,1,2967,1469 4,1,3388,1418 4,1,3818,1484 4,1,4181,1420 4,1,4413,1420 4,1,5244,1410 "
                "4,1,5316,1448 4,1,5365,1086 4,1,5314,1059 4,1,5632,777 4,1,5717,727 4,1,5690,753 "
                "4,1,6226,785 4,1,6797,904 4,1,7383,955 4,1,8358,932 4,1,8833,852 4,1,9314,1344 "
                "4,1,10303,1362 4,1,10767,1378 4,1,10792,1469 4,1,10792,1469 4,2,10792,1469 4,2,48,236 "
                "4,2,634,241 4,2,1633,702 4,2,2037,1041 4,2,2036,1009 4,2,2376,957 4,2,2997,1165 "
                "4,2,3544,1357"
            ),
        ),
        # SpringYardZone.Act3
        (4, 2): (
            (
                "R31 J30 R96 J48 R95 J45 R5 J55 R114 L54 R2 J38 R94 K24 J24 K16 J24 R107 J55 R60 J48 R15 "
                "J39 R100"
            ),
            (
                "4,2,48,236 4,2,718,230 4,2,1725,832 4,2,2030,1233 4,2,2028,1003 4,2,2385,992 4,2,3083,1165"
            ),
        ),
        # StarLightZone.Act1
        (3, 0): (
            (
                "R25 J31 R39 J15 R34 J31 R96 J7 R41 J7 R41 J7 R93 J7 R56 J39 R5 J55 R90 J24 R5 J55 R94 J63 "
                "R69 J31 R47 J15 R139 J40 R5 J35 R60 J60 R84 J24 R15 J39 R54 J60 R63 J39 R30 J24 R75 J39 R9 "
                "J47 R5 J36 K28 R19 K119 L35 K11 R41 J40 K17 D44 R13 J45 R1 J32"
            ),
            (
                "3,0,64,716 3,0,746,528 3,0,911,460 3,0,1159,528 3,0,2044,977 3,0,2184,942 3,0,2701,1727 "
                "3,0,3318,1740 3,0,4296,1560 3,0,4660,1620 3,0,5109,1311 3,0,5575,1100 3,0,5885,931 "
                "3,0,5467,844 3,0,5949,708"
            ),
        ),
        # StarLightZone.Act2
        (3, 1): (
            (
                "R55 J48 R123 J48 R48 J45 R160 J40 R48 J48 R162 J60 R24 J36 R65 J35 R15 J39 R40 J7 R52 J55 "
                "R30 J30 R54 J48 R5 J35 R15 J33 R5 J35 R2 J46 R59 J35 R24 J16 R78 J30 R2 J38 R15 J25 R30 "
                "J24 R78 J30 R168 J60 R60 J15 R39 J15 R38 J55 R15 J33 R138 J30 R123 J25 L24 J16 L32 J22 L78 "
                "J37 R212 J43 K32 J8 R687 J40 R50 J46 R40 J48 R30 J24 R63 J45 R78 J24 R48 J40 R88 J48 R24 "
                "J16 R65 J49 R24 J36"
            ),
            (
                "3,1,64,332 3,1,646,184 3,1,1467,437 3,1,1802,658 3,1,2433,588 3,1,3121,460 3,1,3476,602 "
                "3,1,3981,455 3,1,4066,334 3,1,4841,460 3,1,5426,443 3,1,5653,241 3,1,6133,479 3,1,6455,568 "
                "3,1,6850,912 3,1,7772,799 3,1,7835,783 3,1,7619,821 3,1,8442,716 3,1,8474,716 3,1,8487,716 "
                "3,1,8487,716 3,2,0,0 3,2,200,327 3,2,1221,936 3,2,1827,1183 3,2,2007,1105 3,2,2343,1023"
            ),
        ),
        # StarLightZone.Act3
        (3, 2): (
            (
                "R10 J31 R48 J7 R62 J33 R48 J7 R62 J25 R15 J79 R15 J93 R88 J69 R209 J46 R24 J30 R48 J47 R38 "
                "J35 R60"
            ),
            (
                "3,2,64,332 3,2,790,359 3,2,1728,1228 3,2,2066,1182 3,2,2124,1193 3,2,2129,1188 "
                "3,2,2315,1005"
            ),
        ),
    }
