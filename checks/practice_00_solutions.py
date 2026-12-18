"""Worked solutions to the Module 0 practice set. Do them on paper first."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from wind import wind_from_uv, uv_from_wind

line = lambda: print("-" * 64)

print("\n=== A. components -> speed and direction ===")
for i, (u, v, hint) in enumerate([
    (0, -8,  "moving SOUTH  -> comes from NORTH"),
    (-6, 0,  "moving WEST   -> comes from EAST"),
    (3, 4,   "moving NE     -> comes from SW"),
    (-4, -3, "moving SW     -> comes from NE"),
    (5, -5,  "moving SE     -> comes from NW"),
], 1):
    s, d = wind_from_uv(float(u), float(v))
    math_angle = np.degrees(np.arctan2(v, u))
    print(f"\nA{i}. u={u:>3}, v={v:>3}   {hint}")
    print(f"    speed = hypot({u},{v}) = {float(s):.4f} m/s")
    print(f"    arctan2({v},{u}) = {math_angle:.2f} deg   (math frame, where it GOES)")
    print(f"    +180  -> {(math_angle+180)%360:.2f}      (names the FROM end)")
    print(f"    90-x  -> {float(d):.2f} deg   COMPASS")

print("\n\n=== B. speed and direction -> components ===")
for i, (spd, deg, hint) in enumerate([
    (10, 180, "from SOUTH -> air moves NORTH: v positive, u zero"),
    (6,  270, "from WEST  -> air moves EAST:  u positive, v zero"),
    (10, 45,  "from NE    -> air moves SW:    both negative"),
    (8,  315, "from NW    -> air moves SE:    u positive, v negative"),
], 1):
    u, v = uv_from_wind(float(spd), float(deg))
    print(f"\nB{i}. {spd} m/s from {deg} deg   {hint}")
    print(f"    u = {float(u):+.4f}   v = {float(v):+.4f}")

print("\n\n=== C. conceptual ===")
line()
print("C1. two 5 m/s winds, from 350 and from 10")
u1, v1 = uv_from_wind(5.0, 350.0)
u2, v2 = uv_from_wind(5.0, 10.0)
um, vm = (u1 + u2) / 2, (v1 + v2) / 2
sm, dm = wind_from_uv(um, vm)
print(f"    arithmetic mean of bearings : (350 + 10) / 2 = {(350+10)/2:.0f} deg  <- DUE SOUTH, backwards")
print(f"    u,v for 350 : ({float(u1):+.4f}, {float(v1):+.4f})")
print(f"    u,v for  10 : ({float(u2):+.4f}, {float(v2):+.4f})")
print(f"    mean u,v    : ({float(um):+.4f}, {float(vm):+.4f})")
print(f"    back to wind: {float(sm):.4f} m/s from {float(dm):.2f} deg  <- correct, due north")
print(f"""
    The u components are equal and OPPOSITE, so they cancel: the east-west
    wobble averages away. The v components survive. Speed drops to {float(sm):.3f}
    because the two vectors are not quite parallel -- some of the magnitude
    goes into the disagreement rather than the mean. That is a FEATURE:
    a direction-swinging hour SHOULD score as weaker, which is what the
    speed gate in module 3 relies on.""")
line()
print("C2. forecast 010, observation 350")
f, o = 10.0, 350.0
print(f"    naive       : {f} - {o} = {f-o:+.0f} deg   <- absurd, implies a 340 deg miss")
print(f"    wrapped     : (f - o + 180) mod 360 - 180 = {(f-o+180)%360-180:+.0f} deg")
print("""    The forecast is 20 deg CLOCKWISE of the obs. Both are essentially
    northerly; the seam at 0/360 is what breaks naive subtraction. Every
    direction metric in module 3 must wrap before averaging.""")
line()
print("C3. uv_from_wind(0, NaN)")
u, v = uv_from_wind(0.0, np.nan)
print(f"    returns ({float(u):.1f}, {float(v):.1f})")
print("""    Direction is undefined at calm, but the COMPONENTS are not: zero
    speed means zero eastward motion and zero northward motion, whatever
    bearing you nominate. NaN would mean 'unknown', and it is not unknown.
    Marking it NaN would poison any grid average for no reason.""")
print()
