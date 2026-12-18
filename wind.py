import numpy as np


# The angle transform below is a REFLECTION, so it is its own inverse:
# applying it twice returns the original value. That is why the same
# expression appears in both functions.
def _flip_frame(deg):
    """Math-frame 'toward' angle <-> compass 'from' bearing, in degrees."""
    return (90 - (deg + 180)) % 360


def wind_from_uv(u, v):
    #u = eastward wind component
    #v = northward wind component
    # u and v opperate as carteasan cordinates.
    # real compass directions (0 = north, 90 = east
    #                         180 = south, 270 = west)

    #np.arctan2(v,u) does arctan(y/x) -- math frame, points where air is GOING
    direction = np.degrees(np.arctan2(v, u))
    # +180 names the other end of the arrow (where the air comes FROM),
    # 90 - x re-expresses it as a compass bearing
    direction = _flip_frame(direction)
    #radius (v^2 + u^2)^.5
    speed = np.hypot(u, v)

    # A zero-length vector has no angle: mark it undefined rather than
    # returning the arbitrary value arctan2(0, 0) produces.
    direction = np.where(speed == 0, np.nan, direction)
    return (speed, direction)


#inverse of wind_from_uv
def uv_from_wind(speed, direction):
    # Undo both rules at once to recover the math-frame angle.
    theta = np.radians(_flip_frame(direction))
    u = np.cos(theta) * speed
    v = np.sin(theta) * speed

    # Calm is NOT undefined here: a wind of zero speed has zero eastward
    # and zero northward motion, whatever direction you name it.
    u = np.where(speed == 0, 0.0, u)
    v = np.where(speed == 0, 0.0, v)
    return (u, v)
