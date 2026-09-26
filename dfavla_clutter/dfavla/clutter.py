"""Nested 3D geometric distractors; fixed, collidable objects, not image overlays."""
import xml.etree.ElementTree as ET

import numpy as np

COLORS = [(0.82, 0.31, 0.17, 1), (0.12, 0.48, 0.60, 1), (0.85, 0.63, 0.18, 1), (0.46, 0.35, 0.62, 1)]


def sample_layout(seed, bounds, obstacles, clearance=0.025, count=8, visible=None):
    """Generate ALL eight first, then use prefixes for paired clutter levels.

    bounds=(xmin,xmax,ymin,ymax,table_z); obstacles=(x,y,conservative_xy_radius).
    """
    rng = np.random.default_rng(seed)
    xmin, xmax, ymin, ymax, z = bounds
    out = []
    for i in range(count):
        kind = ("cylinder", "box", "sphere")[i % 3]
        radius = float(rng.uniform(0.018, 0.027))
        height = float(rng.uniform(0.035, 0.065)) if kind != "sphere" else 2 * radius
        footprint = radius * (2 ** .5 if kind == "box" else 1)
        for _ in range(10000):
            x = float(rng.uniform(xmin + footprint, xmax - footprint))
            y = float(rng.uniform(ymin + footprint, ymax - footprint))
            occupied = list(obstacles) + [(o["x"], o["y"], o["footprint"]) for o in out]
            candidate = dict(name=f"dfa_distractor_{i}", kind=kind, x=x, y=y,
                                z=z + height / 2, radius=radius, height=height,
                                footprint=footprint, rgba=COLORS[i % len(COLORS)])
            if (all(np.hypot(x - ox, y - oy) > footprint + rr + clearance for ox, oy, rr in occupied)
                    and (visible is None or visible(candidate))):
                out.append(candidate)
                break
        else:
            raise RuntimeError("Cannot place eight distractors; scene is invalid. Do not skip this episode in statistics.")
    return out


def inject_xml(xml, layout, level, render_resolution=1024, physics="anchored_collidable"):
    if level not in (0, 3, 5, 8):
        raise ValueError(level)
    if physics not in {"anchored_collidable", "anchored_visual_only"}:
        raise ValueError(f"Unknown distractor physics: {physics}")
    root = ET.fromstring(xml)
    world = root.find("worldbody")
    if world is None or any("dfa_distractor_" in e.get("name", "") for e in root.iter()):
        raise ValueError("Expected clean MuJoCo XML")
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    glob = visual.find("global")
    if glob is None:
        glob = ET.SubElement(visual, "global")
    glob.set("offwidth", str(render_resolution))
    glob.set("offheight", str(render_resolution))
    for o in layout[:level]:
        body = ET.SubElement(world, "body", name=o["name"], pos=f'{o["x"]} {o["y"]} {o["z"]}')
        r, h = o["radius"], o["height"] / 2
        size = {"cylinder": f"{r} {h}", "sphere": f"{r}", "box": f"{r} {r} {h}"}[o["kind"]]
        collision = "1" if physics == "anchored_collidable" else "0"
        ET.SubElement(body, "geom", name=o["name"] + "_geom", type=o["kind"], size=size,
                      rgba=" ".join(map(str, o["rgba"])), contype=collision, conaffinity=collision,
                      group="1", friction="0.6 0.005 0.0001")
    return ET.tostring(root, encoding="unicode")
