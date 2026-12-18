"""Blender-ready 3D Gaussian Splat (.ply) post-processor and importer generator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


@dataclass(frozen=True)
class PlyPostprocessReport:
    """Summary of 3DGS PLY cleanup and Blender alignment."""

    input_path: Path
    output_path: Path
    blender_script_path: Path | None
    initial_splats: int
    final_splats: int
    removed_splats: int
    file_size_mb: float


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _quat_mul(q1: tuple[float, float, float, float], q2: np.ndarray) -> np.ndarray:
    """Multiply a single quaternion (w, x, y, z) by an (N, 4) array of quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    out = np.stack([w, x, y, z], axis=1)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return out / norms


def generate_blender_import_script(ply_path: Path, script_path: Path) -> Path:
    """Generate a standalone Blender Python script to import the 3DGS .ply with true colors."""
    ply_posix = ply_path.resolve().as_posix()
    script = f'''"""Import 3D Gaussian Splat (.ply) into Blender as a colored point cloud / mesh.
Works in Blender 3.6+ and 4.x with zero external add-ons required.
For full Gaussian splat rendering (ellipsoids/SH), you can also import the .ply directly
using Kiri Engine 3DGS Render or the 3DGS Blender Add-on.
"""

import struct
from pathlib import Path
import bpy

PLY_PATH = Path(r"{ply_posix}")
SH_C0 = 0.28209479177387814


def read_3dgs_ply(filepath: Path):
    with open(filepath, "rb") as f:
        header_lines = []
        while True:
            line = f.readline().decode("ascii", errors="strict").strip()
            header_lines.append(line)
            if line == "end_header":
                break

        vertex_count = 0
        props = []
        in_vertex = False
        for line in header_lines:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    vertex_count = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                props.append((parts[1], parts[2]))

        type_map = {{
            "float": "f",
            "float32": "f",
            "double": "d",
            "uchar": "B",
            "uint8": "B",
            "int": "i",
            "int32": "i",
        }}
        fmt = "<" + "".join(type_map[t] for t, _ in props)
        stride = struct.calcsize(fmt)
        prop_names = [name for _, name in props]
        idx_x = prop_names.index("x")
        idx_y = prop_names.index("y")
        idx_z = prop_names.index("z")
        has_dc = all(k in prop_names for k in ("f_dc_0", "f_dc_1", "f_dc_2"))
        if has_dc:
            idx_r = prop_names.index("f_dc_0")
            idx_g = prop_names.index("f_dc_1")
            idx_b = prop_names.index("f_dc_2")

        verts = []
        colors = []
        raw = f.read(vertex_count * stride)
        for offset in range(0, len(raw), stride):
            vals = struct.unpack_from(fmt, raw, offset)
            verts.append((vals[idx_x], vals[idx_y], vals[idx_z]))
            if has_dc:
                r = max(0.0, min(1.0, 0.5 + SH_C0 * vals[idx_r]))
                g = max(0.0, min(1.0, 0.5 + SH_C0 * vals[idx_g]))
                b = max(0.0, min(1.0, 0.5 + SH_C0 * vals[idx_b]))
                colors.append((r, g, b, 1.0))
        return verts, colors


def import_splat_to_blender(filepath: Path):
    verts, colors = read_3dgs_ply(filepath)
    mesh = bpy.data.meshes.new(filepath.stem)
    mesh.from_pydata(verts, [], [])
    mesh.update()

    if colors:
        attr = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
        flat = [c for rgba in colors for c in rgba]
        attr.data.foreach_set("color", flat)

    obj = bpy.data.objects.new(filepath.stem, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    print(f"Imported {{len(verts)}} Gaussian splat points from {{filepath}}")


if __name__ == "__main__":
    import_splat_to_blender(PLY_PATH)
'''
    script_path.write_text(script, encoding="utf-8")
    return script_path


def postprocess_ply_for_blender(
    input_ply: Path,
    output_ply: Path,
    align_z_up: bool = True,
    center_at_origin: bool = True,
    prune_floaters: bool = True,
    min_opacity: float = 0.015,
    outlier_std_factor: float = 3.2,
    generate_script: bool = True,
) -> PlyPostprocessReport:
    """Clean a 3DGS .ply file, align coordinates to Blender Z-up, and export binary .ply."""
    ply = PlyData.read(str(input_ply))
    if "vertex" not in ply:
        raise ValueError(f"PLY file missing 'vertex' element: {input_ply}")

    vdata = ply["vertex"].data
    names = list(vdata.dtype.names or ())
    initial_count = len(vdata)

    if initial_count == 0:
        raise ValueError(f"PLY file contains 0 vertices: {input_ply}")

    mask = np.ones(initial_count, dtype=bool)

    # 1. Remove any NaN/Inf values across float fields
    for name in names:
        col = vdata[name]
        if np.issubdtype(col.dtype, np.floating):
            mask &= np.isfinite(col)

    # 2. Prune ultra-low opacity floaters & spatial outliers
    if prune_floaters:
        if "opacity" in names:
            alpha = _sigmoid(vdata["opacity"].astype(np.float64))
            mask &= alpha >= float(min_opacity)

        if all(k in names for k in ("x", "y", "z")) and np.sum(mask) > 16:
            pts = np.stack(
                [vdata["x"][mask], vdata["y"][mask], vdata["z"][mask]], axis=1
            ).astype(np.float64)
            med = np.median(pts, axis=0)
            dists = np.linalg.norm(pts - med, axis=1)
            # Use inner 98% to estimate spread robustly without clipping legitimate tails
            p98 = np.percentile(dists, 98)
            core = dists[dists <= p98]
            std = float(np.std(core)) if len(core) > 0 else float(np.std(dists))
            med_dist = float(np.median(dists))
            max_dist = med_dist + max(1e-4, float(outlier_std_factor) * std)

            full_pts = np.stack([vdata["x"], vdata["y"], vdata["z"]], axis=1).astype(np.float64)
            full_dists = np.linalg.norm(full_pts - med, axis=1)
            mask &= full_dists <= max_dist

    filtered = np.array(vdata[mask], copy=True)
    final_count = len(filtered)
    if final_count == 0:
        # Fallback if pruning was too aggressive
        filtered = np.array(vdata, copy=True)
        final_count = len(filtered)

    # 3. Coordinate alignment: COLMAP (Y-down, Z-forward) -> Blender (Z-up, Y-forward)
    # Rotation -90 deg around X: x' = x, y' = z, z' = -y
    if align_z_up and all(k in names for k in ("x", "y", "z")):
        x = filtered["x"].copy()
        y = filtered["y"].copy()
        z = filtered["z"].copy()
        filtered["x"] = x
        filtered["y"] = z
        filtered["z"] = -y

        if all(k in names for k in ("nx", "ny", "nz")):
            nx = filtered["nx"].copy()
            ny = filtered["ny"].copy()
            nz = filtered["nz"].copy()
            filtered["nx"] = nx
            filtered["ny"] = nz
            filtered["nz"] = -ny

        if all(k in names for k in ("rot_0", "rot_1", "rot_2", "rot_3")):
            q_old = np.stack(
                [
                    filtered["rot_0"],
                    filtered["rot_1"],
                    filtered["rot_2"],
                    filtered["rot_3"],
                ],
                axis=1,
            ).astype(np.float64)
            half_sqrt2 = float(np.sqrt(2.0) / 2.0)
            q_rx_neg90 = (half_sqrt2, -half_sqrt2, 0.0, 0.0)
            q_new = _quat_mul(q_rx_neg90, q_old).astype(np.float32)
            filtered["rot_0"] = q_new[:, 0]
            filtered["rot_1"] = q_new[:, 1]
            filtered["rot_2"] = q_new[:, 2]
            filtered["rot_3"] = q_new[:, 3]

    # 4. Center at origin using median position
    if center_at_origin and all(k in names for k in ("x", "y", "z")):
        cx = float(np.median(filtered["x"]))
        cy = float(np.median(filtered["y"]))
        cz = float(np.median(filtered["z"]))
        filtered["x"] -= cx
        filtered["y"] -= cy
        filtered["z"] -= cz

    output_ply.parent.mkdir(parents=True, exist_ok=True)
    new_elem = PlyElement.describe(filtered, "vertex")
    PlyData([new_elem], text=False).write(str(output_ply))

    script_path: Path | None = None
    if generate_script:
        script_path = output_ply.with_name(f"{output_ply.stem}_import_blender.py")
        generate_blender_import_script(output_ply, script_path)

    size_mb = output_ply.stat().st_size / (1024 * 1024)
    return PlyPostprocessReport(
        input_path=input_ply,
        output_path=output_ply,
        blender_script_path=script_path,
        initial_splats=initial_count,
        final_splats=final_count,
        removed_splats=initial_count - final_count,
        file_size_mb=size_mb,
    )
