"""Visualize deterministic rollouts from a trained decomposition SAC checkpoint."""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import trimesh
from stable_baselines3 import SAC

from observation.split_policy import part_aabb_diagonal
from rl_pd.envs import PartDecompositionEnv
from rl_pd.train.train_new_decomposition import (
    ROOT,
    GraphFeatureExtractor,
    _as_abs,
    _parse_devices,
)


COLORS = np.array(
    [
        [230, 57, 70, 235],
        [29, 53, 87, 235],
        [69, 123, 157, 235],
        [42, 157, 143, 235],
        [233, 196, 106, 235],
        [244, 162, 97, 235],
        [131, 56, 236, 235],
        [255, 0, 110, 235],
        [58, 134, 255, 235],
        [128, 185, 24, 235],
        [255, 190, 11, 235],
        [102, 155, 188, 235],
    ],
    dtype=np.uint8,
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "item"


def _relative_html_path(path_value: str | Path | None, out_dir: Path) -> str:
    if not path_value:
        return ""
    path = Path(_as_abs(path_value))
    try:
        return path.resolve().relative_to(out_dir.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _latest_zip(paths: Iterable[Path]) -> Path:
    candidates = [path for path in paths if path.is_file() and path.suffix == ".zip"]
    if not candidates:
        raise FileNotFoundError("No checkpoint zip files found")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def resolve_checkpoint(value: str) -> Path:
    if value.lower() == "latest":
        return _latest_zip((ROOT / "rl_pd" / "outputs").glob("**/models/*.zip")).resolve()

    path = Path(_as_abs(value))
    if path.is_file():
        return path.resolve()
    if path.is_dir():
        model_dir = path / "models" if (path / "models").is_dir() else path
        return _latest_zip(model_dir.glob("*.zip")).resolve()
    raise FileNotFoundError(f"Checkpoint not found: {path}")


def resolve_config(checkpoint: Path, explicit_config: str | None) -> Path:
    if explicit_config:
        config = Path(_as_abs(explicit_config))
        if not config.is_file():
            raise FileNotFoundError(f"Run config not found: {config}")
        return config.resolve()

    run_dir = checkpoint.parent.parent
    candidates = [run_dir / "run_config.json"]
    candidates.extend(sorted(run_dir.glob("run_config_resume_*.json"), reverse=True))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"No run_config*.json found next to checkpoint run: {run_dir}")


def load_run_config(path: Path) -> Dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if "mesh_paths" not in config or "env" not in config:
        raise ValueError(f"Invalid run config: {path}")
    config["mesh_paths"] = [_as_abs(p) for p in config["mesh_paths"]]
    env = dict(config["env"])
    for key in ("semantic_cache_dir", "gnn_checkpoint_path"):
        if env.get(key):
            env[key] = _as_abs(env[key])
    config["env"] = env
    return config


def colorized_scene(parts: Sequence[Any]) -> trimesh.Scene:
    scene = trimesh.Scene()
    for idx, entry in enumerate(parts):
        mesh = entry.mesh.copy()
        color = COLORS[idx % len(COLORS)]
        mesh.visual.face_colors = np.tile(color, (len(mesh.faces), 1))
        name = _safe_name(f"{idx:03d}_{entry.part_id}")
        scene.add_geometry(mesh, geom_name=name, node_name=name)
    return scene


def export_parts(parts: Sequence[Any], out_dir: Path) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []
    for idx, entry in enumerate(parts):
        path = out_dir / f"part_{idx:03d}_{_safe_name(entry.part_id)}.obj"
        entry.mesh.export(path)
        paths.append(str(path.resolve()))
    return paths


def render_parts_png(
    parts: Sequence[Any],
    image_path: Path,
    *,
    title: str,
    max_faces_per_part: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(10, 8), dpi=150)
    ax = fig.add_subplot(111, projection="3d")

    all_vertices = []
    for idx, entry in enumerate(parts):
        mesh = entry.mesh
        if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
            continue
        faces = np.asarray(mesh.faces)
        if max_faces_per_part > 0 and len(faces) > max_faces_per_part:
            face_idx = np.linspace(0, len(faces) - 1, max_faces_per_part, dtype=np.int64)
            faces = faces[face_idx]
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        all_vertices.append(verts)
        triangles = verts[faces]
        rgba = COLORS[idx % len(COLORS)].astype(np.float64) / 255.0
        collection = Poly3DCollection(
            triangles,
            facecolors=[rgba],
            edgecolors="none",
            linewidths=0.0,
        )
        ax.add_collection3d(collection)

    if all_vertices:
        vertices = np.concatenate(all_vertices, axis=0)
        lo = vertices.min(axis=0)
        hi = vertices.max(axis=0)
        center = (lo + hi) * 0.5
        radius = max(float(np.max(hi - lo)) * 0.55, 1e-8)
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        ax.set_zlim(center[2] - radius, center[2] + radius)

    ax.view_init(elev=24, azim=-58)
    ax.set_title(title)
    ax.set_axis_off()
    fig.tight_layout(pad=0)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(image_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def snapshot(
    parts: Sequence[Any],
    out_dir: Path,
    name: str,
    *,
    render_png: bool,
    max_faces_per_part: int,
    title: str,
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    result: Dict[str, str] = {}

    glb_path = out_dir / f"{name}.glb"
    colorized_scene(parts).export(glb_path)
    result["glb"] = str(glb_path.resolve())

    if render_png:
        png_path = out_dir / f"{name}.png"
        render_parts_png(
            parts,
            png_path,
            title=title,
            max_faces_per_part=max_faces_per_part,
        )
        result["png"] = str(png_path.resolve())
    return result


def html_index(out_dir: Path, summaries: Sequence[Dict[str, Any]]) -> None:
    rows = []
    for summary in summaries:
        model_id = str(summary["model_id"])
        viewer_id = f"viewer_{_safe_name(model_id)}"
        final_png = summary.get("final_snapshot", {}).get("png")
        rel_png = _relative_html_path(final_png, out_dir)
        part_urls = [_relative_html_path(path, out_dir) for path in summary.get("part_files", [])]
        part_links = " ".join(
            f"<a href=\"{html.escape(url)}\">part {idx:03d}</a>"
            for idx, url in enumerate(part_urls)
        )
        status = "success" if summary.get("success") else "failure"
        viewer = (
            f"<div id=\"{viewer_id}\" class=\"obj-viewer\" "
            f"data-parts=\"{html.escape(json.dumps(part_urls), quote=True)}\"></div>"
            if part_urls
            else "<p>No final part OBJ files were exported.</p>"
        )
        rows.append(
            "\n".join(
                [
                    "<section>",
                    f"<h2>{html.escape(model_id)} - {status}</h2>",
                    f"<p>steps={summary['steps_taken']}, parts={summary['num_parts']}, "
                    f"printable={summary.get('printable_ratio', 0.0):.3f}, "
                    f"terminal={summary.get('terminal_reason', '')}</p>",
                    viewer,
                    f"<p>{part_links} <a href=\"{html.escape(Path(summary['model_id']).as_posix())}/summary.json\">summary.json</a></p>",
                    (
                        f"<details><summary>PNG fallback</summary>"
                        f"<img src=\"{html.escape(rel_png)}\" style=\"max-width:960px;width:100%;\">"
                        f"</details>"
                        if rel_png
                        else ""
                    ),
                    "</section>",
                ]
            )
        )
    html_doc = "\n".join(
        [
            "<!doctype html>",
            "<meta charset=\"utf-8\">",
            "<title>RL PD checkpoint rollout</title>",
            "<style>body{font-family:Arial,sans-serif;margin:24px;}"
            "section{margin-bottom:44px;}a{margin-right:12px;}"
            ".obj-viewer{width:100%;height:680px;background:#f7f7f7;border:1px solid #ddd;position:relative;}"
            ".obj-viewer canvas{width:100%;height:100%;display:block;}"
            ".obj-viewer .status{position:absolute;left:12px;top:10px;background:rgba(255,255,255,.85);padding:6px 8px;font-size:13px;}"
            "img{border:1px solid #ddd;}</style>",
            "<h1>RL PD checkpoint rollout</h1>",
            "<p>This viewer loads exported final part OBJ meshes directly. Drag to rotate, wheel to zoom.</p>",
            *rows,
            _obj_viewer_script(),
        ]
    )
    (out_dir / "index.html").write_text(html_doc, encoding="utf-8")


def _obj_viewer_script() -> str:
    return r"""
<script>
(() => {
  const COLORS = [[230,57,70],[29,53,87],[69,123,157],[42,157,143],[233,196,106],[244,162,97],[131,56,236],[255,0,110],[58,134,255],[128,185,24]];
  function parseOBJ(text, color) {
    const verts = [];
    const pos = [], nor = [], col = [];
    const lines = text.split(/\r?\n/);
    function addTri(a, b, c) {
      const A = verts[a], B = verts[b], C = verts[c];
      if (!A || !B || !C) return;
      const ux = B[0]-A[0], uy = B[1]-A[1], uz = B[2]-A[2];
      const vx = C[0]-A[0], vy = C[1]-A[1], vz = C[2]-A[2];
      let nx = uy*vz-uz*vy, ny = uz*vx-ux*vz, nz = ux*vy-uy*vx;
      const nl = Math.hypot(nx, ny, nz) || 1; nx/=nl; ny/=nl; nz/=nl;
      for (const P of [A,B,C]) {
        pos.push(P[0], P[1], P[2]);
        nor.push(nx, ny, nz);
        col.push(color[0]/255, color[1]/255, color[2]/255);
      }
    }
    for (const line of lines) {
      if (line.startsWith('v ')) {
        const p = line.trim().split(/\s+/);
        verts.push([Number(p[1]), Number(p[2]), Number(p[3])]);
      } else if (line.startsWith('f ')) {
        const ids = line.trim().split(/\s+/).slice(1).map(tok => {
          const raw = Number(tok.split('/')[0]);
          return raw < 0 ? verts.length + raw : raw - 1;
        });
        for (let i=1; i+1<ids.length; i++) addTri(ids[0], ids[i], ids[i+1]);
      }
    }
    return {pos, nor, col};
  }
  function shader(gl, type, src) {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  function program(gl) {
    const vs = shader(gl, gl.VERTEX_SHADER, `
      attribute vec3 p; attribute vec3 n; attribute vec3 c;
      uniform mat4 mvp; uniform mat4 model;
      varying vec3 vc; varying vec3 vn;
      void main(){ vc=c; vn=mat3(model)*n; gl_Position=mvp*vec4(p,1.0); }
    `);
    const fs = shader(gl, gl.FRAGMENT_SHADER, `
      precision mediump float; varying vec3 vc; varying vec3 vn;
      void main(){ vec3 L=normalize(vec3(.35,.6,.72)); float d=max(dot(normalize(vn),L),.25); gl_FragColor=vec4(vc*d,1.0); }
    `);
    const pr = gl.createProgram(); gl.attachShader(pr, vs); gl.attachShader(pr, fs); gl.linkProgram(pr);
    if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(pr));
    return pr;
  }
  function matMul(a,b){ const r=new Float32Array(16); for(let i=0;i<4;i++)for(let j=0;j<4;j++)r[i*4+j]=a[i*4+0]*b[0*4+j]+a[i*4+1]*b[1*4+j]+a[i*4+2]*b[2*4+j]+a[i*4+3]*b[3*4+j]; return r; }
  function perspective(fov, asp, near, far){ const f=1/Math.tan(fov/2), nf=1/(near-far); return new Float32Array([f/asp,0,0,0,0,f,0,0,0,0,(far+near)*nf,-1,0,0,2*far*near*nf,0]); }
  function rotX(a){ const c=Math.cos(a),s=Math.sin(a); return new Float32Array([1,0,0,0,0,c,s,0,0,-s,c,0,0,0,0,1]); }
  function rotY(a){ const c=Math.cos(a),s=Math.sin(a); return new Float32Array([c,0,-s,0,0,1,0,0,s,0,c,0,0,0,0,1]); }
  function trans(z){ return new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,z,1]); }
  async function initViewer(root) {
    const status = document.createElement('div'); status.className='status'; status.textContent='loading OBJ...'; root.appendChild(status);
    const canvas = document.createElement('canvas'); root.appendChild(canvas);
    const partUrls = JSON.parse(root.dataset.parts || '[]');
    let pos=[], nor=[], col=[];
    function appendArray(dst, src) {
      for (let i = 0; i < src.length; i++) dst.push(src[i]);
    }
    for (let i=0; i<partUrls.length; i++) {
      const txt = await (await fetch(partUrls[i])).text();
      const parsed = parseOBJ(txt, COLORS[i % COLORS.length]);
      appendArray(pos, parsed.pos);
      appendArray(nor, parsed.nor);
      appendArray(col, parsed.col);
      status.textContent = `loaded ${i+1}/${partUrls.length} parts`;
    }
    if (!pos.length) { status.textContent='no triangles'; return; }
    let min=[Infinity,Infinity,Infinity], max=[-Infinity,-Infinity,-Infinity];
    for (let i=0; i<pos.length; i+=3) for (let k=0;k<3;k++){ min[k]=Math.min(min[k],pos[i+k]); max[k]=Math.max(max[k],pos[i+k]); }
    const cen=[(min[0]+max[0])/2,(min[1]+max[1])/2,(min[2]+max[2])/2];
    const scale=2.0/Math.max(max[0]-min[0], max[1]-min[1], max[2]-min[2], 1e-9);
    for (let i=0; i<pos.length; i+=3){ pos[i]=(pos[i]-cen[0])*scale; pos[i+1]=(pos[i+1]-cen[1])*scale; pos[i+2]=(pos[i+2]-cen[2])*scale; }
    const gl = canvas.getContext('webgl');
    if (!gl) { status.textContent='WebGL unavailable'; return; }
    const pr = program(gl); gl.useProgram(pr);
    function bind(name, data) {
      const buf=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
      const loc=gl.getAttribLocation(pr,name); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc,3,gl.FLOAT,false,0,0);
    }
    bind('p',pos); bind('n',nor); bind('c',col);
    const mvpLoc=gl.getUniformLocation(pr,'mvp'), modelLoc=gl.getUniformLocation(pr,'model');
    let rx=-0.55, ry=0.75, zoom=-6.0, dragging=false, lx=0, ly=0;
    canvas.addEventListener('mousedown',e=>{dragging=true; lx=e.clientX; ly=e.clientY;});
    window.addEventListener('mouseup',()=>dragging=false);
    window.addEventListener('mousemove',e=>{ if(!dragging)return; ry+=(e.clientX-lx)*0.01; rx+=(e.clientY-ly)*0.01; lx=e.clientX; ly=e.clientY;});
    canvas.addEventListener('wheel',e=>{e.preventDefault(); zoom += e.deltaY*0.006; zoom=Math.max(-40,Math.min(-1.2,zoom));},{passive:false});
    function draw(){
      const w=root.clientWidth, h=root.clientHeight; canvas.width=w*devicePixelRatio; canvas.height=h*devicePixelRatio; gl.viewport(0,0,canvas.width,canvas.height);
      gl.enable(gl.DEPTH_TEST); gl.clearColor(.97,.97,.97,1); gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
      const model=matMul(rotY(ry),rotX(rx)); const mvp=matMul(perspective(0.72,w/h,.1,100), matMul(trans(zoom), model));
      gl.uniformMatrix4fv(mvpLoc,false,mvp); gl.uniformMatrix4fv(modelLoc,false,model);
      gl.drawArrays(gl.TRIANGLES,0,pos.length/3);
      status.textContent = `${partUrls.length} parts, ${(pos.length/9)|0} triangles`;
      requestAnimationFrame(draw);
    }
    draw();
  }
  for (const root of document.querySelectorAll('.obj-viewer')) initViewer(root).catch(err => { root.textContent = 'viewer error: ' + err.message; });
})();
</script>
"""


def make_env_kwargs(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    env_kwargs = dict(config["env"])
    if args.fast:
        env_kwargs["enable_semantic"] = False
        env_kwargs["use_build_orientation"] = False
    if args.env_cuda_devices is not None:
        env_kwargs["env_cuda_devices"] = _parse_devices(args.env_cuda_devices)
    env_kwargs["suppress_decomposition_logs"] = not args.show_decomposition_logs
    return env_kwargs


def _parse_net_arch(value: Any) -> List[int]:
    if value is None:
        return [512, 512, 256]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return [512, 512, 256]
        if text.startswith("["):
            value = json.loads(text)
        else:
            value = [item.strip() for item in text.split(",") if item.strip()]
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"Unsupported net_arch value in run_config: {value!r}")
    try:
        return [int(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid net_arch value in run_config: {value!r}") from exc


def load_sac_model(checkpoint: Path, config: Dict[str, Any], device: str) -> SAC:
    training = dict(config.get("training", {}))
    observation_mode = training.get("observation_mode") or config.get("env", {}).get("observation_mode")
    net_arch = _parse_net_arch(training.get("net_arch"))
    policy_kwargs: Dict[str, Any] = {"net_arch": net_arch}
    if observation_mode == "graph_e2e":
        policy_kwargs.update(
            {
                "features_extractor_class": GraphFeatureExtractor,
                "features_extractor_kwargs": {
                    "gnn_hidden": int(training.get("gnn_hidden", 256)),
                    "gnn_layers": int(training.get("gnn_layers", 3)),
                },
            }
        )

    learning_rate = float(training.get("learning_rate", 3e-4))
    custom_objects = {
        "policy_kwargs": policy_kwargs,
        "learning_rate": learning_rate,
        "lr_schedule": lambda _: learning_rate,
    }
    return SAC.load(str(checkpoint), device=device, custom_objects=custom_objects)


def run_one(
    model: SAC,
    mesh_path: str,
    env_kwargs: Dict[str, Any],
    out_dir: Path,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    env = PartDecompositionEnv([mesh_path], rank=0, **env_kwargs)
    obs, reset_info = env.reset(seed=args.seed, options={"mesh_index": 0})
    model_id = _safe_name(str(reset_info["model_id"]))
    model_dir = out_dir / model_id
    model_dir.mkdir(parents=True, exist_ok=True)
    snapshots_dir = model_dir / "snapshots"

    if args.export_original and env.original_mesh is not None:
        env.original_mesh.export(model_dir / "original.obj")

    initial_snapshot = snapshot(
        env.parts,
        snapshots_dir,
        "step_000_initial",
        render_png=args.render,
        max_faces_per_part=args.max_faces_per_part,
        title=f"{model_id} initial",
    )

    steps: List[Dict[str, Any]] = []
    last_info: Dict[str, Any] = {}
    terminated = False
    truncated = False
    for step_idx in range(1, args.max_steps + 1):
        part_diags = np.array([part_aabb_diagonal(entry.mesh) for entry in env.parts], dtype=np.float64) if env.parts else np.array([], dtype=np.float64)
        selected_index = env._select_part_index() if env.parts else -1
        selected = env.parts[selected_index] if env.parts else None
        selected_id = selected.part_id if selected is not None else ""
        selected_part_diag = float(part_diags[selected_index]) if selected is not None else 0.0
        max_part_diag = float(np.max(part_diags)) if part_diags.size else 0.0
        origin = np.zeros(3, dtype=np.float64)
        normal = np.zeros(3, dtype=np.float64)
        action, _ = model.predict(obs, deterministic=not args.stochastic)
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if selected is not None:
            origin, normal = env._action_to_plane(action, selected.mesh)

        obs, reward, terminated, truncated, info = env.step(action)
        last_info = dict(info)
        step_row = {
            "step": step_idx,
            "selected_part_id": selected_id,
            "selected_part_index": int(selected_index),
            "selected_part_diag": selected_part_diag,
            "max_part_diag": max_part_diag,
            "selected_is_largest": float(abs(selected_part_diag - max_part_diag) <= 1e-9 * max(1.0, max_part_diag)) if selected is not None else 0.0,
            "action": action.tolist(),
            "origin": origin.tolist(),
            "normal": normal.tolist(),
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "split_success": float(info.get("split_success", 0.0)),
            "split_reason": str(info.get("split_reason", "")),
            "num_parts": int(info.get("num_parts", len(env.parts))),
            "printable_ratio": float(info.get("printable_ratio", env._printable_ratio())),
            "terminal_reason": str(info.get("terminal_reason", "")),
        }
        if args.save_step_snapshots:
            step_row["snapshot"] = snapshot(
                env.parts,
                snapshots_dir,
                f"step_{step_idx:03d}",
                render_png=args.render,
                max_faces_per_part=args.max_faces_per_part,
                title=f"{model_id} step {step_idx}: {step_row['split_reason']}",
            )
        if args.export_step_parts:
            step_row["part_files"] = export_parts(
                env.parts,
                model_dir / "step_parts" / f"step_{step_idx:03d}",
            )
        steps.append(step_row)
        if terminated or truncated:
            break

    final_snapshot = snapshot(
        env.parts,
        snapshots_dir,
        "final",
        render_png=args.render,
        max_faces_per_part=args.max_faces_per_part,
        title=f"{model_id} final",
    )
    part_files = export_parts(env.parts, model_dir / "final_parts")

    summary = {
        "mesh_path": mesh_path,
        "model_id": model_id,
        "success": bool(last_info.get("success", False)),
        "failure": bool(last_info.get("failure", False)),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "terminal_reason": str(last_info.get("terminal_reason", "")),
        "steps_taken": len(steps),
        "num_parts": len(env.parts),
        "printable_ratio": float(last_info.get("printable_ratio", env._printable_ratio())),
        "printable_soft_ratio": float(last_info.get("printable_soft_ratio", env._soft_printable_ratio())),
        "reward_total": float(last_info.get("episode_reward", env.episode_reward)),
        "reward_terminal_raw": float(last_info.get("reward_terminal_raw", 0.0)),
        "reward_terminal": float(last_info.get("reward_terminal", 0.0)),
        "split_success_count": float(last_info.get("episode_split_success_count", 0.0)),
        "split_failure_count": float(last_info.get("episode_split_failure_count", 0.0)),
        "initial_snapshot": initial_snapshot,
        "final_snapshot": final_snapshot,
        "part_files": part_files,
        "steps": steps,
        "last_info": _jsonable(last_info),
    }
    (model_dir / "summary.json").write_text(
        json.dumps(_jsonable(summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    env.close()
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="latest", help="'latest', a .zip, a models dir, or a run dir")
    parser.add_argument("--config", default=None, help="Optional run_config.json override")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--num-models", type=int, default=5)
    parser.add_argument("--mesh-index", type=int, default=None, help="Visualize one mesh index from run_config")
    parser.add_argument("--max-steps", type=int, default=None, help="Defaults to env max_episode_steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None, help="SAC policy device. Defaults to training policy_device or cuda")
    parser.add_argument("--env-cuda-devices", default=None)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--fast", action="store_true", help="Disable semantic/build-orientation reward for quicker split visualization")
    parser.add_argument("--render", dest="render", action="store_true", default=True)
    parser.add_argument("--no-render", dest="render", action="store_false")
    parser.add_argument("--save-step-snapshots", action="store_true", default=True)
    parser.add_argument("--no-step-snapshots", dest="save_step_snapshots", action="store_false")
    parser.add_argument("--export-step-parts", action="store_true")
    parser.add_argument("--export-original", action="store_true", default=True)
    parser.add_argument("--max-faces-per-part", type=int, default=0, help="0 disables PNG face sampling")
    parser.add_argument("--show-decomposition-logs", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checkpoint = resolve_checkpoint(args.checkpoint)
    config_path = resolve_config(checkpoint, args.config)
    config = load_run_config(config_path)
    env_kwargs = make_env_kwargs(config, args)
    args.max_steps = int(args.max_steps or env_kwargs.get("max_episode_steps", 18))

    training = dict(config.get("training", {}))
    device = args.device or training.get("policy_device") or "cuda"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = (
        Path(_as_abs(args.output_dir))
        if args.output_dir
        else ROOT / "rl_pd" / "outputs" / "checkpoint_visualizations" / f"{checkpoint.parent.parent.name}_{checkpoint.stem}_{stamp}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh_paths = list(config["mesh_paths"])
    if args.mesh_index is not None:
        mesh_paths = [mesh_paths[int(args.mesh_index)]]
    elif args.num_models > 0:
        mesh_paths = mesh_paths[: args.num_models]

    print("Checkpoint rollout visualization")
    print(f"  checkpoint: {checkpoint}")
    print(f"  config: {config_path}")
    print(f"  output: {out_dir}")
    print(f"  meshes: {len(mesh_paths)}")
    print(f"  device: {device}")
    print(f"  fast: {args.fast}")

    model = load_sac_model(checkpoint, config, device)
    summaries = [
        run_one(model, mesh_path, env_kwargs, out_dir, args)
        for mesh_path in mesh_paths
    ]
    (out_dir / "summary.json").write_text(
        json.dumps(_jsonable(summaries), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    html_index(out_dir, summaries)

    print("\nSaved visualization:")
    print(f"  {out_dir}")
    print(f"  index: {out_dir / 'index.html'}")
    for row in summaries:
        print(
            f"  {row['model_id']}: parts={row['num_parts']} "
            f"success={row['success']} printable={row['printable_ratio']:.3f} "
            f"steps={row['steps_taken']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
