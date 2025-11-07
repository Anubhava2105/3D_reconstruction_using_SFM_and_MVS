from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


# -----------------------------------------------------------------------------
# Environment / dependency detection
# -----------------------------------------------------------------------------

@dataclass
class Dependencies:
    pycolmap: Optional[object]
    colmap_path: Optional[str]

    @property
    def have_pycolmap(self) -> bool:
        return self.pycolmap is not None

    @property
    def have_colmap_cli(self) -> bool:
        return self.colmap_path is not None


def detect_dependencies(preferred_colmap: Optional[str] = None) -> Dependencies:
    """Detect optional pycolmap module and COLMAP CLI path."""
    pycolmap_module = None
    try:
        import pycolmap  # type: ignore

        pycolmap_module = pycolmap
    except Exception:
        pycolmap_module = None

    colmap_exe = None
    candidates = []
    if preferred_colmap:
        candidates.append(preferred_colmap)
    candidates.append("colmap")
    for candidate in candidates:
        path = shutil.which(candidate)
        if path:
            colmap_exe = path
            break

    return Dependencies(pycolmap=pycolmap_module, colmap_path=colmap_exe)


# -----------------------------------------------------------------------------
# Utility helpers
# -----------------------------------------------------------------------------


def run_command(cmd: list[str], cwd: Optional[Path] = None, retries: int = 1) -> None:
    """Run external command with optional retries."""
    attempt = 0
    while True:
        attempt += 1
        print(f"[RUN] ({attempt}/{retries}) {' '.join(cmd)}")
        start = time.time()
        completed = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        elapsed = time.time() - start
        if completed.returncode == 0:
            if completed.stdout:
                print(completed.stdout)
            if completed.stderr:
                print(completed.stderr)
            print(f"[OK] Command finished in {elapsed:.1f}s")
            return
        print(completed.stdout)
        print(completed.stderr)
        if attempt >= retries:
            raise RuntimeError(f"Command {' '.join(cmd)} failed after {retries} attempts (exit={completed.returncode}).")
        print(f"[WARN] Command failed (exit={completed.returncode}). Retrying...")
        time.sleep(2)


# -----------------------------------------------------------------------------
# pycolmap-based sparse reconstruction
# -----------------------------------------------------------------------------


def run_sparse_pycolmap(dep: Dependencies, image_dir: Path, work_dir: Path, matcher: str) -> Path:
    """Execute pycolmap incremental reconstruction.

    Returns the directory containing sparse models.
    """
    if not dep.have_pycolmap:
        raise RuntimeError("pycolmap is not available.")

    pycolmap = dep.pycolmap  # type: ignore

    database_path = work_dir / "database.db"
    sparse_dir = work_dir / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    # Use pycolmap high-level API if available, otherwise raise so caller can fall back
    try:
        print("[INFO] Extracting features with pycolmap ...")
        # Use getattr to provide friendlier error if method name differs
        extract_fn = getattr(pycolmap, "extract_features")
        extract_fn(str(database_path), str(image_dir), camera_mode="AUTO")

        print(f"[INFO] Matching features (matcher={matcher}) ...")
        if matcher == "sequential":
            match_fn = getattr(pycolmap, "match_sequential")
            match_fn(str(database_path))
        elif matcher == "spatial":
            match_fn = getattr(pycolmap, "match_spatial")
            match_fn(str(database_path), image_path=str(image_dir))
        else:
            match_fn = getattr(pycolmap, "match_exhaustive")
            match_fn(str(database_path))

        print("[INFO] Running incremental reconstruction ...")
        if not hasattr(pycolmap, "incremental_reconstruction"):
            # Some pycolmap builds expose a different API; surface a clear error so
            # the caller can decide to fallback to the CLI mapper.
            raise AttributeError("pycolmap does not expose 'incremental_reconstruction' in this installation")

        reconstructions = pycolmap.incremental_reconstruction(
            image_path=str(image_dir),
            database_path=str(database_path),
            output_path=str(sparse_dir),
        )

        if not reconstructions:
            raise RuntimeError("pycolmap produced no reconstructions. Check image overlap and matcher choice.")

        # reconstructions is dict[int, Reconstruction]; keep the largest.
        best_id, best_recon = max(reconstructions.items(), key=lambda kv: kv[1].num_reg_images())
        print(f"[INFO] Selected reconstruction {best_id} with {best_recon.num_reg_images()} registered images and {best_recon.num_points3D()} points.")

        # Write best model to sparse_dir/best
        model_dir = sparse_dir / f"model_{best_id}"
        model_dir.mkdir(parents=True, exist_ok=True)
        best_recon.write(str(model_dir))
        # Also create symlink/copy to "latest"
        latest_dir = sparse_dir / "latest"
        if latest_dir.exists():
            shutil.rmtree(latest_dir)
        shutil.copytree(model_dir, latest_dir)

        return sparse_dir
    except Exception as e:
        # Bubble up a clear message to the caller so it can attempt the CLI fallback
        raise RuntimeError(f"pycolmap sparse reconstruction failed: {e}")


# -----------------------------------------------------------------------------
# CLI-based fallback for sparse stage
# -----------------------------------------------------------------------------


def run_sparse_cli(dep: Dependencies, image_dir: Path, work_dir: Path, matcher: str, retries: int) -> Path:
    if not dep.have_colmap_cli:
        raise RuntimeError("COLMAP CLI not found. Install COLMAP or add it to PATH.")

    colmap = dep.colmap_path
    database_path = work_dir / "database.db"
    sparse_dir = work_dir / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    run_command([colmap, "feature_extractor", "--database_path", str(database_path), "--image_path", str(image_dir)], retries=retries)

    matcher_cmd = [colmap, f"{matcher}_matcher" if matcher in {"exhaustive", "sequential", "spatial"} else "exhaustive_matcher", "--database_path", str(database_path)]
    if matcher == "spatial":
        matcher_cmd += ["--image_path", str(image_dir)]
    run_command(matcher_cmd, retries=retries)

    mapper_cmd = [colmap, "mapper", "--database_path", str(database_path), "--image_path", str(image_dir), "--output_path", str(sparse_dir)]
    run_command(mapper_cmd, retries=retries)

    # Choose the model with most images (COLMAP produces numbered folders)
    sparse_models = sorted((p for p in sparse_dir.iterdir() if p.is_dir()))
    if not sparse_models:
        raise RuntimeError("COLMAP mapper produced no sparse models.")

    latest_dir = sparse_dir / "latest"
    if latest_dir.exists():
        shutil.rmtree(latest_dir)
    best = max(sparse_models, key=lambda p: p.stat().st_mtime)
    shutil.copytree(best, latest_dir)

    return sparse_dir


# -----------------------------------------------------------------------------
# Dense reconstruction (CLI only)
# -----------------------------------------------------------------------------


def run_dense(
    dep: Dependencies,
    image_dir: Path,
    work_dir: Path,
    sparse_dir: Path,
    model_subdir: str = "latest",
    retries: int = 1,
    max_image_size: Optional[int] = None,
    pm_iterations: Optional[int] = None,
) -> None:
    if not dep.have_colmap_cli:
        raise RuntimeError("Dense reconstruction requires COLMAP CLI (patch_match_stereo & stereo_fusion).")

    colmap = dep.colmap_path
    dense_dir = work_dir / "dense"
    dense_dir.mkdir(parents=True, exist_ok=True)

    sparse_model = sparse_dir / model_subdir
    if not sparse_model.exists():
        raise FileNotFoundError(f"Sparse model '{sparse_model}' not found. Cannot run dense stage.")

    undistort_cmd = [
        colmap,
        "image_undistorter",
        "--image_path",
        str(image_dir),
        "--input_path",
        str(sparse_model),
        "--output_path",
        str(dense_dir),
        "--output_type",
        "COLMAP",
    ]
    # Optionally downscale images to speed up dense matching
    if max_image_size and int(max_image_size) > 0:
        undistort_cmd += ["--max_image_size", str(int(max_image_size))]
    run_command(undistort_cmd, retries=retries)

    patchmatch_cmd = [
        colmap,
        "patch_match_stereo",
        "--workspace_path",
        str(dense_dir),
        "--workspace_format",
        "COLMAP",
        "--PatchMatchStereo.geom_consistency",
        "true",
    ]
    # Optionally set a smaller number of PatchMatch iterations for speed
    if pm_iterations and int(pm_iterations) > 0:
        patchmatch_cmd += ["--PatchMatchStereo.num_iterations", str(int(pm_iterations))]
    run_command(patchmatch_cmd, retries=retries)

    fusion_cmd = [
        colmap,
        "stereo_fusion",
        "--workspace_path",
        str(dense_dir),
        "--workspace_format",
        "COLMAP",
        "--input_type",
        "geometric",
        "--output_path",
        str(dense_dir / "fused.ply"),
    ]
    run_command(fusion_cmd, retries=retries)


# -----------------------------------------------------------------------------
# Main orchestration
# -----------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Structure-from-Motion pipeline using pycolmap (preferred) with COLMAP CLI fallback.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--images", required=True, type=Path, help="Directory containing input images")
    parser.add_argument("--run-name", type=str, default="sfm_run", help="Name for this reconstruction run")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/sfm"), help="Root directory for outputs")
    parser.add_argument("--matcher", choices=["exhaustive", "sequential", "spatial"], default="exhaustive", help="Feature matcher strategy")
    parser.add_argument("--dense", action="store_true", help="Enable dense reconstruction")
    parser.add_argument("--colmap-path", type=str, default=None, help="Explicit path to colmap executable (optional)")
    parser.add_argument("--retries", type=int, default=1, help="Number of retries for external commands")
    parser.add_argument("--max-image-size", type=int, default=0, help="Max image size (px) to supply to COLMAP undistorter for dense stage; 0 disables")
    parser.add_argument("--pm-iterations", type=int, default=0, help="Number of PatchMatch iterations for dense stage; 0 uses COLMAP default")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    image_dir: Path = args.images.resolve()
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    output_root: Path = args.output_root.resolve()
    run_dir = output_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    dep = detect_dependencies(args.colmap_path)
    if dep.have_pycolmap:
        print("[INFO] pycolmap detected. Attempting Python API for sparse reconstruction.")
    else:
        print("[WARN] pycolmap not available. Will use COLMAP CLI for sparse stage.")

    if not dep.have_colmap_cli:
        print("[WARN] COLMAP CLI not found. Dense reconstruction will be disabled automatically.")

    if args.dense and not dep.have_colmap_cli:
        print("[WARN] Dense reconstruction requested but COLMAP CLI is missing. Skipping dense stage.")
        args.dense = False

    work_dir = run_dir

    # Sparse reconstruction: prefer pycolmap, but fall back to COLMAP CLI if pycolmap fails
    sparse_dir = None
    if dep.have_pycolmap:
        try:
            sparse_dir = run_sparse_pycolmap(dep, image_dir, work_dir, args.matcher)
        except Exception as e:
            print(f"[WARN] pycolmap sparse stage failed: {e}")
            if dep.have_colmap_cli:
                print("[INFO] Falling back to COLMAP CLI for sparse reconstruction.")
                sparse_dir = run_sparse_cli(dep, image_dir, work_dir, args.matcher, retries=args.retries)
            else:
                print("[ERROR] pycolmap is present but the high-level incremental API is unavailable, and COLMAP CLI was not found on PATH.")
                print("Either install the COLMAP binary and add it to PATH, or install a pycolmap wheel built with the incremental reconstruction API.")
                print("Guidance: https://demuc.de/colmap/ or consider using conda-based pycolmap builds. Alternatively, run 'python -c \"import pycolmap; print(dir(pycolmap))\"' to inspect available APIs.")
                sys.exit(2)
    else:
        sparse_dir = run_sparse_cli(dep, image_dir, work_dir, args.matcher, retries=args.retries)

    print(f"[INFO] Sparse reconstruction complete. Models saved under {sparse_dir}.")

    # Dense reconstruction if requested
    if args.dense:
        print("[INFO] Starting dense reconstruction ...")
        run_dense(
            dep,
            image_dir,
            work_dir,
            sparse_dir,
            model_subdir="latest",
            retries=args.retries,
            max_image_size=(args.max_image_size if args.max_image_size > 0 else None),
            pm_iterations=(args.pm_iterations if args.pm_iterations > 0 else None),
        )
        print(f"[INFO] Dense reconstruction finished. Outputs in {work_dir / 'dense'}")

    print(textwrap.dedent(
        f"""
        [DONE] Reconstruction finished.
          Images: {image_dir}
          Outputs: {work_dir}
          Sparse models: {sparse_dir}
          Dense: {'enabled' if args.dense else 'skipped'}
        """
    ))


if __name__ == "__main__":  # pragma: no cover
    main()
