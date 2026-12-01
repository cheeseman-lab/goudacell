"""Command-line interface for GoudaCell."""

from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

app = typer.Typer(
    name="goudacell",
    help="HPC-compatible cell segmentation using Cellpose.",
    no_args_is_help=True,
)
console = Console()


def _combine_feature_tables(frames):
    """Concatenate (DataFrame, filename) pairs into one table, filename first."""
    import pandas as pd

    labeled = [df.assign(filename=name) for df, name in frames]
    combined = pd.concat(labeled, ignore_index=True)
    cols = ["filename"] + [c for c in combined.columns if c != "filename"]
    return combined[cols]


def _record_mask(path, cfg, config, input_file, kind):
    """Write the provenance record a labeling pack needs next to a saved mask."""
    from dataclasses import asdict

    from goudacell.labels import write_meta

    if kind == "second_objs":
        params = cfg.secondary_objects.to_dict()
    elif cfg.mode == "dual":
        params = dict(asdict(cfg.dual), reconcile=cfg.reconcile)
    else:
        params = dict(
            model=cfg.model,
            diameter=cfg.diameter,
            flow_threshold=cfg.flow_threshold,
            cellprob_threshold=cfg.cellprob_threshold,
            channel_to_segment=cfg.channel_to_segment,
        )
    params["remove_edge_cells"] = cfg.remove_edge_cells
    write_meta(
        path,
        packages=["goudacell", "cellpose", "numpy", "scikit-image"],
        method=f"goudacell segment run ({cfg.mode} mode, {kind})",
        image=str(input_file),
        config=str(Path(config).resolve()),
        params=params,
    )


def _extract_features_for(fe, image, nuclei_masks, cell_masks):
    """Run feature extraction for one image using a FeatureExtractionParams."""
    from goudacell.brieflow.phenotype.custom_features import load_custom_features
    from goudacell.features import extract_features

    return extract_features(
        image,
        nuclei_masks=nuclei_masks,
        cell_masks=cell_masks,
        channel_names=fe.channel_names,
        channels=fe.channels,
        compartments=fe.compartments,
        include_texture=fe.include_texture,
        include_correlation=fe.include_correlation,
        include_neighbors=fe.include_neighbors,
        foci_channel=fe.foci_channel,
        method=fe.method,
        pipeline_file=fe.pipeline_file,
        cellprofiler_cmd=fe.cellprofiler_cmd,
        cellprofiler_timeout=fe.cellprofiler_timeout,
        custom_features=load_custom_features(fe.custom_features),
    )


@app.command()
def segment(
    config: Path = typer.Argument(..., help="Path to YAML configuration file"),
    dry_run: bool = typer.Option(False, "--dry-run", "-n", help="Show what would be done"),
) -> None:
    """Run batch segmentation using a YAML config file."""
    from goudacell.config import SegmentationConfig
    from goudacell.features import (
        add_num_nuclei,
        extract_second_obj_features,
        merge_second_obj_summary,
        second_obj_channel_names,
    )
    from goudacell.io import load_image, save_mask
    from goudacell.segment import segment as run_segment
    from goudacell.segment import segment_nuclei, segment_nuclei_and_cells, segment_second_objects

    # Load config
    cfg = SegmentationConfig.from_yaml(config)

    # A CellProfiler that can't run fails now, not after every image is segmented
    fe = cfg.feature_extraction
    if fe is not None and fe.enabled and fe.method == "cellprofiler":
        from rich.markup import escape

        from goudacell.features_cellprofiler import check_cellprofiler

        try:
            check_cellprofiler(fe.cellprofiler_cmd)
        except RuntimeError as err:
            console.print(f"[red]Error: {escape(str(err))}[/red]", highlight=False)
            raise typer.Exit(1)

    # Get input files
    input_files = cfg.get_input_files()

    if not input_files:
        console.print(f"[red]No files found matching '{cfg.file_pattern}' in {cfg.input_dir}[/red]")
        raise typer.Exit(1)

    console.print(f"Found [green]{len(input_files)}[/green] files to process")
    console.print(f"Mode: [cyan]{cfg.mode}[/cyan]")

    if cfg.mode == "dual" and cfg.dual:
        # dual.nuclei_model is ignored: brieflow picks the nuclei model (segment_nuclei_and_cells)
        console.print(f"Nuclei: diameter=[cyan]{cfg.dual.nuclei_diameter}[/cyan]")
        console.print(
            f"Cells: diameter=[cyan]{cfg.dual.cell_diameter}[/cyan], "
            f"model=[cyan]{cfg.dual.cell_model}[/cyan]"
        )
    else:
        console.print(f"Model: [cyan]{cfg.model}[/cyan], Diameter: [cyan]{cfg.diameter}[/cyan]")
    console.print(f"GPU: [cyan]{cfg.gpu}[/cyan]")

    if dry_run:
        console.print("\n[yellow]Dry run - files that would be processed:[/yellow]")
        for f in input_files:
            if cfg.mode == "dual":
                nuclei_out, cell_out = cfg.get_dual_output_paths(f)
                console.print(f"  {f.name} -> {nuclei_out.name}, {cell_out.name}")
            else:
                output = cfg.get_output_path(f)
                console.print(f"  {f.name} -> {output.name}")
        return

    fe = cfg.feature_extraction
    combine = bool(fe and fe.enabled and fe.combine_tables)
    combined_frames = []
    combined_second_obj_frames = []
    so = cfg.secondary_objects
    detect_second_objs = bool(cfg.mode == "dual" and so and so.second_obj_detection)
    failed = []

    # Process each file
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        for input_file in input_files:
            task = progress.add_task(f"Processing {input_file.name}...", total=None)

            try:
                # Load the full (multichannel) image so feature extraction can
                # see every channel; segmentation selects its channel below.
                image = load_image(input_file, channel=None, z_project=cfg.z_project)

                if cfg.mode == "dual" and cfg.dual:
                    # Dual mode: segment nuclei and cells
                    nuclei_masks, cell_masks, nuclei_per_cell = segment_nuclei_and_cells(
                        image,
                        nuclei_channel=cfg.dual.nuclei_channel,
                        cyto_channel=cfg.dual.cyto_channel,
                        nuclei_diameter=cfg.dual.nuclei_diameter,
                        cell_diameter=cfg.dual.cell_diameter,
                        cell_model=cfg.dual.cell_model,
                        nuclei_model=cfg.dual.nuclei_model,
                        nuclei_flow_threshold=cfg.dual.nuclei_flow_threshold,
                        nuclei_cellprob_threshold=cfg.dual.nuclei_cellprob_threshold,
                        cell_flow_threshold=cfg.dual.cell_flow_threshold,
                        cell_cellprob_threshold=cfg.dual.cell_cellprob_threshold,
                        gpu=cfg.gpu,
                        remove_edge_cells=cfg.remove_edge_cells,
                        reconcile=cfg.reconcile,
                        helper_channel=cfg.dual.helper_channel,
                        return_nuclei_per_cell=True,
                    )

                    # Save both outputs
                    nuclei_path, cell_path = cfg.get_dual_output_paths(input_file)
                    save_mask(nuclei_masks, nuclei_path)
                    save_mask(cell_masks, cell_path)
                    _record_mask(nuclei_path, cfg, config, input_file, "nuclei")
                    _record_mask(cell_path, cfg, config, input_file, "cells")

                    if detect_second_objs:
                        second_obj_masks, second_obj_table, _ = segment_second_objects(
                            image,
                            nuclei_masks,
                            cell_masks,
                            so,
                            cfg.gpu,
                            channel_names=second_obj_channel_names(fe, image),
                        )
                        so_path = cfg.get_second_obj_output_path(input_file)
                        save_mask(second_obj_masks, so_path)
                        _record_mask(so_path, cfg, config, input_file, "second_objs")

                    n_nuclei = len(set(nuclei_masks.flat)) - 1
                    n_cells = len(set(cell_masks.flat)) - 1

                    # Feature extraction if enabled
                    if fe and fe.enabled:
                        features_df = _extract_features_for(fe, image, nuclei_masks, cell_masks)
                        features_df = add_num_nuclei(features_df, nuclei_per_cell)
                        if detect_second_objs:
                            features_df = merge_second_obj_summary(
                                features_df, second_obj_table["cell_summary"]
                            )
                            second_obj_df = extract_second_obj_features(
                                fe,
                                image,
                                second_obj_masks,
                                second_obj_table,
                                mode=so.second_obj_mode,
                            )
                            second_obj_df.to_csv(
                                cfg.get_second_obj_features_output_path(input_file), index=False
                            )
                            if combine:
                                combined_second_obj_frames.append((second_obj_df, input_file.name))
                        features_path = cfg.get_features_output_path(input_file)
                        features_df.to_csv(features_path, index=False)
                        if combine:
                            combined_frames.append((features_df, input_file.name))
                        n_features = len(features_df.columns)
                        progress.update(
                            task,
                            description=f"[green]Done[/green] {input_file.name} "
                            f"({n_nuclei} nuclei, {n_cells} cells, {n_features} features)",
                        )
                    else:
                        progress.update(
                            task,
                            description=f"[green]Done[/green] {input_file.name} "
                            f"({n_nuclei} nuclei, {n_cells} cells)",
                        )
                else:
                    # Single mode: nuclei or cells (nuclei: brieflow's CELLPOSE_MODEL)
                    model = cfg.model

                    # Segment on the chosen channel, but keep the full image
                    # for feature extraction.
                    seg_image = image
                    if cfg.channel_to_segment is not None and image.ndim == 3:
                        seg_image = image[cfg.channel_to_segment]

                    if cfg.mode == "nuclei":
                        # brieflow segment_cells=False
                        masks = segment_nuclei(
                            seg_image,
                            nuclei_channel=0,
                            nuclei_diameter=cfg.diameter,
                            model=model,
                            flow_threshold=cfg.flow_threshold,
                            cellprob_threshold=cfg.cellprob_threshold,
                            gpu=cfg.gpu,
                            remove_edge_cells=cfg.remove_edge_cells,
                        )
                    else:
                        masks = run_segment(
                            seg_image,
                            diameter=cfg.diameter,
                            model=model,
                            channels=cfg.channels,
                            flow_threshold=cfg.flow_threshold,
                            cellprob_threshold=cfg.cellprob_threshold,
                            gpu=cfg.gpu,
                            remove_edge_cells=cfg.remove_edge_cells,
                        )

                    # Save output
                    output_path = cfg.get_output_path(input_file)
                    save_mask(masks, output_path)
                    _record_mask(output_path, cfg, config, input_file, cfg.mode)

                    n_cells = len(set(masks.flat)) - 1  # Exclude background
                    label = "nuclei" if cfg.mode == "nuclei" else "cells"

                    # Feature extraction if enabled (single mask as the nucleus compartment)
                    if fe and fe.enabled:
                        features_df = _extract_features_for(fe, image, masks, None)
                        if cfg.mode == "nuclei":
                            features_df = add_num_nuclei(features_df, {})
                        features_path = cfg.get_features_output_path(input_file)
                        features_df.to_csv(features_path, index=False)
                        if combine:
                            combined_frames.append((features_df, input_file.name))
                        n_features = len(features_df.columns)
                        progress.update(
                            task,
                            description=f"[green]Done[/green] {input_file.name} "
                            f"({n_cells} {label}, {n_features} features)",
                        )
                    else:
                        progress.update(
                            task,
                            description=f"[green]Done[/green] {input_file.name} "
                            f"({n_cells} {label})",
                        )

            except Exception as e:
                failed.append(input_file.name)
                progress.update(task, description=f"[red]Failed[/red] {input_file.name}: {e}")
                console.print_exception()

    # Write combined feature table across all files
    if combine and combined_frames:
        combined = _combine_feature_tables(combined_frames)
        combined_path = cfg.get_combined_output_path()
        combined.to_csv(combined_path, index=False)
        console.print(
            f"[green]Wrote combined table[/green] {combined_path} "
            f"({len(combined)} rows from {len(combined_frames)} files)"
        )
    if combine and combined_second_obj_frames:
        combined = _combine_feature_tables(combined_second_obj_frames)
        combined_path = cfg.get_combined_output_path()
        combined_path = combined_path.with_name(f"{combined_path.stem}_second_objs.csv")
        combined.to_csv(combined_path, index=False)
        console.print(f"[green]Wrote combined secondary-object table[/green] {combined_path}")

    # Exit 1 only when no file succeeded; a partial failure keeps the outputs and exits 0
    if failed:
        color = "red" if len(failed) == len(input_files) else "yellow"
        console.print(
            f"[{color}]{len(failed)} of {len(input_files)} files failed:[/{color}] "
            + ", ".join(failed)
        )
        if len(failed) == len(input_files):
            raise typer.Exit(1)
    else:
        console.print(f"[green]All {len(input_files)} files succeeded[/green]")


@app.command()
def single(
    input_file: Path = typer.Argument(..., help="Path to input image"),
    output_file: Path = typer.Argument(..., help="Path to output mask"),
    diameter: float = typer.Option(30.0, "--diameter", "-d", help="Cell diameter in pixels"),
    model: str = typer.Option("cyto3", "--model", "-m", help="Cellpose model"),
    gpu: bool = typer.Option(True, "--gpu/--no-gpu", help="Use GPU"),
    channel: Optional[int] = typer.Option(None, "--channel", "-c", help="Channel to segment"),
) -> None:
    """Segment a single image file."""
    from goudacell.io import load_image, save_mask
    from goudacell.segment import segment as run_segment

    console.print(f"Loading [cyan]{input_file}[/cyan]...")

    # Load image
    image = load_image(input_file, channel=channel)

    console.print(f"Image shape: {image.shape}")
    console.print(
        f"Running segmentation with model=[cyan]{model}[/cyan], diameter=[cyan]{diameter}[/cyan]..."
    )

    # Run segmentation
    masks = run_segment(
        image,
        diameter=diameter,
        model=model,
        gpu=gpu,
    )

    # Save output
    save_mask(masks, output_file)

    n_cells = len(set(masks.flat)) - 1
    console.print(f"[green]Done![/green] Found {n_cells} cells. Saved to {output_file}")


@app.command()
def version() -> None:
    """Show version information."""
    from goudacell import __version__

    console.print(f"GoudaCell version: [cyan]{__version__}[/cyan]")

    from goudacell.segment import get_cellpose_version

    for model, models in (("cyto3", "cyto3, nuclei, cyto2, cyto"), ("cpsam", "cpsam")):
        try:
            cp_version = get_cellpose_version(model)
            console.print(f"Cellpose {cp_version[0]}.{cp_version[1]}: [yellow]{models}[/yellow]")
        except ImportError:
            console.print(f"[yellow]Cellpose for {models} not installed[/yellow]")
            console.print("  Install with: uv pip install -e '.[cellpose]'")

    from goudacell.gpu import detect_gpu

    status = detect_gpu()
    color = "green" if status.available else "yellow"
    console.print(f"GPU: [{color}]{status.reason}[/{color}]")


labels_app = typer.Typer(
    help="Annotation packs: correct segmentations in a browser, read labels back."
)
app.add_typer(labels_app, name="labels")


@labels_app.command("from-run")
def labels_from_run(
    config: Path = typer.Argument(..., help="The YAML config of a finished 'goudacell segment'"),
    output_dir: Path = typer.Argument(..., help="Folder for the spec, pack and labeler HTML"),
    objects: str = typer.Option("cells", help="'cells' or 'second_objs' (dual runs)"),
    n_tiles: int = typer.Option(3, help="Tiles per field"),
    tile_px: int = typer.Option(512, help="Tile size in pixels"),
    um_per_px: Optional[float] = typer.Option(None, help="Pixel size in µm (for scale)"),
    max_fields: Optional[int] = typer.Option(None, help="Use at most this many fields"),
    return_to: Optional[str] = typer.Option(
        None, help="host:/dir/ to copy the export back to (default: this host, OUTPUT_DIR)"
    ),
) -> None:
    """Make a labeler for a segmentation run: its masks become outlines to check and correct."""
    import json
    import os
    import socket

    from goudacell.labels import build_html, build_pack, spec_from_run

    out = output_dir.resolve()
    host = os.environ.get("SLURM_SUBMIT_HOST") or socket.getfqdn()
    return_to = return_to or f"{host}:{out}/"
    try:
        spec = spec_from_run(config, objects, n_tiles, tile_px, um_per_px, max_fields)
        spec["return_to"] = return_to
        pack = build_pack(spec)
    except ValueError as err:
        console.print(f"[red]Error: {err}[/red]", highlight=False)
        raise typer.Exit(1)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = spec["pack_id"]
    (output_dir / f"{stem}_spec.json").write_text(json.dumps(spec, indent=1))
    (output_dir / f"{stem}.json").write_text(json.dumps(pack, separators=(",", ":")))
    page = output_dir / f"{stem}_labeler.html"
    page.write_text(build_html(pack), encoding="utf-8")
    zips = f"{stem}_labels_*.zip"
    console.print(
        f"[green]Done![/green] {len(spec['fields'])} fields, {len(pack['tiles'])} tiles -> {page}\n"
        f"On your computer: copy the labeler there, open it, label, press Export labels:\n"
        f"  scp {host}:{out / page.name} .\n"
        f"Copy the export back here (or have the annotator email it to you):\n"
        f"  scp ~/Downloads/{zips} {return_to}\n"
        f"Then, here:\n"
        f"  goudacell labels read {out}/{zips} {out}/corrected/",
        highlight=False,
        soft_wrap=True,
    )


@labels_app.command("train")
def labels_train(
    spec: Path = typer.Argument(..., help="Pack spec (JSON) the labeler was built from"),
    export: Path = typer.Argument(..., help="Zip exported from the labeler"),
    output_dir: Path = typer.Argument(..., help="Folder for the weights (written to models/)"),
    model: str = typer.Option("cpsam", help="Base model: cpsam, cyto3 or a weights path"),
    epochs: int = typer.Option(200, help="Training epochs"),
    all_tiles: bool = typer.Option(False, "--all-tiles", help="Also train on the test tiles"),
    name: Optional[str] = typer.Option(
        None, help="Weights file name (default <pack_id>_<model>_ft)"
    ),
    cyto: str = typer.Option("cyto", help="Spec channel key of the cell body"),
    nuclei: Optional[str] = typer.Option(None, help="Spec channel key of the nuclei"),
    helper: Optional[str] = typer.Option(None, help="Spec channel key of the helper channel"),
    gpu: bool = typer.Option(True, help="Train on the GPU"),
) -> None:
    """Fine-tune a Cellpose cell model on the accepted tiles of a labeler export."""
    from goudacell.train import finetune, read_spec

    path = finetune(
        read_spec(spec),
        export,
        output_dir,
        model=model,
        epochs=epochs,
        holdout=not all_tiles,
        name=name,
        gpu=gpu,
        cyto=cyto,
        nuclei=nuclei,
        helper=helper,
    )
    console.print(
        f"[green]Done![/green] {path}\nUse it as the cell model (cell_model: {path}) with the "
        f"same cell diameter. Score it on the test tiles:\n"
        f"  goudacell labels score {spec} {export} --model {model} --model {path}",
        highlight=False,
        soft_wrap=True,
    )


@labels_app.command("score")
def labels_score(
    spec: Path = typer.Argument(..., help="Pack spec (JSON) the labeler was built from"),
    export: Path = typer.Argument(..., help="Zip exported from the labeler"),
    model: List[str] = typer.Option(..., help="Cell model to score; repeat for several"),
    split: Optional[str] = typer.Option(
        "test", help="Score tiles in this split; 'all' for every tile"
    ),
    cyto: str = typer.Option("cyto", help="Spec channel key of the cell body"),
    nuclei: Optional[str] = typer.Option(None, help="Spec channel key of the nuclei"),
    helper: Optional[str] = typer.Option(None, help="Spec channel key of the helper channel"),
    gpu: bool = typer.Option(True, help="Run the models on the GPU"),
    save_dir: Optional[Path] = typer.Option(None, help="Write each model's tile masks here"),
) -> None:
    """Score cell models against the labels: cells found, and how close their outlines are."""
    from goudacell.train import evaluate, read_spec

    res = evaluate(
        read_spec(spec),
        export,
        model,
        None if split == "all" else [split],
        gpu=gpu,
        save_dir=save_dir,
        cyto=cyto,
        nuclei=nuclei,
        helper=helper,
    )
    console.print(
        "Cells found: matched at IoU >= 0.5. Outlines: matched cells' mean IoU, F1 at IoU >= 0.75,"
        " and mean distance from the label's outline (px)."
    )
    for m, r in res.items():
        console.print(
            f"{m}: {len(r['tiles'])} tiles  TP {r['tp']}  FP {r['fp']}  FN {r['fn']}  "
            f"F1 {r['f1']:.3f} | mean IoU {r['mean_iou']:.3f}  F1@0.75 {r['f1_75']:.3f}  "
            f"outline {r['boundary_px']:.2f} px",
            highlight=False,
            soft_wrap=True,
        )


@labels_app.command("pack")
def labels_pack(
    spec: Path = typer.Argument(..., help="Pack spec (JSON): fields, channels, prefill sources"),
    output: Path = typer.Argument(..., help="Output pack (.json)"),
    allow_missing_meta: bool = typer.Option(
        False, help="Build even if a mask file has no .meta.json record of how it was made"
    ),
) -> None:
    """Cut native-resolution tiles from whole fields and attach every prefill."""
    import json

    from goudacell.labels import build_pack

    pack = build_pack(json.loads(spec.read_text()), require_meta=not allow_missing_meta)
    output.write_text(json.dumps(pack, separators=(",", ":")))
    splits = {s: sum(t["split"] == s for t in pack["tiles"]) for s in ("train", "test")}
    console.print(f"[green]Done![/green] {len(pack['tiles'])} tiles {splits} -> {output}")


@labels_app.command("html")
def labels_html(
    pack: Path = typer.Argument(..., help="Pack (.json) from 'goudacell labels pack'"),
    output: Path = typer.Argument(
        ..., help="Self-contained labeler (.html) to send to the annotator"
    ),
    artifact: bool = typer.Option(False, "--artifact", help="Omit the HTML skeleton (Artifact)"),
) -> None:
    """Write one HTML file with the pack embedded; it opens offline and exports a zip."""
    import json

    from goudacell.labels import build_html

    output.write_text(build_html(json.loads(pack.read_text()), artifact=artifact))
    console.print(f"[green]Done![/green] {output} ({output.stat().st_size / 2**20:.1f} MiB)")


@labels_app.command("read")
def labels_read(
    export: Path = typer.Argument(..., help="Zip exported from the labeler"),
    output_dir: Path = typer.Argument(
        ..., help="Directory for <tile_id>.tif masks and labels.json"
    ),
    min_area: int = typer.Option(10, help="Flag objects smaller than this (px)"),
) -> None:
    """Write the returned masks as TIFFs and report objects that look wrong."""
    from goudacell.labels import read_export, write_masks

    paths = write_masks(export, output_dir)
    manifest, _, problems = read_export(export, min_area=min_area)
    done = sum(bool(t.get("done")) for t in manifest["tiles"])
    console.print(f"[green]Done![/green] {len(paths)} tiles ({done} accepted) -> {output_dir}")
    pieces = sum("pieces" in note for _, _, note in problems)
    if pieces:
        console.print(f"  [yellow]{pieces} objects in several pieces[/yellow]")
    if len(problems) > pieces:
        console.print(f"  [yellow]{len(problems) - pieces} objects under {min_area} px[/yellow]")
    for tile, label, note in problems[:5]:
        console.print(f"    {tile} object {label}: {note}")


@labels_app.command("next")
def labels_next(
    pack: Path = typer.Argument(..., help="The pack the labels were made on"),
    export: Path = typer.Argument(..., help="Zip exported from the labeler"),
    output: Path = typer.Argument(..., help="Next round's pack (.json)"),
    pack_id: Optional[str] = typer.Option(None, help="New pack id (default: <old>-r2)"),
) -> None:
    """Make the next round's pack, starting each returned tile from the annotator's labels."""
    import json

    from goudacell.labels import next_round

    new = next_round(json.loads(pack.read_text()), export, pack_id=pack_id)
    output.write_text(json.dumps(new, separators=(",", ":")))
    n = sum("labels" in t["prefills"] for t in new["tiles"])
    console.print(f"[green]Done![/green] {new['pack_id']}: {n} tiles start from returned labels")


if __name__ == "__main__":
    app()
