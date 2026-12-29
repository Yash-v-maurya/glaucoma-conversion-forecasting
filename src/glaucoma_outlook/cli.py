"""`outlook` command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from glaucoma_outlook import __version__
from glaucoma_outlook.config import default_data_dir
from glaucoma_outlook.data import acquire as F
from glaucoma_outlook.data.registry import REGISTRY, get_dataset

app = typer.Typer(
    help="Glaucoma Outlook: research tool, not a diagnostic device.", no_args_is_help=True
)
data_app = typer.Typer(help="Download and verify the public datasets.", no_args_is_help=True)
app.add_typer(data_app, name="data")
console = Console()

DataDir = Annotated[
    Path | None, typer.Option("--data-dir", help="default: $OUTLOOK_DATA_DIR or ./data")
]


def _dir(data_dir: Path | None) -> Path:
    return (data_dir or default_data_dir()).resolve()


def _version(value: bool) -> None:
    if value:
        console.print(f"glaucoma-outlook {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[bool, typer.Option("--version", callback=_version, is_eager=True)] = False,
) -> None:
    """Glaucoma Outlook."""


def _keys(keys: list[str] | None, all_: bool) -> list[str]:
    if all_:
        return [k for k, d in REGISTRY.items() if d.default]
    if not keys:
        console.print(
            "[red]Name one or more datasets, or use --all.[/] Known: " + ", ".join(REGISTRY)
        )
        raise typer.Exit(2)
    for k in keys:
        if k not in REGISTRY:
            console.print(f"[red]Unknown dataset {k!r}.[/] Known: " + ", ".join(REGISTRY))
            raise typer.Exit(2)
    return keys


def _print_statuses(key: str, statuses: list[F.FileStatus]) -> bool:
    good = True
    for s in statuses:
        colour = {"ok": "green", "missing": "yellow", "mismatch": "red", "unpinned": "yellow"}[
            s.status
        ]
        note = f" ({s.note})" if s.note else ""
        console.print(f"  [{colour}]{s.status:9}[/] {key}/{s.name}{note}")
        good &= s.status == "ok"
    return good


@data_app.command("list")
def list_(data_dir: DataDir = None) -> None:
    """Show every registered dataset, its licence, and whether it is on disk and intact."""
    d = _dir(data_dir)
    t = Table(title=f"datasets in {d}")
    for col in ("key", "role", "licence", "access", "default", "status"):
        t.add_column(col)
    for ds in REGISTRY.values():
        status = F.summarize(F.verify(ds, d))
        t.add_row(ds.key, ds.role, ds.licence, ds.access, "yes" if ds.default else "no", status)
    console.print(t)


@data_app.command()
def info(key: str, data_dir: DataDir = None) -> None:
    """Licence, citation, files and (for manual datasets) download instructions."""
    ds = get_dataset(key)
    target = F.dataset_dir(_dir(data_dir), key)
    console.print(
        f"[bold]{ds.title}[/]\nrole:     {ds.role}\nlicence:  {ds.licence} "
        f"({ds.licence_url})\nhomepage: {ds.homepage}\ncite:     {ds.citation}\n"
        f"notes:    {ds.notes}\nfolder:   {target}"
    )
    for f in ds.files:
        console.print(
            f"  file {f.name}  {f.size or '?'} B  sha256 {f.sha256}"
            + ("  [optional]" if f.optional else "")
        )
    if ds.access == "manual":
        console.print("\n" + (ds.manual_instructions or "").format(target=target))


@data_app.command("fetch")
def fetch_cmd(
    keys: Annotated[list[str] | None, typer.Argument(help="dataset keys")] = None,
    all_: Annotated[bool, typer.Option("--all", help="all default datasets")] = False,
    accept_licence: Annotated[bool, typer.Option("--accept-licence")] = False,
    include_optional: Annotated[
        bool, typer.Option("--include-optional", help="large optional files (e.g. 9.5 GB)")
    ] = False,
    data_dir: DataDir = None,
) -> None:
    """Download datasets, verify SHA-256 and write PROVENANCE.json."""
    d, ok = _dir(data_dir), True
    for key in _keys(keys, all_):
        ds = get_dataset(key)
        console.print(f"[bold]{key}[/]: {ds.licence}. Cite: {ds.citation}")
        try:
            ok &= _print_statuses(
                key,
                F.fetch(
                    ds,
                    d,
                    accept_licence=accept_licence,
                    include_optional=include_optional,
                    progress=True,
                ),
            )
        except F.DataError as e:
            console.print(f"[red]  {e}[/]")
            ok = False
    raise typer.Exit(0 if ok else 1)


@data_app.command("verify")
def verify_cmd(
    keys: Annotated[list[str] | None, typer.Argument()] = None,
    data_dir: DataDir = None,
) -> None:
    """Re-hash files on disk. Exit code 1 if anything is missing, modified or unregistered."""
    d, ok = _dir(data_dir), True
    targets = keys or [k for k, ds in REGISTRY.items() if F.dataset_dir(d, k).exists()]
    if not targets:
        console.print(f"[yellow]No datasets found in {d}. Run `outlook data fetch --all`.[/]")
        raise typer.Exit(1)
    for key in targets:
        statuses = F.verify(get_dataset(key), d)
        if not statuses:
            console.print(f"  [yellow]missing  [/] {key}: nothing on disk")
            ok = False
        ok &= _print_statuses(key, statuses)
    raise typer.Exit(0 if ok else 1)


@data_app.command()
def harmonise(
    keys: Annotated[list[str] | None, typer.Argument(help="default: uwhvf rotterdam")] = None,
    data_dir: DataDir = None,
) -> None:
    """Build data/interim/visits.parquet: all datasets in one validated 24-2 layout."""
    from glaucoma_outlook.data.harmonise import harmonise as run_harmonise

    d = _dir(data_dir)
    try:
        report = run_harmonise(d, keys)
    except F.DataError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None
    shown = {"rows_in", "tests", "patients", "eyes", "sex", "tests_per_eye_median",
             "follow_up_years_median"}  # fmt: skip
    t = Table(title=f"harmonised -> {d / 'interim' / 'visits.parquet'}")
    for col in ("dataset", "tests", "patients", "eyes", "tests/eye", "follow-up yr"):
        t.add_column(col)
    for key, r in report.items():
        t.add_row(
            key,
            str(r["tests"]),
            str(r["patients"]),
            str(r["eyes"]),
            f"{r['tests_per_eye_median']:.0f}",
            f"{r['follow_up_years_median']:.1f}",
        )
    console.print(t)
    console.print("[bold]cleaning rules applied (counts):[/]")
    for key, r in report.items():
        for k, v in r.items():
            if k not in shown and v:
                console.print(f"  {key:10} {k:34} {v}")
    console.print("full report: interim/harmonise_report.json")


@data_app.command()
def register(
    key: str,
    force: Annotated[bool, typer.Option("--force")] = False,
    data_dir: DataDir = None,
) -> None:
    """Record the hashes of a manually downloaded dataset (e.g. rotterdam)."""
    try:
        _print_statuses(key, F.register_manual(get_dataset(key), _dir(data_dir), force=force))
    except F.DataError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None


cohort_app = typer.Typer(help="Field-loss labels, cohorts and frozen splits.", no_args_is_help=True)
app.add_typer(cohort_app, name="cohort")


@cohort_app.command("build")
def cohort_build(
    criterion: Annotated[
        str, typer.Option(help="field-loss rule: lenient | moderate | strict")
    ] = "moderate",
    force_splits: Annotated[
        bool, typer.Option("--force-splits", help="replace a different frozen split file")
    ] = False,
    data_dir: DataDir = None,
) -> None:
    """Exclude implausible tests, label eyes, build cohorts, freeze the UWHVF splits."""
    import pandas as pd

    from glaucoma_outlook.cohort import cohorts as C
    from glaucoma_outlook.cohort import splits as S
    from glaucoma_outlook.cohort.criterion import PRESETS
    from glaucoma_outlook.data.harmonise import load_visits

    if criterion not in PRESETS:
        console.print(f"[red]unknown criterion {criterion!r} (use: {', '.join(PRESETS)})[/]")
        raise typer.Exit(1)
    d = _dir(data_dir)
    cfg = C.CohortConfig(criterion=criterion)
    try:
        report = C.build(load_visits(d), d, cfg)
        eyes = pd.read_parquet(C.processed_dir(d) / "eyes.parquet")
        splits, status = S.freeze(eyes, d, force=force_splits)
    except F.DataError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None

    t = Table(title=f"cohorts ({criterion} rule) -> {C.processed_dir(d)}")
    for col in ("dataset", "eyes", "onset eyes", "converters", "landmark rows", "progression eyes"):
        t.add_column(col)
    for ds, r in report["cohorts"].items():
        o, p = r["onset_cohort"], r["progression_cohort"]
        t.add_row(ds, str(r["eyes"]), str(o["eyes"]), str(o["converters"]),
                  str(o["landmark_rows"]), str(p["eyes"]))  # fmt: skip
    console.print(t)
    for ds, r in report["exclusions"].items():
        console.print(f"  excluded {ds:10} implausible tests (mtd > +10 dB): "
                      f"{r['implausible_mtd_tests']}")  # fmt: skip
    a = splits["assignment"]
    console.print(
        f"splits {status}: {S.splits_path(d).name}  test {len(a['test'])} patients, "
        f"folds {[len(f) for f in a['folds']]}  sha256 {splits['sha256'][:12]}"
    )


baselines_app = typer.Typer(help="Reference predictors (M4).", no_args_is_help=True)
app.add_typer(baselines_app, name="baselines")


@baselines_app.command("run")
def baselines_run(data_dir: DataDir = None) -> None:
    """Score every baseline on the UWHVF development folds; write results/baseline_results.json."""
    from glaucoma_outlook.baselines import run as R

    d = _dir(data_dir)
    try:
        rep = R.run(d)
    except F.DataError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None

    fc = rep["progression"]["forecast"]
    t = Table(title=f"MTD forecast, {fc['rows']} pairs / {fc['eyes']} eyes (dB, pooled)")
    for col in ("method", "MAE", "MAE per eye", "RMSE", "bias"):
        t.add_column(col)
    for m, r in fc["methods"].items():
        t.add_row(m, *(str(r[k]) for k in ("mae", "mae_per_eye", "rmse", "bias")))
    console.print(t)

    pp = rep["progression"]["poplr"]
    if pp["eyes"]:
        s = pp["scores"]
        console.print(
            f"PoPLR ({pp['eyes']} eyes, {pp['fast_definition']}): AUROC poplr "
            f"{s['poplr']['auroc']} | md_slope {s['md_slope']['auroc']} | "
            f"anchor_mtd {s['anchor_mtd']['auroc']}"
        )

    on = rep["onset"]
    t = Table(title=f"Onset risk, {on['rows']} landmark rows / {on['eyes']} eyes (pooled CV)")
    t.add_column("method")
    hs = list(next(iter(on["methods"].values())))
    for h in hs:
        t.add_column(f"AUROC {h}")
        t.add_column(f"Brier {h}")
    for m, r in on["methods"].items():
        t.add_row(m, *(str(r[h].get(k)) for h in hs for k in ("auroc", "brier")))
    console.print(t)
    console.print(f"wrote {R.results_path(d)}  ({rep['seconds']} s)")


models_app = typer.Typer(help="Onset and progression models vs the baselines (M5).",
                         no_args_is_help=True)  # fmt: skip
app.add_typer(models_app, name="models")


@models_app.command("run")
def models_run(data_dir: DataDir = None) -> None:
    """Cross-validate the models against the baselines; write results/model_results.json."""
    from glaucoma_outlook.models import run as R

    d = _dir(data_dir)
    try:
        rep = R.run(d)
    except F.DataError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None

    for h, r in rep["onset"]["horizons"].items():
        t = Table(title=f"Onset risk {h} (pooled out-of-fold)")
        for col in ("method", "AUROC", "AUPRC", "Brier", "mean pred / prevalence"):
            t.add_column(col)
        for m, x in r["methods"].items():
            t.add_row(m, str(x["auroc"]), str(x["auprc"]), str(x["brier"]),
                      f"{x['mean_pred']} / {x['prevalence']}")  # fmt: skip
        console.print(t)
        g = r["gru_vs_best_baseline"]["auroc_gain"]
        console.print(f"  GRU - {r['best_baseline']} AUROC {g['estimate']} (95% CI {g['ci95']})"
                      f"  -> selected: [bold]{r['selected']}[/]")  # fmt: skip

    p = rep["progression"]
    t = Table(title=f"MTD forecast, {p['rows']} pairs / {p['eyes']} eyes (dB)")
    for col in ("method", "MAE", "median AE", "RMSE", "bias"):
        t.add_column(col)
    for m, x in p["methods"].items():
        t.add_row(m, *(str(x[k]) for k in ("mae", "median_ae", "rmse", "bias")))
    console.print(t)
    for m, g in p["vs_best_baseline"].items():
        g = g["mae_gain_db"]
        console.print(f"  {p['best_baseline']} MAE - {m} MAE {g['estimate']} dB "
                      f"(95% CI {g['ci95']})")  # fmt: skip
    console.print(f"  -> selected: [bold]{p['selected']}[/]")
    console.print(f"wrote {R.results_dir(d)}  ({rep['seconds']} s)")


tune_app = typer.Typer(help="Nested-CV hyperparameter tuning (development folds only).",
                       no_args_is_help=True)  # fmt: skip
app.add_typer(tune_app, name="tune")


def _print_tuning(rep: dict) -> None:
    for name in ("rsf", "gru", "rate_gru"):
        chosen = [f["chosen"] for f in rep[name]["per_outer_fold"]]
        console.print(f"{name}: chosen per outer fold {chosen}")
    for h, r in rep["onset"].items():
        a = r["auroc"]
        console.print(f"onset {h}: AUROC rsf {a['rsf']} -> tuned {a['rsf_tuned']}; "
                      f"gru {a['gru']} -> tuned {a['gru_tuned']}")  # fmt: skip
        for k, g in r["gains"].items():
            console.print(f"  {k}: {g['auroc_gain']['estimate']} {g['auroc_gain']['ci95']}")
    p = rep["progression"]
    console.print(f"MTD MAE: {p['mae']}")
    for k, g in p["gains"].items():
        console.print(f"  {k}: {g['mae_gain_db']['estimate']} {g['mae_gain_db']['ci95']} dB")
    console.print(f"decision: {rep['decision']}  ({rep['seconds']} s)")


@tune_app.command("run")
def tune_run(data_dir: DataDir = None) -> None:
    """Tune the RSF and both GRUs by nested CV; write results/tuning_results.json (~40 min)."""
    from glaucoma_outlook.tuning import run as T

    d = _dir(data_dir)
    try:
        rep = T.run(d)
    except F.DataError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None
    _print_tuning(rep)


calibrate_app = typer.Typer(help="Calibration, risk flag and conformal bands (M6).",
                            no_args_is_help=True)  # fmt: skip
app.add_typer(calibrate_app, name="calibrate")


@calibrate_app.command("run")
def calibrate_run(data_dir: DataDir = None) -> None:
    """Calibrate the selected models on held-out folds; write calibration results + artefacts."""
    from glaucoma_outlook.calibration import run as R

    d = _dir(data_dir)
    try:
        rep = R.run(d)
    except F.DataError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None

    t = Table(title="Onset probability calibration (held-out folds)")
    for col in ("horizon", "model", "method", "Brier", "ECE", "slope", "calibrated?"):
        t.add_column(col)
    for h, r in rep["onset"].items():
        for m, x in r["methods_held_out"].items():
            mark = " *" if m == r["selected_method"] else ""
            t.add_row(h, r["model"], m + mark, str(x["brier"]), str(x["ece"]),
                      str(x["cal_slope"]), str(x["calibration_ok"]))  # fmt: skip
    console.print(t)
    for h, r in rep["onset"].items():
        f = r["flag_held_out"]
        console.print(f"  flag {h}: missed {f['fnr']} (target {f['fnr_target']}), flags "
                      f"{f['flag_rate']} of eyes, specificity {f['specificity']}")  # fmt: skip

    p = rep["progression"]
    for name in ("global", "mondrian"):
        c = p[name]["coverage"]["g2"]
        t = Table(title=f"{p['model']} bands, {name} conformal: coverage by stage x speed")
        t.add_column("group")
        t.add_column("rows / eyes")
        levels = [k for k in c["all"] if k not in ("n", "eyes")]
        for lv in levels:
            t.add_column(lv)
        for g, r in c.items():
            t.add_row(g, f"{r['n']} / {r['eyes']}", *(str(r[lv]) for lv in levels))
        console.print(t)
        for k in ("check_speed", "check_stage_x_speed", "check_stage_x_speed_x_horizon"):
            chk = p[name][k]
            fails = chk["failures"]
            miss = ", ".join(f"{x['group']}@{x['level']}={x['coverage']}" for x in fails[:3])
            miss += f" (+{len(fails) - 3} more)" if len(fails) > 3 else ""
            console.print(f"  {k.removeprefix('check_')}: within +-2 % in all "
                          f"{chk['judged_groups']} groups with >= 200 rows: {chk['ok']}"
                          + (f"  misses: {miss}" if miss else ""))  # fmt: skip
    console.print(f"wrote {d / 'results'}  ({rep['seconds']} s)")


evaluate_app = typer.Typer(
    help="Held-back cohorts, fairness and statistics (M7).", no_args_is_help=True
)
app.add_typer(evaluate_app, name="evaluate")


def _print_evaluation(rep: dict, d: Path) -> None:
    for c, r in rep["held_back"].items():
        for h, x in r["onset"].items() if r["onset"].get("rows") != 0 else []:
            a, cal, fl = x["auroc"], x["calibration"], x["flag"]
            console.print(
                f"{c:10} onset {h}: AUROC {a['estimate']} {a['ci95']}  Brier "
                f"{cal['brier']}  ECE {cal['ece']}  flag FNR {fl['fnr']} "
                f"(flags {fl['flag_rate']})"
            )
        p = r["progression"]
        if p.get("rows"):
            cov = p["coverage"]["g2"]["all"]
            console.print(
                f"{c:10} MTD: MAE {p['mae']['estimate']} {p['mae']['ci95']} dB vs last "
                f"value {p['last_value']['mae']}; coverage 90 % {cov['0.9']}"
            )
    t = Table(title="Fold-level tests (Nadeau-Bengio, Holm)")
    for col in ("comparison", "mean diff", "p (Holm)", "significant"):
        t.add_column(col)
    for k, v in rep["internal_cv"]["statistics"]["tests"].items():
        t.add_row(k, str(v["mean_diff"]), str(v["p_holm"]), str(v["significant"]))
    console.print(t)
    for c in ("internal_cv", *rep["held_back"]):
        f = rep["fairness"][c]
        n = len(f["onset"]["failures"]) + len(f["progression"]["failures"])
        console.print(f"fairness {c}: {n} rule breach(es)")
    console.print(
        f"wrote {d / 'results' / 'evaluation_results.json'} and evaluation_tables.md "
        f"({rep['seconds']} s)"
    )


@evaluate_app.command("run")
def evaluate_run(data_dir: DataDir = None) -> None:
    """Score the locked UWHVF test set and Rotterdam once; fairness; fold statistics."""
    from glaucoma_outlook.evaluation import run as R

    d = _dir(data_dir)
    try:
        rep = R.run(d)
    except F.DataError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None
    _print_evaluation(rep, d)


@evaluate_app.command("explain")
def evaluate_explain(data_dir: DataDir = None) -> None:
    """SHAP of the shipped onset forest (exact TreeSHAP); write results/shap_results.json."""
    from glaucoma_outlook.evaluation import explain as X

    d = _dir(data_dir)
    try:
        rep = X.run(d)
    except F.DataError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None
    _print_shap(rep)


def _print_shap(rep: dict) -> None:
    for c, r in rep["cohorts"].items():
        for h, s in r.items():
            top = ", ".join(f"{f['label']} {f['mean_abs_shap']}" for f in s["features"][:5])
            console.print(f"{c:10} {h} mean |SHAP|: {top}")
    console.print(f"wrote results/shap_results.json ({rep['seconds']} s)")


engine_app = typer.Typer(help="The outlook engine (M8).", no_args_is_help=True)
app.add_typer(engine_app, name="engine")


@engine_app.command("build")
def engine_build(data_dir: DataDir = None) -> None:
    """Fit the selected models on the development data and save them with a hashed manifest."""
    from glaucoma_outlook.engine import build as EB

    d = _dir(data_dir)
    try:
        m = EB.build(d)
    except F.DataError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None
    console.print(f"wrote {EB.engine_dir(d)} ({m['seconds']} s)")


@engine_app.command("predict")
def engine_predict(
    eye_file: Annotated[
        Path | None, typer.Argument(help="JSON file with one eye's history")
    ] = None,
    demo: Annotated[
        int | None, typer.Option(help="use demo eye N (1-7, from the locked test set) instead")
    ] = None,
    data_dir: DataDir = None,
) -> None:
    """Print the outlook for one eye as JSON. The file is read, never copied or logged."""
    from pydantic import ValidationError

    from glaucoma_outlook.engine import EyeHistory, load
    from glaucoma_outlook.engine.build import load_demos

    if (eye_file is None) == (demo is None):
        console.print("[red]give either an eye file or --demo N[/]")
        raise typer.Exit(2)
    try:
        engine = load(_dir(data_dir))
        if demo is not None:
            demos = load_demos(_dir(data_dir))
            if not 1 <= demo <= len(demos):
                console.print(f"[red]demo eyes are numbered 1-{len(demos)}[/]")
                raise typer.Exit(2)
            x = demos[demo - 1]
            name = f"{x['label']} ({x['kind']})" if "kind" in x else x["label"]
            Console(stderr=True).print(f"[dim]{name}[/]", highlight=False)
            eye = EyeHistory.model_validate(demos[demo - 1]["eye"])
        else:
            eye = EyeHistory.model_validate_json(eye_file.read_text(encoding="utf-8"))
    except F.DataError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None
    except ValidationError as e:
        console.print(f"[red]invalid eye file:[/] {e}")
        raise typer.Exit(2) from None
    print(engine.predict(eye).model_dump_json(indent=1))


@app.command()
def serve(
    port: Annotated[int, typer.Option(help="port on 127.0.0.1")] = 8000,
    data_dir: DataDir = None,
) -> None:
    """Run the local API on 127.0.0.1 (docs at /docs). Requests are never stored or logged."""
    import uvicorn

    from glaucoma_outlook.api.app import create_app

    console.print(f"API on http://127.0.0.1:{port}/docs (local only; Ctrl+C stops)")
    uvicorn.run(create_app(data_dir=_dir(data_dir)), host="127.0.0.1", port=port,
                access_log=False, log_level="warning")  # fmt: skip


@app.command()
def ui(
    port: Annotated[int, typer.Option(help="port on 127.0.0.1")] = 8501,
    data_dir: DataDir = None,
) -> None:
    """Open the local UI (Streamlit) on 127.0.0.1, with Streamlit's usage statistics off."""
    import os
    import subprocess
    import sys

    from glaucoma_outlook.config import ENV_DATA_DIR

    script = Path(__file__).parent / "ui" / "app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(script),
        "--server.address",
        "127.0.0.1",
        "--server.port",
        str(port),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
        "--server.maxUploadSize",
        "1",
        "--global.developmentMode",
        "false",
        "--client.toolbarMode",
        "viewer",
    ]  # fmt: skip (viewer: no "Deploy" button)
    console.print(f"UI on http://127.0.0.1:{port} (local only; Ctrl+C stops)")
    env = os.environ | {ENV_DATA_DIR: str(_dir(data_dir))}
    raise typer.Exit(subprocess.call(cmd, env=env))


@app.command()
def reproduce(
    data_dir: DataDir = None,
    skip_tuning: Annotated[
        bool, typer.Option("--skip-tuning", help="Leave out nested-CV tuning (~6 min).")
    ] = False,
) -> None:
    """Regenerate every number from the verified raw data: harmonise -> cohorts -> baselines ->
    models -> tuning -> calibration -> evaluation -> SHAP. Run `outlook data fetch` first."""
    import pandas as pd

    from glaucoma_outlook.baselines import run as B
    from glaucoma_outlook.calibration import run as K
    from glaucoma_outlook.cohort import cohorts as C
    from glaucoma_outlook.cohort import splits as S
    from glaucoma_outlook.data.harmonise import harmonise as H
    from glaucoma_outlook.data.harmonise import load_visits
    from glaucoma_outlook.evaluation import explain as X
    from glaucoma_outlook.evaluation import run as E
    from glaucoma_outlook.models import run as M5
    from glaucoma_outlook.tuning import run as T

    d = _dir(data_dir)
    try:
        steps = [
            ("harmonise", lambda: H(d)),
            ("cohort build", lambda: C.build(load_visits(d), d)),
            ("splits", lambda: S.freeze(pd.read_parquet(C.processed_dir(d) / "eyes.parquet"), d)),
            ("baselines", lambda: B.run(d)),
            ("models", lambda: M5.run(d)),
            *([] if skip_tuning else [("tuning", lambda: T.run(d))]),
            ("calibration", lambda: K.run(d)),
            ("evaluation", lambda: E.run(d)),
            ("SHAP", lambda: X.run(d)),
        ]
        reps = {}
        for name, fn in steps:
            console.print(f"[bold]>> {name}[/]")
            reps[name] = fn()
    except F.DataError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None
    if "tuning" in reps:
        _print_tuning(reps["tuning"])
    _print_evaluation(reps["evaluation"], d)
    _print_shap(reps["SHAP"])


if __name__ == "__main__":
    app()
