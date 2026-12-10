from __future__ import annotations

import json
import re

import pandas as pd
from IPython.display import display

from . import paths
from .paths import ART, ENV, NAACL_TEX, TEX_PATH


def parse_pytest_counts(stdout: str) -> dict:
    out = {
        "passed": None,
        "failed": None,
        "skipped": None,
        "deselected": None,
        "raw": stdout.strip().splitlines()[-3:] if stdout.strip() else [],
    }
    for line in reversed(stdout.splitlines()):
        if "passed" in line or "failed" in line or "error" in line:
            for key in ("passed", "failed", "skipped", "deselected", "error", "errors"):
                m = re.search(rf"(\d+)\s+{key}", line)
                if m:
                    out[key if key != "errors" else "error"] = int(m.group(1))
            out["summary_line"] = line.strip()
            break
    return out


def _load_json(name: str) -> dict | list:
    return json.loads((ART / name).read_text())


def load_report_artifacts() -> dict:
    """Load measured JSON from ``tests/system_testing/artifacts`` (no GPU)."""
    data = {
        "SUITE": _load_json("test_suite.json"),
        "AGREE": _load_json("agreement.json"),
        "BENCH": _load_json("benchmark.json"),
        "port_rows": _load_json("portability.json"),
        "LOC": _load_json("loc.json"),
    }
    _sync_measured_env(data["BENCH"])
    return data


def _sync_measured_env(bench: dict) -> None:
    """Align protocol text with the benchmark run (device/gpu from measure step)."""
    env_path = ART / "environment.json"
    if env_path.is_file():
        snap = json.loads(env_path.read_text())
        paths.ENV.clear()
        paths.ENV.update(snap)
    if bench.get("device"):
        paths.ENV["device"] = bench["device"]
    if bench.get("gpu"):
        paths.ENV["gpu"] = bench["gpu"]


def run_report_from_artifacts() -> str:
    """Print tables and regenerate ``overleaf/evaluation.tex`` from saved artifacts."""
    data = load_report_artifacts()
    counts = collect_counts(data["SUITE"])

    def _cli_display(obj):
        if isinstance(obj, pd.DataFrame):
            print(obj.to_string())
        else:
            print(obj)

    _orig_display = display
    try:
        import sys

        sys.modules[__name__].display = _cli_display  # noqa: B018 — notebook uses real display
        show_tables(
            data["SUITE"],
            data["AGREE"],
            data["BENCH"],
            data["port_rows"],
            data["LOC"],
            counts,
        )
    finally:
        import sys

        sys.modules[__name__].display = _orig_display

    return write_system_eval_tex(
        data["SUITE"],
        data["AGREE"],
        data["BENCH"],
        data["port_rows"],
        data["LOC"],
        counts,
    )


def collect_counts(suite: dict) -> dict:
    default_counts = parse_pytest_counts(
        suite["default_suite"]["stdout"] + "\n" + suite["default_suite"]["stderr"]
    )
    dict_counts = parse_pytest_counts(
        suite["dictionary_unit"]["stdout"] + "\n" + suite["dictionary_unit"]["stderr"]
    )
    collect_txt = suite["collect"]["stdout"]
    n_unit = sum(1 for line in collect_txt.splitlines() if "::" in line and "/unit/" in line.replace("\\", "/"))
    n_int = sum(1 for line in collect_txt.splitlines() if "::" in line and "/integration/" in line.replace("\\", "/"))
    return {
        "default_counts": default_counts,
        "dict_counts": dict_counts,
        "n_unit": n_unit,
        "n_int": n_int,
    }


def show_tables(suite: dict, agree: dict, bench: dict, port_rows: list, loc: dict, counts: dict):
    print("pytest default:", counts["default_counts"])
    print("dictionary unit:", counts["dict_counts"])
    print("collected unit", counts["n_unit"], "integration", counts["n_int"])
    agree_img = agree["images"]
    print("agreement max-abs", {k: v["max_abs"] for k, v in agree_img.items()})
    print("hook cleanup", agree["hook_cleanup_baseline_max_abs"])

    perf_rows = []
    for item in bench["summary"]:
        for impl, vals in item["implementations"].items():
            perf_rows.append(
                {
                    "Workload": "Head ablation" if item["workload"] == "ablation" else "Concept steering",
                    "Impl.": impl,
                    "Images": vals["images"],
                    "Time (s)": f"{vals['mean_time_s']:.1f}±{vals['std_time_s']:.1f}",
                    "s/img": f"{vals['mean_s_per_image']:.3f}",
                    "Peak GiB": f"{vals['mean_peak_gpu_memory_gb']:.2f}",
                }
            )
    display(pd.DataFrame(perf_rows))
    display(
        pd.DataFrame(
            [
                {
                    "Model": r["model"],
                    "Configuration": r["configuration"],
                    "Δscript": r["experiment_script_changes"],
                    "Abl.": "yes" if r.get("ablation", {}).get("completed") else "no",
                    "Str.": "yes" if r.get("steering", {}).get("completed") else "no",
                }
                for r in port_rows
            ]
        )
    )
    print("LOC NNsight", loc["nnsight_python"]["total"], "DreamReader", loc["dreamreader_python"]["total"])
    print("impl-only NNsight", loc["nnsight_impl_only"], "DreamReader", loc["dreamreader_impl_only"])


def _fmt_pm(mean, std, digits=1):
    return f"{mean:.{digits}f}\\pm{std:.{digits}f}"


def _ck(ok: bool) -> str:
    return r"\ck" if ok else r"\texttimes"


def write_system_eval_tex(suite: dict, agree: dict, bench: dict, port_rows: list, loc: dict, counts: dict) -> str:
    env = paths.ENV
    sha_short = env["git_sha"][:7]
    n_pass = counts["default_counts"].get("passed") or 0
    n_fail = counts["default_counts"].get("failed") or 0
    n_skip = counts["default_counts"].get("skipped") or 0
    n_unit = counts["n_unit"]
    n_int = counts["n_int"]

    abl = next(s for s in bench["summary"] if s["workload"] == "ablation")
    ste = next(s for s in bench["summary"] if s["workload"] == "steering")
    dr_abl = abl["implementations"]["DreamReader"]
    nn_abl = abl["implementations"]["NNsight"]
    dr_ste = ste["implementations"]["DreamReader"]
    nn_ste = ste["implementations"]["NNsight"]
    diff_abl = abl["runtime_difference"]["runtime_difference_pct_from_means"]
    diff_ste = ste["runtime_difference"]["runtime_difference_pct_from_means"]
    diff_abl_std = abl["runtime_difference"]["per_rep_runtime_difference_pct_std"]
    diff_ste_std = ste["runtime_difference"]["per_rep_runtime_difference_pct_std"]
    peak = dr_abl["mean_peak_gpu_memory_gb"]

    maxabs = max(v["max_abs"] for v in agree["images"].values())
    lat_maxabs = max(v["max_abs"] for v in agree["latents"].values())
    cleanup = agree["hook_cleanup_baseline_max_abs"]

    port_lines = []
    pretty = {"sd14": "SD 1.4", "sd15": "SD 1.5", "sdxl": "SDXL", "sdxl_turbo": "SDXL-Turbo"}
    for r in port_rows:
        port_lines.append(
            f"{pretty.get(r['model'], r['model'])} & \\texttt{{{r['configuration']}}} & none & "
            f"{_ck(bool(r.get('ablation', {}).get('completed')))} & {_ck(bool(r.get('steering', {}).get('completed')))} \\\\"
        )
    port_body = "\n".join(port_lines)
    torch_ver = env["torch"].split("+")[0]
    nn_loc = loc["nnsight_python"]["total"]
    dr_loc = loc["dreamreader_python"]["total"]
    nn_only = loc["nnsight_impl_only"]
    dr_only = loc["dreamreader_impl_only"]
    n_oom = len(bench["oom"])
    gpu_name = env["gpu"]
    py_ver = env["python"]
    diffusers_ver = env["diffusers"]
    nnsight_ver = env["nnsight"]
    n_abl_img = dr_abl["images"]
    n_ste_img = dr_ste["images"]

    tex = "\n".join(
        [
            r"\section{System Evaluation}",
            r"\label{sec:system-eval}",
            "",
            "We evaluate DreamReader as a system: correctness of the existing test suite, runtime and memory relative to an equivalent NNsight implementation, configuration-based model switching, and experiment-specific lines of code. Scientific claims about steering and stitching are left to the case studies; the measurements below concern workflow behavior. We report only quantities that were measured.",
            "",
            r"\paragraph{Protocol.}",
            (
                r"All SD~1.4 comparisons use \texttt{CompVis/stable-diffusion-v1-4} (\texttt{main}), DDIM, 512$\times$512, \texttt{float16}, classifier-free guidance 7.5, batch size 1, and a saved initial-noise tensor per prompt. Interventions edit the Attention module \emph{output} (after \texttt{to\_out}), matching \texttt{t2i-localise}, and apply to both CFG halves. Head ablation zeros one head; steering adds $\alpha\mathbf{v}$ for a CAA direction estimated once with \texttt{t2i\_interp.linear\_steering.CAA} and reused. Timing excludes model load, image saving, metrics, and remote logging; GPU execution is synchronized around the timer. Three warmup generations precede three timed repetitions, NNsight then DreamReader, one model on the GPU at a time. Evaluation code lives in \texttt{dream\_reader/tests/system\_testing} and is driven by \texttt{dream\_reader/tests/system\_testing/system\_eval.ipynb}. Environment: toolkit commit \texttt{"
                + sha_short
                + "}, Python "
                + py_ver
                + ", PyTorch "
                + torch_ver
                + ", diffusers "
                + diffusers_ver
                + ", nnsight "
                + nnsight_ver
                + ", "
                + gpu_name
                + "."
            ),
            "",
            r"\paragraph{Testing.}",
            (
                r"Table~\ref{tab:system-tests} summarizes the suite. Unit tests cover accessors, mappers, output containers, and mocked workflow CLIs. Integration tests are placeholders in \texttt{tests/integration}. We distinguish two functional comparisons. (i)~An \emph{independently written} NNsight reference for head ablation and CAA steering, using identical weights, latents, scheduler, and arithmetic: pixel $\ell_\infty$ was $"
                + f"{maxabs:g}"
                + r"$ and latent $\ell_\infty$ was $"
                + f"{lat_maxabs:g}"
                + r"$ at 4 DDIM steps, and a baseline regenerated after an intervention matched the pre-intervention baseline ($\ell_\infty="
                + f"{cleanup:g}"
                + r"$). (ii)~The vendored SAE suite from \href{https://github.com/saprmarks/dictionary_learning}{saprmarks/dictionary\_learning} (v0.1.0; relative tolerance $0.5\%$), which compares training metrics against stored values via \texttt{nnsight.LanguageModel}. Those GPU end-to-end tests were not executed: upstream documents that H100 results miss the tolerance and pins nnsight~$0.3.7$. Default \texttt{pytest tests -m \"not slow\"} (scratch files ignored): "
                + f"{n_pass} passed, {n_fail} failed, {n_skip} skipped."
            ),
            "",
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{lrrr p{4.6cm}}",
            r"\toprule",
            r"Category & $n$ & Pass & Fail/skip & Scope \\",
            r"\midrule",
            rf"Unit & {n_unit} & {n_pass}$^\dagger$ & {n_fail} fail, {n_skip} skip & accessors, mappers, mocked CLIs \\",
            rf"Integration & {n_int} & -- & placeholders / skip & training pipeline TODOs \\",
            r"Functional (NNsight ref.) & 1 & 1$^\ddagger$ & -- & independently written; not an external repo \\",
            r"Functional (SAE repo) & 2 & -- & not run & \texttt{dictionary\_learning}; tol.\ $0.5\%$ \\",
            r"\bottomrule",
            r"\end{tabular}",
            rf"\caption{{Test inventory at commit \texttt{{{sha_short}}}. $^\dagger$Default suite, excluding slow GPU tests and scratch files. $^\ddagger$Measured separately: image/latent agreement with the NNsight reference.}}",
            r"\label{tab:system-tests}",
            r"\end{table}",
            "",
            r"\paragraph{Runtime and memory.}",
            (
                r"Two matched workloads on SD~1.4: (1)~eight validated cross-attention heads, each zero-ablated independently, over three denoising windows; (2)~one saved eyeglasses CAA direction, three strengths $\alpha\in\{1,5,10\}$, same windows. Both use 16 prompts ("
                + str(n_abl_img)
                + " and "
                + str(n_ste_img)
                + r" images). Timing used 8 DDIM steps with windows scaled from a 20-step schedule, $(0,3)$, $(3,6)$, $(6,8)$, after numerical agreement at 4 steps. Table~\ref{tab:system-perf} reports mean$\pm$std over three repetitions. Runtime difference is $100(T_{\mathrm{DreamReader}}/T_{\mathrm{NNsight}}-1)$. DreamReader vs NNsight: ablation $"
                + f"{diff_abl:.1f}\\pm{diff_abl_std:.1f}"
                + r"\%$; steering $"
                + f"{diff_ste:.1f}\\pm{diff_ste_std:.1f}"
                + r"\%$. Peak allocated memory was $"
                + f"{peak:.2f}"
                + r"$\,GiB (both implementations resident, so this is not an exclusive single-model footprint). Out-of-memory failures: "
                + str(n_oom)
                + "."
            ),
            "",
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\begin{tabular}{llrrr}",
            r"\toprule",
            r"Workload & Impl. & Images & Time (s) & s/img \\",
            r"\midrule",
            rf"Head ablation & NNsight & {nn_abl['images']} & ${_fmt_pm(nn_abl['mean_time_s'], nn_abl['std_time_s'])}$ & ${nn_abl['mean_s_per_image']:.3f}$ \\",
            rf"Head ablation & DreamReader & {dr_abl['images']} & ${_fmt_pm(dr_abl['mean_time_s'], dr_abl['std_time_s'])}$ & ${dr_abl['mean_s_per_image']:.3f}$ \\",
            rf"Concept steering & NNsight & {nn_ste['images']} & ${_fmt_pm(nn_ste['mean_time_s'], nn_ste['std_time_s'])}$ & ${nn_ste['mean_s_per_image']:.3f}$ \\",
            rf"Concept steering & DreamReader & {dr_ste['images']} & ${_fmt_pm(dr_ste['mean_time_s'], dr_ste['std_time_s'])}$ & ${dr_ste['mean_s_per_image']:.3f}$ \\",
            r"\bottomrule",
            r"\end{tabular}",
            rf"\caption{{SD~1.4 runtime on {gpu_name} (8 DDIM steps, \texttt{{float16}}, 512$^2$). Peak allocated GPU memory was ${peak:.2f}$\,GiB for the reported cells. Times are mean$\pm$std over three sequential repetitions (NNsight, then DreamReader).}}",
            r"\label{tab:system-perf}",
            r"\end{table}",
            "",
            r"\paragraph{Configuration-based model switching.}",
            r"The localisation and CAA steering CLIs take a Hydra \texttt{model\_key=} override; the experiment functions in the evaluation notebook are unchanged. Switching models is \texttt{t2i-localise model\_key=stabilityai/stable-diffusion-xl-base-1.0} or \texttt{t2i-steer --config-name=steer/caa model\_key=stabilityai/sdxl-turbo}. Notebook configs \texttt{sd14}, \texttt{sd15}, \texttt{sdxl}, and \texttt{sdxl\_turbo} specify \texttt{model\_key}, CFG, resolution, step count, localisation target, and steering layer. A one-head ablation and a two-pair CAA run completed as in Table~\ref{tab:system-port-loc}. Steering vectors were re-estimated per model; configuration portability does not imply that one vector transfers. A config can add any architecture that loads through \texttt{AutoPipelineForText2Image} and exposes hookable \texttt{nn.Module}s. The stock localisation CLI hardcodes \texttt{StableDiffusionPipeline}; SDXL/Turbo therefore require the AutoPipeline path already used by \texttt{t2i-steer}. New attention layouts or denoisers may need code changes.",
            "",
            r"\paragraph{Lines of code.}",
            (
                "The NNsight and DreamReader cells implement the same task (load, prompts/seeds, timestep windows, sweeps, generation). Counting non-blank, non-comment Python with shared helpers included, NNsight uses "
                + str(nn_loc)
                + " lines and DreamReader "
                + str(dr_loc)
                + " (implementation cells alone: "
                + str(nn_only)
                + r" vs.\ "
                + str(dr_only)
                + "). Neither added custom YAML. This is reduced experiment-specific implementation, not a measure of developer time."
            ),
            "",
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabularx}{\linewidth}{@{}l>{\raggedright\arraybackslash}Xccc@{}}",
            r"\toprule",
            r"Model & Configuration & $\Delta$script & Abl. & Str. \\",
            r"\midrule",
            port_body,
            r"\bottomrule",
            r"\end{tabularx}",
            r"\caption{Portability of the unchanged notebook experiment functions across model configs (only \texttt{model\_key} and native generation settings vary). Matched-workload LOC counts appear in the preceding paragraph.}",
            r"\label{tab:system-port-loc}",
            r"\end{table}",
            "",
            r"\paragraph{Limitations.}",
            r"Timing used 8 rather than 20 DDIM steps so three full 16-prompt repetitions would finish; windows were scaled accordingly. Default PNDM was replaced with DDIM so the UNet call count equals \texttt{num\_inference\_steps}. Head ablation follows the localisation site (post-projection), not a pre-\texttt{to\_out} split. The SAE functional tests against the external repository were not run on this H100. Peak memory was recorded with both implementations loaded.",
            "",
        ]
    )
    TEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEX_PATH.write_text(tex)
    print("Wrote", TEX_PATH)
    print(TEX_PATH.read_text()[:1800], "...")
    return tex


def patch_naacl_agreement_table(paper_agree: dict) -> None:
    if not NAACL_TEX.exists() or not paper_agree:
        return
    maliha = paper_agree.get("maliha_head_ablation", {})
    casteer = paper_agree.get("casteer_erasure", {})
    unbox = paper_agree.get("unbox_add_feature", {})
    rows = [
        (
            r"Localization & Cross-Attention Interventions & Targeted head ablation",
            maliha.get("latent_linf"),
            maliha.get("pixel_linf"),
        ),
        (
            r"Steering & CASteer & Concept erasure",
            casteer.get("latent_linf"),
            casteer.get("pixel_linf"),
        ),
        (
            r"SAEs & SDXL-Unbox & Feature addition",
            unbox.get("latent_linf"),
            unbox.get("pixel_linf"),
        ),
    ]
    text = NAACL_TEX.read_text()
    start = text.find(r"\label{tab:system-agreement}")
    if start < 0:
        print("NAACL tex has no tab:system-agreement; skip patch")
        return
    tabular_start = text.rfind(r"\begin{tabular}", 0, start)
    tabular_end = text.find(r"\end{tabular}", start)
    if tabular_start < 0 or tabular_end < 0:
        print("could not locate agreement tabular; skip patch")
        return
    block = text[tabular_start:tabular_end]
    new_block = block
    for prefix, lat, pix in rows:
        old = None
        for line in block.splitlines():
            if prefix.split(" & ")[0] in line and prefix.split(" & ")[2] in line:
                old = line
                break
        if old is None:
            continue
        lat_s = f"{lat:g}" if isinstance(lat, (int, float)) else "--"
        pix_s = f"{pix:g}" if isinstance(pix, (int, float)) else "--"
        new_line = f"{prefix} & ${lat_s}$ & ${pix_s}$ \\\\"
        new_block = new_block.replace(old, new_line)
    text = text[:tabular_start] + new_block + text[tabular_end:]
    NAACL_TEX.write_text(text)
    print("Patched", NAACL_TEX)
