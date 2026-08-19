from __future__ import annotations

import copy
import html
import os
import re
from typing import Any, Dict, List, Optional


def _get_nested(d: Dict[str, Any], path: List[str], default: Any = None) -> Any:
    cur: Any = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, float):
        s = f"{value:.3f}".rstrip("0").rstrip(".")
        return s if s else "0"
    return str(value)


def _fmt_fixed(value: Any, digits: int = 2) -> str:
    if value is None or value == "":
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _maybe_raw_field(raw_cfg: Dict[str, Any], path: List[str]) -> str:
    return _fmt(_get_nested(raw_cfg, path))


def _compute_max_sample_size(cfg: Dict[str, Any]) -> str:
    cohort_size = _get_nested(cfg, ["cohort", "cohort_size"])
    ncohort = _get_nested(cfg, ["cohort", "ncohort"])
    if isinstance(cohort_size, int) and isinstance(ncohort, int):
        return str(cohort_size * ncohort)
    return ""


def _build_boin_table1_html(validated_cfg: Dict[str, Any]) -> str:
    from BOIN_GPT import generate_boin_decision_matrix

    cohort_size = _get_nested(validated_cfg, ["cohort", "cohort_size"], 3)
    ncohort = _get_nested(validated_cfg, ["cohort", "ncohort"])
    n_max = cohort_size * ncohort if isinstance(cohort_size, int) and isinstance(ncohort, int) else 30
    rows = generate_boin_decision_matrix(copy.deepcopy(validated_cfg), n_min=int(cohort_size), n_max=int(n_max))

    def chunked(seq: List[Dict[str, Any]], size: int) -> List[List[Dict[str, Any]]]:
        return [seq[i : i + size] for i in range(0, len(seq), size)]

    parts: List[str] = []
    for chunk in chunked(rows, 15):
        headers = "".join(f"<th>{row['n']}</th>" for row in chunk)
        escalate = "".join(
            f"<td>{'' if row['escalate_max'] is None else row['escalate_max']}</td>" for row in chunk
        )
        stay = "".join(f"<td>{html.escape(row['stay_text'])}</td>" for row in chunk)
        deesc = "".join(
            f"<td>{'' if row['deescalate_min'] is None else row['deescalate_min']}</td>" for row in chunk
        )
        elim = "".join(
            f"<td>{'' if row['eliminate_min'] is None else row['eliminate_min']}</td>" for row in chunk
        )
        parts.append(
            """
<table class="report-table decision-table">
  <tbody>
    <tr class="super-head">
      <th colspan="""
            + str(len(chunk) + 1)
            + """>The number of evaluable patients treated at current dose</th>
    </tr>
    <tr class="sub-head">
      <th class="left">Decision</th>
      """
            + headers
            + """
    </tr>
    <tr>
      <th class="left">Escalate if # of DLT &lt;=</th>
      """
            + escalate
            + """
    </tr>
    <tr>
      <th class="left">Stay if # of DLT =</th>
      """
            + stay
            + """
    </tr>
    <tr>
      <th class="left">De-escalate if # of DLT &gt;=</th>
      """
            + deesc
            + """
    </tr>
    <tr>
      <th class="left">Eliminate if # of DLT &gt;=</th>
      """
            + elim
            + """
    </tr>
  </tbody>
</table>
"""
        )
    return "\n".join(parts)


def _build_boin_table2_html(sim_result: Dict[str, Any]) -> str:
    n_doses = int(sim_result["n_doses"])
    dose_headers = "".join(f"<th>{i}</th>" for i in range(1, n_doses + 1))
    rows_html: List[str] = []

    for row in sim_result["rows"]:
        td = "".join(f"<td>{_fmt_fixed(x)}</td>" for x in row["true_dlt"])
        sel = "".join(f"<td>{_fmt_fixed(x)}</td>" for x in row["selection_pct"])
        pts = "".join(f"<td>{_fmt_fixed(x)}</td>" for x in row["pct_pts_treated_mean"])
        mean_n = _fmt_fixed(row["mean_n_patients"])
        early = _fmt_fixed(row["pct_early_stop"])
        rows_html.append(
            f"""
<tr class="scenario-head">
  <th colspan="{n_doses + 3}">Scenario {row['scenario_index']}</th>
</tr>
<tr>
  <td class="left"><strong>True DLT Rate</strong></td>
  {td}
  <td></td>
  <td></td>
</tr>
<tr>
  <td class="left"><strong>Selection %</strong></td>
  {sel}
  <td></td>
  <td>{early}</td>
</tr>
<tr>
  <td class="left"><strong>% Pts Treated</strong></td>
  {pts}
  <td>{mean_n}</td>
  <td></td>
</tr>
"""
        )

    return (
        """
<table class="report-table oc-table">
  <thead>
    <tr class="super-head">
      <th></th>
      <th colspan="""
        + str(n_doses)
        + """>Dose Level</th>
      <th rowspan="2">Number of Patients</th>
      <th rowspan="2">% Early Stopping</th>
    </tr>
    <tr class="sub-head">
      <th></th>
      """
        + dose_headers
        + """
    </tr>
  </thead>
  <tbody>
"""
        + "".join(rows_html)
        + """
  </tbody>
</table>
"""
    )


def _build_boin_figure1_html() -> str:
    return """
<svg viewBox="0 0 980 930" width="100%" height="auto" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <style>
      .shape { fill: #fff; stroke: #222; stroke-width: 1.5; }
      .txt { font: 18px "Helvetica Neue", Arial, sans-serif; fill: #111; }
      .small { font: 15px "Helvetica Neue", Arial, sans-serif; fill: #111; }
      .arrow { stroke: #222; stroke-width: 1.5; fill: none; marker-end: url(#m); }
    </style>
    <marker id="m" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">
      <path d="M0,0 L0,6 L9,3 z" fill="#222"></path>
    </marker>
  </defs>
  <ellipse class="shape" cx="490" cy="58" rx="112" ry="34" />
  <text class="txt" x="490" y="46" text-anchor="middle">Start</text>
  <text class="txt" x="490" y="68" text-anchor="middle">at the prespecified</text>
  <text class="txt" x="490" y="90" text-anchor="middle">starting dose</text>

  <path class="arrow" d="M490 92 L490 154" />
  <rect class="shape" x="390" y="154" width="200" height="92" />
  <text class="txt" x="490" y="198" text-anchor="middle">Treat a cohort</text>
  <text class="txt" x="490" y="222" text-anchor="middle">of 3 patients</text>

  <path class="arrow" d="M490 246 L490 302" />
  <polygon class="shape" points="490,302 588,372 490,442 392,372" />
  <text class="txt" x="490" y="356" text-anchor="middle">Is the</text>
  <text class="txt" x="490" y="380" text-anchor="middle">stopping rule</text>
  <text class="txt" x="490" y="404" text-anchor="middle">met</text>

  <path class="arrow" d="M392 372 L182 372" />
  <text class="txt" x="302" y="358" text-anchor="middle">Yes</text>
  <ellipse class="shape" cx="110" cy="372" rx="106" ry="34" />
  <text class="txt" x="110" y="362" text-anchor="middle">Stop the trial and</text>
  <text class="txt" x="110" y="386" text-anchor="middle">select the MTD</text>

  <path class="arrow" d="M490 442 L490 500" />
  <text class="txt" x="520" y="474">No</text>
  <polygon class="shape" points="490,500 630,594 490,688 350,594" />
  <text class="txt" x="490" y="566" text-anchor="middle">Compute</text>
  <text class="txt" x="490" y="590" text-anchor="middle">the DLT rate*</text>
  <text class="txt" x="490" y="614" text-anchor="middle">at the current</text>
  <text class="txt" x="490" y="638" text-anchor="middle">dose</text>

  <path class="arrow" d="M350 594 L132 594 L132 724" />
  <text class="txt" x="296" y="580" text-anchor="middle">&le; 0.197</text>
  <rect class="shape" x="40" y="724" width="210" height="78" />
  <text class="txt" x="145" y="768" text-anchor="middle">Escalate the dose</text>

  <path class="arrow" d="M490 688 L490 724" />
  <text class="txt" x="490" y="712" text-anchor="middle">Within (0.197, 0.298]</text>
  <rect class="shape" x="385" y="724" width="210" height="78" />
  <text class="txt" x="490" y="762" text-anchor="middle">Retain the current</text>
  <text class="txt" x="490" y="786" text-anchor="middle">dose</text>

  <path class="arrow" d="M630 594 L850 594 L850 724" />
  <text class="txt" x="684" y="580" text-anchor="middle">&gt; 0.298</text>
  <rect class="shape" x="730" y="724" width="210" height="78" />
  <text class="txt" x="835" y="762" text-anchor="middle">De-escalate the</text>
  <text class="txt" x="835" y="786" text-anchor="middle">dose</text>

  <path class="arrow" d="M145 802 L145 826 L490 826 L490 802" />
  <path class="arrow" d="M835 802 L835 826 L490 826" />
  <path class="arrow" d="M490 154 L945 154 L945 826 L490 826" />

  <text class="small" x="104" y="878" text-anchor="start">* DLT rate =</text>
  <line x1="206" y1="860" x2="796" y2="860" stroke="#222" stroke-width="1" />
  <text class="small" x="500" y="846" text-anchor="middle">Total number of patients who experienced DLT at the current dose</text>
  <text class="small" x="500" y="888" text-anchor="middle">Total number of evaluable patients treated at the current dose</text>
</svg>
"""


def _build_boin_appendix2_html(validated_cfg: Dict[str, Any]) -> str:
    from BOIN_GPT import classify_one_boin_case

    cohort_size = int(_get_nested(validated_cfg, ["cohort", "cohort_size"], 3))
    n_max_raw = _compute_max_sample_size(validated_cfg)
    n_max = min(14, int(n_max_raw) if n_max_raw else 14)
    n_min = max(3, cohort_size)
    labels = list(range(n_min, n_max + 1))
    y_max = n_max
    cell = 56
    left = 106
    top = 82
    width = left + cell * len(labels) + 24
    height = top + cell * (y_max + 1) + 30
    colors = {"E": "#d9d9d9", "S": "#bcbcbc", "D": "#989898", "DE": "#6e6e6e"}
    decision_to_code = {
        "escalate": "E",
        "stay": "S",
        "de-escalate": "D",
        "eliminate": "DE",
    }
    legend = [
        ("E", "Escalate to the next higher dose"),
        ("DE", "De-escalate and eliminate\nthe current and higher doses"),
        ("D", "De-escalate to the next lower dose"),
        ("S", "Stay at the current dose"),
    ]

    cells: List[str] = []
    for x_idx, n_eval in enumerate(labels):
        for y_dlt in range(0, n_eval + 1):
            decision = classify_one_boin_case(copy.deepcopy(validated_cfg), n_eval, y_dlt)
            code = decision_to_code.get(str(decision["decision"]), "")
            x = left + x_idx * cell
            y = top + (y_max - y_dlt) * cell
            cells.append(
                f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{colors.get(code, "#ffffff")}" '
                'stroke="#ffffff" stroke-width="1"/>'
            )
            cells.append(
                f'<text x="{x + cell / 2}" y="{y + cell / 2 + 7}" text-anchor="middle" '
                f'font-family="Helvetica Neue, Arial, sans-serif" font-size="18" fill="#111">{html.escape(code)}</text>'
            )

    x_ticks = "".join(
        f'<text x="{left + i * cell + cell / 2}" y="{top + cell * (y_max + 1) + 26}" text-anchor="middle" '
        f'font-family="Helvetica Neue, Arial, sans-serif" font-size="16" fill="#111">{n}</text>'
        for i, n in enumerate(labels)
    )
    y_ticks = "".join(
        f'<text x="{left - 16}" y="{top + (y_max - y) * cell + cell / 2 + 6}" text-anchor="end" '
        f'font-family="Helvetica Neue, Arial, sans-serif" font-size="16" fill="#111">{y}</text>'
        for y in range(0, y_max + 1)
    )

    legend_svg = []
    cursor_y = 126
    for code, desc in legend:
        lines = desc.split("\n")
        legend_svg.append(
            f'<rect x="118" y="{cursor_y - 18}" width="26" height="26" fill="{colors[code]}" stroke="#fff"/>'
        )
        tspan_lines = "".join(
            f'<tspan x="172" dy="0">{html.escape(code)} = {html.escape(lines[0])}</tspan>'
            if idx == 0
            else f'<tspan x="172" dy="22">{html.escape(line)}</tspan>'
            for idx, line in enumerate(lines)
        )
        legend_svg.append(
            f'<text x="172" y="{cursor_y + 2}" font-family="Helvetica Neue, Arial, sans-serif" '
            f'font-size="18" fill="#111">{tspan_lines}</text>'
        )
        cursor_y += 22 * len(lines) + 16

    return f"""
<svg class="appendix-svg" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">
  <line x1="{left}" y1="{top - 8}" x2="{left + cell * len(labels)}" y2="{top - 8}" stroke="#111" stroke-width="1.2" />
  <line x1="{left - 8}" y1="{top}" x2="{left - 8}" y2="{top + cell * (y_max + 1)}" stroke="#111" stroke-width="1.2" />
  {''.join(cells)}
  {x_ticks}
  {y_ticks}
  <text x="{left + cell * len(labels) / 2}" y="{top + cell * (y_max + 1) + 56}" text-anchor="middle"
        font-family="Helvetica Neue, Arial, sans-serif" font-size="18" font-weight="700" fill="#111">
    Number of evaluable patients treated at current dose
  </text>
  <text x="34" y="{top + cell * (y_max + 1) / 2}" text-anchor="middle"
        font-family="Helvetica Neue, Arial, sans-serif" font-size="18" font-weight="700" fill="#111"
        transform="rotate(-90 34 {top + cell * (y_max + 1) / 2})">
    Number of patients with DLT
  </text>
  <text x="118" y="104" font-family="Helvetica Neue, Arial, sans-serif" font-size="18" fill="#111">Decision</text>
  {''.join(legend_svg)}
</svg>
"""


def _render_template(template_html: str, text_fields: Dict[str, str], html_fields: Dict[str, str]) -> str:
    rendered = template_html

    def replace_field(src: str, field_name: str, replacement: str) -> str:
        pattern = re.compile(
            rf'(<(?P<tag>[a-zA-Z0-9]+)(?P<attrs>[^>]*\bdata-field="{re.escape(field_name)}"[^>]*)>)(?P<body>.*?)(</(?P=tag)>)',
            flags=re.DOTALL,
        )
        return pattern.sub(lambda m: m.group(1) + replacement + m.group(5), src)

    for name, value in text_fields.items():
        rendered = replace_field(rendered, name, html.escape(value))
    for name, value in html_fields.items():
        rendered = replace_field(rendered, name, value)
    return rendered


def _safe_filename(raw_name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("._")
    return cleaned or "protocol_generated"


def generate_protocol_html(
    *,
    raw_cfg: Dict[str, Any],
    validated_cfg: Dict[str, Any],
    sim_result: Optional[Dict[str, Any]],
    output_dir: str,
) -> Optional[str]:
    if validated_cfg.get("design") != "BOIN":
        return None

    template_path = os.path.join(os.path.dirname(__file__), "protocol_template_reusable.html")
    with open(template_path, "r", encoding="utf-8") as f:
        template_html = f.read()

    raw_trial_name = _get_nested(raw_cfg, ["trial_name"], "")
    boin_cfg = _get_nested(raw_cfg, ["boin"], {})
    overdose_cfg = _get_nested(boin_cfg, ["overdose_control"], {})
    stop_rule_cfg = _get_nested(raw_cfg, ["stop_rule"], {})
    text_fields: Dict[str, str] = {
        "trial_name": _fmt(raw_trial_name),
        "target_toxicity": _fmt(raw_cfg.get("target_tox")),
        "max_sample_size": _compute_max_sample_size(raw_cfg),
        "cohort_size": _maybe_raw_field(raw_cfg, ["cohort", "cohort_size"]),
        "dlt_section": "",
        "dlt_window": "the first cycle",
        "lambda_e": _fmt(_get_nested(validated_cfg, ["computed", "lambda_e"])),
        "lambda_d": _fmt(_get_nested(validated_cfg, ["computed", "lambda_d"])),
        "phi1": _fmt(_get_nested(validated_cfg, ["boin", "phi1"])),
        "phi2": _fmt(_get_nested(validated_cfg, ["boin", "phi2"])),
        "target_toxicity_repeat": _fmt(raw_cfg.get("target_tox")),
        "elim_cutoff": _fmt(_get_nested(raw_cfg, ["boin", "overdose_control", "cutoff"])),
        "min_patients_for_elimination": "3",
        "n_dose": _maybe_raw_field(raw_cfg, ["dose", "n_dose"]),
        "elim_cutoff_repeat": _fmt(_get_nested(raw_cfg, ["boin", "overdose_control", "cutoff"])),
        "starting_dose": _maybe_raw_field(raw_cfg, ["dose", "start_dose_idx"]),
        "max_sample_size_repeat": _compute_max_sample_size(raw_cfg),
        "stop_m": _maybe_raw_field(stop_rule_cfg, ["m"]),
        "additional_n": "",
        "simulation_n": "" if sim_result is None else _fmt(sim_result.get("nsim")),
        "target_toxicity_oc": _fmt(raw_cfg.get("target_tox")),
        "spec_n_dose": _maybe_raw_field(raw_cfg, ["dose", "n_dose"]),
        "spec_starting_dose": _maybe_raw_field(raw_cfg, ["dose", "start_dose_idx"]),
        "spec_max_sample_size": _compute_max_sample_size(raw_cfg),
        "spec_cohort_size": _maybe_raw_field(raw_cfg, ["cohort", "cohort_size"]),
        "spec_stop_m": _maybe_raw_field(stop_rule_cfg, ["m"]),
        "spec_accelerated_titration": _maybe_raw_field(boin_cfg, ["accelerated_titration", "enabled"]),
        "spec_target_toxicity": _fmt(raw_cfg.get("target_tox")),
        "spec_use_default_boundaries": _maybe_raw_field(boin_cfg, ["use_default_boundaries"]),
        "spec_phi2": _maybe_raw_field(boin_cfg, ["phi2"]),
        "spec_phi1": _maybe_raw_field(boin_cfg, ["phi1"]),
        "spec_lambda_e": _fmt(_get_nested(validated_cfg, ["computed", "lambda_e"])),
        "spec_lambda_d": _fmt(_get_nested(validated_cfg, ["computed", "lambda_d"])),
        "spec_elim_cutoff": _maybe_raw_field(overdose_cfg, ["cutoff"]),
        "spec_check_lowest_dose": _maybe_raw_field(overdose_cfg, ["check_lowest_dose"]),
        "spec_check_final_mtd_deesc_bound": _maybe_raw_field(overdose_cfg, ["check_final_mtd_deesc_bound"]),
        "spec_simulation_n": "" if sim_result is None else _fmt(sim_result.get("nsim")),
        "spec_seed": "" if sim_result is None else _fmt(sim_result.get("seed")),
    }

    # Fill derived BOIN values from runtime rules when raw fields are blank.
    needs_runtime_defaults = any(
        not text_fields[key] for key in ("lambda_e", "lambda_d", "phi1", "phi2", "elim_cutoff")
    )
    if needs_runtime_defaults:
        try:
            from BOIN_GPT import BOINTrialEngine

            engine = BOINTrialEngine(copy.deepcopy(validated_cfg))
            if not text_fields["lambda_e"]:
                text_fields["lambda_e"] = _fmt(engine.lambda_e)
                text_fields["spec_lambda_e"] = text_fields["lambda_e"]
            if not text_fields["lambda_d"]:
                text_fields["lambda_d"] = _fmt(engine.lambda_d)
                text_fields["spec_lambda_d"] = text_fields["lambda_d"]
            if not text_fields["phi1"]:
                text_fields["phi1"] = _fmt(engine.phi1)
            if not text_fields["phi2"]:
                text_fields["phi2"] = _fmt(engine.phi2)
            if not text_fields["spec_phi1"]:
                text_fields["spec_phi1"] = "Default" if engine.use_default_boundaries else _fmt(engine.phi1)
            if not text_fields["spec_phi2"]:
                text_fields["spec_phi2"] = "Default" if engine.use_default_boundaries else _fmt(engine.phi2)
            if not text_fields["elim_cutoff"]:
                text_fields["elim_cutoff"] = _fmt(engine.elim_cutoff)
                text_fields["elim_cutoff_repeat"] = text_fields["elim_cutoff"]
                text_fields["spec_elim_cutoff"] = text_fields["elim_cutoff"]
        except Exception:
            pass

    if not text_fields["spec_phi1"] and _get_nested(validated_cfg, ["boin", "use_default_boundaries"]) is True:
        text_fields["spec_phi1"] = "Default"
    if not text_fields["spec_phi2"] and _get_nested(validated_cfg, ["boin", "use_default_boundaries"]) is True:
        text_fields["spec_phi2"] = "Default"

    html_fields: Dict[str, str] = {
        "figure1_html": _build_boin_figure1_html(),
        "table1_html": _build_boin_table1_html(validated_cfg),
        "appendix2_html": _build_boin_appendix2_html(validated_cfg),
        "table2_html": "" if sim_result is None else _build_boin_table2_html(sim_result),
    }

    rendered = _render_template(template_html, text_fields, html_fields)

    trial_name = text_fields["trial_name"] or "protocol_generated"
    out_name = _safe_filename(trial_name) + ".html"
    out_path = os.path.join(output_dir, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(rendered)
    return out_path
