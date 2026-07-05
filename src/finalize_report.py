"""Fill the results table into report/REPORT.md and (re)build the PDF.
Run after run_eval_all.py has produced outputs/results_all.json."""
import os, json, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
REPORT = os.path.join(ROOT, "report", "REPORT.md")
LABELS = {"random": "Random", "wm_novlm": "WM-plan (no VLM, reward head)",
          "wm_vlm": "WM-plan + VLM (CLIP on imagined frames)"}


def main():
    res = json.load(open(os.path.join(OUT, "results_all.json")))
    rows = ["| Method | Success rate | Mean return | Mean steps | Successes |",
            "|---|---|---|---|---|"]
    for m in ["random", "wm_novlm", "wm_vlm"]:
        r = res[m]
        rows.append(f"| {LABELS[m]} | {r['success_rate']:.2f} | {r['mean_return']:.3f} "
                    f"| {r['mean_steps']:.1f} | {r['successes']}/{r['episodes']} |")
    table = "\n".join(rows)

    txt = open(REPORT, encoding="utf-8").read()
    txt = txt.replace("RESULTS_TABLE_PLACEHOLDER", table)
    open(REPORT, "w", encoding="utf-8").write(txt)
    print("filled REPORT.md table")

    # build PDF
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "make_pdf.py")],
                   check=True)


if __name__ == "__main__":
    main()
