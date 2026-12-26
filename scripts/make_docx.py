"""Build the anonymized Word manuscript and the title page for Science and Public Policy.
Run from the repository root after compiling nsf2025_SI.tex and nsf2025_main.tex (for the .aux files)."""
import os, re, subprocess, zipfile, shutil, sys

M = "manuscript"
CSL = sys.argv[1] if len(sys.argv) > 1 else "nlm-citation-sequence.csl"
s = open(os.path.join(M, "nsf2025_main.tex")).read()
wc = sys.argv[2] if len(sys.argv) > 2 else ""

# labels -> printed numbers
lab = {}
for aux in ["nsf2025_SI.aux", "nsf2025_main.aux"]:
    for k, v in re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", open(os.path.join(M, aux)).read()):
        lab.setdefault(k, v)
s = re.sub(r"\\ref\{([^}]+)\}", lambda m: lab[m.group(1)], s)

# conditionals: ANON branch, no PREPRINT
s = re.sub(r"\\ifdefined\\PREPRINT.*?\\fi", "", s, flags=re.S)
def anon(m):
    body = m.group(1)
    parts = body.split("\\else", 1)
    return parts[0]
s = re.sub(r"\\ifdefined\\ANON(.*?)\\fi", anon, s, flags=re.S)
s = s.replace("\\date{Word count: \\WORDCOUNT}", "\\date{}")
body = s[s.index("\\begin{abstract}"):s.index("\\bibliographystyle")]
title = re.search(r"\\title\{([^}]*)\}", s).group(1)
# figures: png, single panel for figure 4
body = re.sub(r"\\includegraphics\[[^\]]*\]\{(fig[1-3][a-z_]*)\.pdf\}", r"\\includegraphics{../figures/\1.png}", body)
body = re.sub(r"\\includegraphics\[[^\]]*\]\{fig4a_quotient_2024\.pdf\}\\hfill\s*\\includegraphics\[[^\]]*\]\{fig4b_quotient_2025\.pdf\}\\hfill\s*\\includegraphics\[[^\]]*\]\{fig4c_quotient_2026\.pdf\}",
              r"\\includegraphics{../figures/fig4_quotient.png}", body)
body = re.sub(r"\\alttext\{", r"\n\nAlt text: \\textit{", body)
body = body.replace("\\resizebox{\\linewidth}{!}{%", "").replace("\\end{tabular}}", "\\end{tabular}")
body = body.replace("\\footnotesize", "").replace("\\setlength{\\tabcolsep}{4pt}", "")
doc = ("\\documentclass{article}\n\\usepackage{amsmath}\n\\usepackage{graphicx}\n\\usepackage{booktabs}\n"
       f"\\title{{{title}}}\n\\begin{{document}}\n\\maketitle\n" + body + "\n\\bibliography{nsf2025_refs}\n\\end{document}\n")
tmp = os.path.join(M, "_spp_anon_flat.tex")
open(tmp, "w").write(doc)

# reference docx with Times New Roman
ref = os.path.join(M, "_ref.docx")
with open(ref, "wb") as f:
    f.write(subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"], capture_output=True).stdout)
z = zipfile.ZipFile(ref); files = {n: z.read(n) for n in z.namelist()}; z.close()
for n in ["word/styles.xml", "word/theme/theme1.xml"]:
    if n in files:
        t = files[n].decode("utf8")
        t = re.sub(r'w:ascii="[^"]*"', 'w:ascii="Times New Roman"', t)
        t = re.sub(r'w:hAnsi="[^"]*"', 'w:hAnsi="Times New Roman"', t)
        t = re.sub(r'w:asciiTheme="[^"]*"', '', t); t = re.sub(r'w:hAnsiTheme="[^"]*"', '', t)
        t = re.sub(r'<a:latin typeface="[^"]*"', '<a:latin typeface="Times New Roman"', t)
        files[n] = t.encode("utf8")
with zipfile.ZipFile(ref, "w", zipfile.ZIP_DEFLATED) as z:
    for n, b in files.items():
        z.writestr(n, b)
out = os.path.join(M, "nsf2025_SPP_manuscript_anonymized.docx")
subprocess.run(["pandoc", "_spp_anon_flat.tex", "-o", os.path.basename(out), "--citeproc", "--bibliography=nsf2025_refs.bib",
                f"--csl={CSL}", f"--reference-doc=_ref.docx", "--resource-path=.:../figures"], cwd=M, check=True)

# title page
tp = (f"\\documentclass{{article}}\n\\begin{{document}}\n\\section*{{{title}}}\n\n"
      "Moses Boudourides\\\\\nSchool of Professional Studies, Northwestern University, 339 East Chicago Avenue, Chicago, IL 60611, USA\\\\\n"
      "Email: Moses.Boudourides@northwestern.edu\n\n"
      "Corresponding author: Moses Boudourides, Moses.Boudourides@northwestern.edu\n\n"
      f"Total word count: {wc}\n\n"
      "\\subsection*{Funding}\nThis work received no specific funding.\n\n"
      "\\subsection*{Conflict of interest}\nNone declared.\n\n"
      "\\subsection*{Data availability}\nThe harvested records, derived tables and code that reproduce every result and figure are available at https://github.com/mboudour/nsf-2025-contraction.\n\n"
      "\\subsection*{Use of generative AI}\nClaude (Anthropic) was used to assist with literature searches, writing and checking code, and drafting and editing the text. The author verified all analyses and text and takes full responsibility for the content.\n"
      "\\end{document}\n")
open(os.path.join(M, "_tp.tex"), "w").write(tp)
subprocess.run(["pandoc", "_tp.tex", "-o", "nsf2025_SPP_title_page.docx", "--reference-doc=_ref.docx"], cwd=M, check=True)
for f in ["_spp_anon_flat.tex", "_tp.tex", "_ref.docx"]:
    os.remove(os.path.join(M, f))
print("done")
