"""Convertit le rapport LaTeX en DOCX (pandoc) après simplification des éléments propres à LaTeX."""
import re, subprocess, pathlib
ici = pathlib.Path(__file__).resolve().parent.parent / "rapport_final"
s = (ici / "Rapport_Final_TDs_TPs.tex").read_text()
corps = s[s.index(r"\begin{document}"):]
# page de garde -> titre simple
garde = re.search(r"\\begin\{titlepage\}.*?\\end\{titlepage\}", corps, re.S).group(0)
corps = corps.replace(garde, r"""
\begin{center}
\includegraphics[width=5cm]{images/logo_uae.png}\quad\includegraphics[width=2.2cm]{images/logo_fs.png}

\textbf{Apprentissage Automatique et Profond}

Rapport des travaux dirigés et des travaux pratiques

Réalisé par : \textbf{Anass ERAOUI}

Encadré par : \textbf{Pr. El Khatir HAIMOUDI}

Master 2 DevOps et Cloud Computing --- Module Apprentissage Automatique et Profond (M/S9)

Ressource pédagogique : \url{https://sites.google.com/site/haimoudielkhatir/master/cours/apprentissage-automatique-et-profond}

Année universitaire 2026 -- 2027
\end{center}
""")
corps = re.sub(r"\\capture\{(.*?)\}\{(.*?)\}\{(.*?)\}",
               lambda m: "\\begin{figure}\\centering\\includegraphics[width=%s\\linewidth]{../%s}\\caption{%s}\\end{figure}" % (m.group(3), m.group(1), m.group(2)), corps)
corps = corps.replace(r"\begin{resultat}", r"\begin{quote}\textbf{Résultat.} ").replace(r"\end{resultat}", r"\end{quote}")
corps = re.sub(r"\\(begin|end)\{adjustbox\}(\{[^}]*\})?", "", corps)
for c in [r"\tableofcontents", r"\listoffigures", r"\listoftables", r"\pagenumbering{arabic}", r"\setcounter{page}{1}", r"\appendix"]:
    corps = corps.replace(c, "")
corps = re.sub(r"\\addcontentsline\{toc\}\{chapter\}\{[^}]*\}", "", corps)
corps = corps.replace("≈", r"$\approx$")
pre = "\\documentclass{report}\n\\usepackage{amsmath}\n\\usepackage{graphicx}\n\\usepackage{hyperref}\n"
(ici / "_pandoc.tex").write_text(pre + corps)
subprocess.run(["pandoc", "_pandoc.tex", "-f", "latex", "-o", "Rapport_Final_TDs_TPs.docx", "--toc",
                "--toc-depth=2", "--number-sections", "--resource-path=.:..", "-M", "lang=fr-FR",
                "-M", "title=Apprentissage Automatique et Profond — Rapport des TDs et TPs",
                "-M", "author=Anass ERAOUI"], cwd=ici, check=True)
(ici / "_pandoc.tex").unlink()
print("ok")
