# The eqdisco book — authoring conventions

`main.tex` includes `preamble.tex` and one file per chapter from `chapters/`.
Build: `book/build.sh` (cover artwork, figures, generated appendices, PDF in `book/_build/`).
EPUB edition: `python book/epub/make_epub.py` after `book/build.sh` (needs tex4ebook, biber and dvisvgm;
output in `book/_build_epub/`). It is generated from the same chapters with an e-book preamble.
Web edition: `python book/web/make_web.py` (same requirements plus beautifulsoup4; output in
`book/_build_web/site/`, published as `book/` on the documentation site).

## Chapter template (follow exactly)

```latex
\chapter{Title}\label{ch:slug}
\begin{roadmap}
What this chapter covers, why it matters, how it connects to the previous one (3–5 sentences).
\end{roadmap}

\section{Problem and idea}            % motivation in plain words, one TikZ concept figure
\section{Theory}                      % notation of Table 1.1 (preamble macros: \Xm \yv \thv \Phim \ERR ...)
  ...
  \begin{algobox}{Name of the algorithm}{slug} ... \end{algobox}
  \begin{summarybox}{Name} 3–6 bullets: what it does, what it assumes, when to use it, main parameters. \end{summarybox}
\section{Using it in eqdisco}         % \begin{apibox}{Estimator(...)} parameters \end{apibox}
\section{Examples}                    % code via \pysnippet{examples/<sec>/plot_xx.py}{tag}, figures via \exfig
\section{Further reading}             % 3–8 references with \cite{} (keys in references.bib)
```

Rules
* Theory and experiments are kept apart (Theory vs. Examples sections).
* Every number quoted in the text is printed by an example script (`book/_logs/<script>.log` after `build_figures.py`).
* Every algorithm gets one `algobox`; every theory section ends with one `summarybox`.
* Every example script of a chapter is referenced at least once with `\exfig`; captions are descriptive sentences.
  A caption of several sentences gets a short form: `\exfig[width]{section/script_n}[First sentence.]{Full caption.}{label}`.
* Methods that are new in eqdisco are marked as such in the text; negative results are reported.
* Spelling is American; code identifiers, file names, labels and BibTeX keys are never changed.
* Concept figures (TikZ) are drawn at natural font size inside the 360 pt text width; expression trees use the styles
  `opn` (operators, blue), `varn` (variables, green) and `cstn` (constants, orange) of the preamble, the colors of `viz.plot_tree`.
* Snippet tags: in the example scripts wrap the lines to quote between `# [snippet:tag]` and `# [/snippet:tag]`.
* Figures: `book/build_figures.py` writes `figures/<section>/<script>_<n>.pdf`; `n` is the 1-based figure number inside the script.
* Citations: add BibTeX entries to `references.bib` (key style `author:year` or `author:year:topic`); only cite works that
  were checked against the publisher, DBLP, Crossref, the GP bibliography or arXiv; omit a DOI that could not be verified.

## Design

The visual identity is defined once, in `cover/brand.tex`, and shared by the book, the cover, the documentation
(`docs/_static/custom.css`, logo, banner) and the README:

* colors: Pannon blue `#285780` for headings, rules and links; navy `#14304A` for dark backgrounds; the Okabe–Ito
  palette for every data figure (`eqdisco.viz.OKABE_ITO`);
* type: Libertinus Serif and Libertinus Math for text and formulas, Raleway for headings and display, IBM Plex Mono for code;
* boxes: one geometry (colored rule on the left, light tint, title in Raleway); only the color tells the kind
  (algorithm, summary, hint, API, roadmap);
* the logo is an expression tree; the cover artwork (`cover/make_cover_art.py`) is the Lorenz attractor simulated
  from the equations that `eqdisco.SINDy` identified from data.
