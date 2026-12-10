"""Checks on the paper source in paper/main.tex: wiring of figures and tables, not the text.

The prose is written by the author. These tests guard that every figure and table that main.tex
includes exists, that every output listed in figures/README.md is used in the paper (or excused),
that the sections follow the course order, and, while the paper is a skeleton, that main.tex holds
no prose.

Drafted with an AI assistant, see docs/ai_log.md.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
FIGURES = ROOT / "figures"

# Switch for test_no_prose_in_main_tex: True while main.tex is a skeleton (commands, comments and
# short placeholder captions only). Set to False once the author's own paragraphs are added, since
# the test would reject them.
ENFORCE_NO_PROSE = True

# Outputs listed in figures/README.md that are deliberately not in the paper (one reason per
# entry). CSV files are not floats and are not checked.
# table_lasso_coef.tex is the top 25 rows of table_lasso_coef_full.tex, which is in the appendix;
# the feature-group table (table_ablation.tex) answers the group question in the main text.
NOT_IN_PAPER: set[str] = {"table_lasso_coef.tex"}

REQUIRED_HEADINGS = [
    r"\begin{abstract}",
    r"\section{Introduction}",
    r"\section{Research question and literature}",
    r"\section{Methodology}",
    r"\section{Data set (source and cleaning)}",
    r"\section{Implementation}",
    r"\section{Results}",
    r"\section{Conclusion}",
    r"\appendix",
    r"\section{Declaration of tools}",
]


def strip_comments(text):
    """Remove LaTeX comments (an unescaped % to end of line)."""
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in text.splitlines())


def main_code():
    return strip_comments((PAPER / "main.tex").read_text())


def referenced_paths():
    """(file, path) for every input, include or includegraphics command in the .tex files."""
    out = []
    for tex in sorted(PAPER.glob("*.tex")):
        code = strip_comments(tex.read_text())
        for m in re.finditer(
            r"\\(?:input|include|includegraphics)(?:\[[^\]]*\])?\{([^}]+)\}", code
        ):
            out.append((tex.name, m.group(1)))
    return out


def test_every_referenced_path_exists():
    """A missing figure or table would break the PDF build."""
    refs = referenced_paths()
    assert refs, "main.tex references no figure or table"
    for tex, ref in refs:
        assert (PAPER / ref).is_file(), f"{tex}: {ref} does not exist"


def listed_outputs():
    """Names of the .tex tables and .pdf figures listed in the table of figures/README.md."""
    text = (FIGURES / "README.md").read_text()
    names = re.findall(r"^\| `([^`]+)`", text, flags=re.M)
    return [n for n in names if n.endswith((".tex", ".pdf"))]


def test_every_listed_output_is_in_the_paper_or_excused():
    """Every output the code writes is either used in the paper or explicitly excused."""
    used = {Path(ref).name for _, ref in referenced_paths()}
    listed = listed_outputs()
    assert listed
    missing = [n for n in listed if n not in used and n not in NOT_IN_PAPER]
    assert not missing, f"not in paper/main.tex and not in NOT_IN_PAPER: {missing}"
    assert NOT_IN_PAPER <= set(listed), "NOT_IN_PAPER names a file that is not in figures/README.md"


def test_section_headings_in_course_order():
    """Each required heading appears once, in the order the course prescribes."""
    code = main_code()
    positions = []
    for heading in REQUIRED_HEADINGS:
        assert code.count(heading) == 1, f"{heading} must appear exactly once"
        positions.append(code.index(heading))
    assert positions == sorted(positions)


def test_no_prose_in_main_tex():
    """Skeleton guard (the paper text is the author's own): outside table and figure floats,
    main.tex may hold only LaTeX commands (lines starting with a backslash), comments and blank
    lines, and no line exceeds 200 characters. Lines inside floats (captions) are not checked for
    prose. Skipped when ENFORCE_NO_PROSE is False."""
    if not ENFORCE_NO_PROSE:
        return
    body = main_code().split(r"\begin{document}", 1)[1]
    depth = 0
    for line in body.splitlines():
        assert len(line) <= 200, f"long line (prose?): {line[:60]}..."
        stripped = line.strip()
        if re.match(r"\\begin\{(table|figure)", stripped):
            depth += 1
        elif re.match(r"\\end\{(table|figure)", stripped):
            depth -= 1
        elif depth == 0 and stripped and not stripped.startswith("\\"):
            raise AssertionError(f"text outside a float (prose?): {stripped[:60]}")
