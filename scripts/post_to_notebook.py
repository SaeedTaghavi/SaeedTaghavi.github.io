"""
scripts/post_to_notebook.py

Motivation
----------
The exercises post is meant to be worked through, and a notebook that opens in
Google Colab is the quickest way to start. The goal is to keep one source: the
post. This script turns it into a Jupyter notebook, runs the notebook from top
to bottom, and saves it with its outputs in notebooks/, from where the "Open
in Colab" badge of the post loads it. It is pursued with nbformat for the file
and nbclient for the run.

What it does
------------
* Text becomes Markdown cells and every ```python block a code cell.
* A folded solution of the post (??? success "Solution") becomes a section
  with its own heading, after an empty code cell for the reader's attempt.
* The outputs quoted in the post (```text blocks) are left out, because the
  executed cells carry the real ones.
* Links to other posts and to figures are made absolute, so that they work
  outside the site.
* Anything in the post between the comments "notebook:skip" and
  "notebook:end" is left out.

Usage
-----
    pip install nbformat nbclient ipykernel
    python scripts/post_to_notebook.py
    python scripts/post_to_notebook.py --no-run     # write the cells without executing them
"""

import argparse
import re
import textwrap
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
POSTS = ROOT / "docs" / "blog" / "posts"
SITE = "https://saeedtaghavi.xyz/blog"
REPO = "SaeedTaghavi/SaeedTaghavi.github.io"
RAW = f"https://raw.githubusercontent.com/{REPO}/master/docs/blog/posts"
COLAB = f"https://colab.research.google.com/github/{REPO}/blob/master/notebooks"
BADGE = "https://colab.research.google.com/assets/colab-badge.svg"

# The post tells its reader how the page works. The notebook needs its own version.
FOLDED_NOTE = re.compile(r"^Every solution is folded\..*$", flags=re.M)
NOTEBOOK_NOTE = (
    "Every exercise is followed by an empty cell for your own code, and then by a section called "
    "Solution. Collapse the Solution sections before you start (in Colab: View, then Collapse "
    "sections), and open one only after you have tried. Run the cells in order, because they build "
    "on each other."
)


def slug_of(post):
    match = re.search(r"^slug:\s*(\S+)", (POSTS / post).read_text(encoding="utf-8"), flags=re.M)
    return match.group(1)


def absolute(text):
    """Links to other posts go to the site, pictures to the repository."""
    text = re.sub(r"\]\(([\w.-]+\.md)(#[\w-]+)?\)",
                  lambda m: f"]({SITE}/{slug_of(m.group(1))}/{m.group(2) or ''})", text)
    figure = re.compile(
        r'<figure markdown="span">\s*!\[(.*?)\]\((img/[\w.-]+)\)\{[^}]*\}\s*<figcaption>(.*?)</figcaption>\s*</figure>',
        flags=re.S,
    )
    return figure.sub(lambda m: f"![{m.group(1)}]({RAW}/{m.group(2)})\n\n*{m.group(3).strip()}*", text)


def cells_from(text):
    """Split Markdown into cells: python blocks become code, quoted outputs are dropped."""
    text = absolute(text)  # here and not earlier: a figure inside a solution is indented until now
    cells = []
    fence = re.compile(r"^```(python|text)\n(.*?)^```\n?", flags=re.S | re.M)
    last = 0
    for m in fence.finditer(text):
        before = text[last:m.start()].strip()
        if before:
            cells.append(new_markdown_cell(before))
        if m.group(1) == "python":
            cells.append(new_code_cell(m.group(2).rstrip()))
        last = m.end()
    rest = text[last:].strip()
    if rest:
        cells.append(new_markdown_cell(rest))
    return cells


def convert(post_path, notebook_name):
    text = post_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    front, body = re.match(r"^---\n(.*?)\n---\n(.*)$", text, flags=re.S).groups()
    slug = re.search(r"^slug:\s*(\S+)", front, flags=re.M).group(1)
    body = body.replace("<!-- more -->\n", "")
    # The post points to the notebook. The notebook does not need to point to itself.
    body = re.sub(r"<!-- notebook:skip -->.*?<!-- notebook:end -->\n*", "", body, flags=re.S)
    body = FOLDED_NOTE.sub(NOTEBOOK_NOTE, body)

    # The title, then the badge and where the notebook comes from.
    title, body = re.match(r"\s*(# .*?)\n(.*)$", body, flags=re.S).groups()
    head = (
        f"{title}\n\n"
        f"[![Open in Colab]({BADGE})]({COLAB}/{notebook_name})\n\n"
        f"This notebook is the runnable version of [a post on my site]({SITE}/{slug}/). "
        "It was generated from the post, so the two say the same thing."
    )
    cells = [new_markdown_cell(head)]

    # Sections of the post alternate between plain text and folded solutions.
    solution = re.compile(r'^\?\?\? success "Solution"\n((?:(?:    .*|[ \t]*)\n)*)', flags=re.M)
    last = 0
    for m in solution.finditer(body):
        before = body[last:m.start()]
        cells += cells_from(before)
        number = re.findall(r"^## Exercise (\d+)", body[: m.start()], flags=re.M)[-1]
        cells.append(new_code_cell(f"# Your code for exercise {number}\n"))
        inner = textwrap.dedent(m.group(1))
        cells.append(new_markdown_cell(f"### Solution to exercise {number}"))
        cells += cells_from(inner)
        last = m.end()
    cells += cells_from(body[last:])

    notebook = new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    notebook.metadata["language_info"] = {"name": "python"}
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--post", default="ml-notes-02-linear-regression-exercises.md")
    parser.add_argument("--no-run", action="store_true", help="write the notebook without executing it")
    args = parser.parse_args()

    name = Path(args.post).with_suffix(".ipynb").name
    notebook = convert(POSTS / args.post, name)
    if not args.no_run:
        from nbclient import NotebookClient

        NotebookClient(notebook, timeout=600, kernel_name="python3").execute()
    for i, cell in enumerate(notebook.cells):  # the same file every time it is regenerated
        cell.metadata.clear()
        cell["id"] = f"cell-{i:03d}"
        if cell.cell_type == "code":
            for output in cell.outputs:
                output.pop("metadata", None) if output.output_type == "stream" else None
    nbformat.validate(notebook)
    out = ROOT / "notebooks" / name
    out.parent.mkdir(exist_ok=True)
    nbformat.write(notebook, out)
    kinds = [c.cell_type for c in notebook.cells]
    print(f"saved {out}: {kinds.count('markdown')} text cells, {kinds.count('code')} code cells")


if __name__ == "__main__":
    main()
