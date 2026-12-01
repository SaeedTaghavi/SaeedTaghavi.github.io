// MathJax configuration for pymdownx.arithmatex (generic mode).
window.MathJax = {
  // \boldsymbol (bold Greek, e.g. a vector of basis functions) is loaded up
  // front: left to MathJax's autoload it shows as red, undefined text.
  loader: { load: ["[tex]/boldsymbol"] },
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
    packages: { "[+]": ["boldsymbol"] },
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex",
  },
};

document$.subscribe(() => {
  if (!window.MathJax.typesetPromise) return;
  MathJax.startup.output.clearCache();
  MathJax.typesetClear();
  MathJax.texReset();
  MathJax.typesetPromise();
});
