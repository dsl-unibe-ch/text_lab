/*
 * Meeting Notes: citations in a summary without a recording. A citation
 * with data-goto shows the transcript line with that data-line in the
 * same result: its tab is selected, the line scrolled into view and
 * marked for a moment. (Citations with a recording play it instead,
 * through data-seek: components/player.js.)
 */
(function () {
  "use strict";

  var TextLab = window.TextLab;
  var calm = TextLab.calm;

  document.addEventListener("click", function (event) {
    var link = event.target instanceof Element ? event.target.closest("[data-goto]") : null;
    var result = link ? link.closest(".result") : null;
    if (!result) {
      return;
    }
    var line = result.querySelector("[data-line='" + link.getAttribute("data-goto") + "']");
    if (!line) {
      return;
    }
    var panel = line.closest("[role='tabpanel']");
    if (panel && panel.hidden) {
      var tab = result.querySelector("[role='tab'][aria-controls='" + panel.id + "']");
      if (tab) {
        TextLab.selectTab(tab);
      }
    }
    line.scrollIntoView({ block: "center", behavior: calm ? "auto" : "smooth" });
    line.classList.add("is-target");
    window.setTimeout(function () {
      line.classList.remove("is-target");
    }, 2000);
  });
})();
