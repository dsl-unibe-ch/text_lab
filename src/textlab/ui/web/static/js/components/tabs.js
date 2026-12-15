/*
 * Tabs: a [role='tablist'] of [role='tab'] buttons, each naming its panel
 * in aria-controls. A click or the arrow keys select a tab and show its
 * panel. Gives TextLab.selectTab.
 */
(function () {
  "use strict";

  var TextLab = window.TextLab;

  function selectTab(tab) {
    var list = tab.closest("[role='tablist']");
    list.querySelectorAll("[role='tab']").forEach(function (other) {
      var selected = other === tab;
      other.setAttribute("aria-selected", String(selected));
      other.tabIndex = selected ? 0 : -1;
      var panel = document.getElementById(other.getAttribute("aria-controls"));
      if (panel) {
        panel.hidden = !selected;
      }
    });
  }

  TextLab.selectTab = selectTab;

  document.addEventListener("click", function (event) {
    var tab = event.target instanceof Element ? event.target.closest("[role='tab']") : null;
    if (tab) {
      selectTab(tab);
    }
  });

  document.addEventListener("keydown", function (event) {
    var tab = event.target instanceof Element ? event.target.closest("[role='tab']") : null;
    if (tab && (event.key === "ArrowRight" || event.key === "ArrowLeft")) {
      var tabs = Array.prototype.slice.call(
        tab.closest("[role='tablist']").querySelectorAll("[role='tab']")
      );
      var step = event.key === "ArrowRight" ? 1 : -1;
      var next = tabs[(tabs.indexOf(tab) + step + tabs.length) % tabs.length];
      selectTab(next);
      next.focus();
      event.preventDefault();
    }
  });
})();
