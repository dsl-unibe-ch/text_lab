/*
 * The colour theme switch ([data-theme-toggle]): goes round system,
 * light and dark, kept in localStorage. js/theme.js applies the kept
 * theme before the page is drawn; this script labels the switch and
 * changes the theme. Every change, also of the system's own setting while
 * the theme follows it, sends textlab:theme on the document, for drawings
 * that take the page's colours (charts, graphs).
 */
(function () {
  "use strict";

  var t = window.TextLab.t;
  var themes = ["system", "light", "dark"];
  var themeNames = {
    system: t("Colour theme: as the system"),
    light: t("Colour theme: light"),
    dark: t("Colour theme: dark")
  };
  var themeShort = { system: t("Auto"), light: t("Light"), dark: t("Dark") };

  function currentTheme() {
    try {
      return window.localStorage.getItem("textlab-theme") || "system";
    } catch (error) {
      return "system";
    }
  }

  function applyTheme(theme) {
    if (theme === "system") {
      document.documentElement.removeAttribute("data-theme");
    } else {
      document.documentElement.setAttribute("data-theme", theme);
    }
    document.dispatchEvent(new CustomEvent("textlab:theme"));
    document.querySelectorAll("[data-theme-toggle]").forEach(function (button) {
      var label = themeNames[theme];
      button.setAttribute("data-current", theme);
      button.setAttribute("aria-label", label);
      button.title = label;
      var name = button.querySelector("[data-theme-name]");
      if (name) {
        name.textContent = themeShort[theme];
      }
    });
  }

  document.addEventListener("click", function (event) {
    if (!(event.target instanceof Element) || !event.target.closest("[data-theme-toggle]")) {
      return;
    }
    var next = themes[(themes.indexOf(currentTheme()) + 1) % themes.length];
    try {
      if (next === "system") {
        window.localStorage.removeItem("textlab-theme");
      } else {
        window.localStorage.setItem("textlab-theme", next);
      }
    } catch (error) {
      // The choice then lasts for this page only.
    }
    applyTheme(next);
  });

  if (window.matchMedia) {
    var darkScheme = window.matchMedia("(prefers-color-scheme: dark)");
    if (darkScheme.addEventListener) {
      darkScheme.addEventListener("change", function () {
        document.dispatchEvent(new CustomEvent("textlab:theme"));
      });
    }
  }

  applyTheme(currentTheme());
})();
