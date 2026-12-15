/*
 * The navigation on narrow screens ([data-menu-toggle] opens it,
 * [data-menu-close] closes it) and popovers: a button [data-popover]
 * shows the panel with that id, such as the job indicator's list. A click
 * elsewhere, or Escape, closes them.
 */
(function () {
  "use strict";

  function setMenu(open) {
    document.body.classList.toggle("nav-open", open);
    document.querySelectorAll("[data-menu-toggle]").forEach(function (button) {
      button.setAttribute("aria-expanded", String(open));
    });
    var backdrop = document.querySelector("[data-menu-close]");
    if (backdrop) {
      backdrop.hidden = !open;
    }
    if (open) {
      var current = document.querySelector("#sidebar [aria-current='page'], #sidebar a");
      if (current) {
        current.focus();
      }
    }
  }

  function closePopovers(except) {
    document.querySelectorAll("[data-popover]").forEach(function (button) {
      var panel = document.getElementById(button.getAttribute("data-popover"));
      if (panel && panel !== except) {
        panel.hidden = true;
        button.setAttribute("aria-expanded", "false");
      }
    });
  }

  document.addEventListener("click", function (event) {
    var target = event.target;
    if (!(target instanceof Element)) {
      return;
    }

    if (target.closest("[data-menu-toggle]")) {
      setMenu(!document.body.classList.contains("nav-open"));
      return;
    }
    if (target.closest("[data-menu-close]")) {
      setMenu(false);
      return;
    }

    var popoverButton = target.closest("[data-popover]");
    if (popoverButton) {
      var panel = document.getElementById(popoverButton.getAttribute("data-popover"));
      if (panel) {
        var open = panel.hidden;
        closePopovers(panel);
        panel.hidden = !open;
        popoverButton.setAttribute("aria-expanded", String(open));
      }
      return;
    }
    if (!target.closest(".popover")) {
      closePopovers(null);
    }
  });

  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") {
      setMenu(false);
      closePopovers(null);
    }
  });
})();
