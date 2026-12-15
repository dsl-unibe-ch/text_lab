/*
 * Help behind an "i": the macro "help" (components/macros.html) is a
 * wrapper [data-help] with a button [data-help-toggle] and a card
 * [data-help-card], a popover that this script shows and places.
 *
 * - Pointing at the button shows the card; it goes once the pointer has
 *   left both, so a link in it can be reached.
 * - A click, a tap, or Enter on the button keeps it until the next one, a
 *   click elsewhere, Escape, or the focus moving on.
 *
 * One card is shown at a time.
 */
(function () {
  "use strict";

  /* How long the pointer rests before a card shows, and how long the card
     stays once it has left, in milliseconds. */
  var OPEN_AFTER = 120;
  var CLOSE_AFTER = 250;
  /* The space between the button and its card, and to the window's edge. */
  var GAP = 6;
  var EDGE = 12;

  var shown = null;
  var kept = false;
  var opening = null;
  var closing = null;

  function part(help, name) {
    return help.querySelector("[data-help-" + name + "]");
  }

  function clearTimers() {
    window.clearTimeout(opening);
    window.clearTimeout(closing);
    opening = null;
    closing = null;
  }

  /* Put the card below its button, or above where there is more room, and
     inside the window. */
  function place(help) {
    var button = part(help, "toggle").getBoundingClientRect();
    var card = part(help, "card");
    var page = document.documentElement;
    var below = page.clientHeight - button.bottom;
    var above = card.offsetHeight + GAP + EDGE > below && button.top > below;
    var top = above ? button.top - GAP - card.offsetHeight : button.bottom + GAP;
    var left = Math.min(button.left, page.clientWidth - card.offsetWidth - EDGE);
    card.style.top = top + window.scrollY + "px";
    card.style.left = Math.max(left, EDGE) + window.scrollX + "px";
  }

  function hide() {
    clearTimers();
    if (!shown) {
      return;
    }
    var help = shown;
    shown = null;
    kept = false;
    /* htmx may have taken it out of the page meanwhile. */
    if (help.isConnected) {
      part(help, "card").hidePopover();
      part(help, "toggle").setAttribute("aria-expanded", "false");
    }
  }

  function show(help, keep) {
    clearTimers();
    if (shown !== help) {
      hide();
      if (!help.isConnected) {
        return;
      }
      part(help, "card").showPopover();
      part(help, "toggle").setAttribute("aria-expanded", "true");
      place(help);
      shown = help;
    }
    kept = keep;
  }

  function helpAt(target) {
    return target instanceof Element ? target.closest("[data-help]") : null;
  }

  document.addEventListener("pointerover", function (event) {
    if (event.pointerType === "touch") {
      return;
    }
    var help = helpAt(event.target);
    window.clearTimeout(opening);
    if (help) {
      window.clearTimeout(closing);
      closing = null;
      if (help !== shown) {
        opening = window.setTimeout(show, OPEN_AFTER, help, false);
      }
    } else if (shown && !kept && closing === null) {
      closing = window.setTimeout(hide, CLOSE_AFTER);
    }
  });

  document.addEventListener("click", function (event) {
    var help = helpAt(event.target);
    if (help && event.target.closest("[data-help-toggle]")) {
      if (help === shown && kept) {
        hide();
      } else {
        show(help, true);
      }
    } else if (help !== shown) {
      hide();
    }
  });

  document.addEventListener("focusin", function (event) {
    if (shown && helpAt(event.target) !== shown) {
      hide();
    }
  });

  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape" && shown) {
      var button = part(shown, "toggle");
      var inside = shown.contains(document.activeElement);
      hide();
      if (inside) {
        button.focus();
      }
    }
  });

  window.addEventListener("resize", function () {
    if (shown && shown.isConnected) {
      place(shown);
    }
  });
})();
