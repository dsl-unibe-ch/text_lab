/*
 * The note that a page was translated by a machine (the template
 * #language-note, on pages in another language than English): shown among
 * the notices until it is dismissed, once for each language. What was
 * dismissed is kept in localStorage, so the note does not come back in the
 * next session.
 */
(function () {
  "use strict";

  var notices = document.getElementById("notices");
  var template = document.getElementById("language-note");

  function keyOf(note) {
    return "textlab-language-note:" + note.getAttribute("data-language-note");
  }

  function dismissed(note) {
    try {
      return window.localStorage.getItem(keyOf(note)) === "dismissed";
    } catch (error) {
      return false;
    }
  }

  if (template && notices) {
    var note = template.content.querySelector("[data-language-note]");
    if (!dismissed(note)) {
      notices.appendChild(note.cloneNode(true));
    }
  }

  document.addEventListener("click", function (event) {
    var target = event.target instanceof Element ? event.target : null;
    var button = target ? target.closest("[data-language-note] [data-dismiss]") : null;
    if (button) {
      try {
        window.localStorage.setItem(keyOf(button.closest("[data-language-note]")), "dismissed");
      } catch (error) {
        // The note then comes back on the next page.
      }
    }
  });
})();
