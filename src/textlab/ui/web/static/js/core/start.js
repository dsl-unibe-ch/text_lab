/*
 * Starts the UI's scripts: loaded last (base.html), once every component
 * and the page's script have registered with TextLab.onInit and
 * TextLab.onStart. New content htmx puts into the page is set up as it
 * comes (htmx.onLoad).
 */
(function () {
  "use strict";

  var TextLab = window.TextLab;

  TextLab.start();
  if (window.htmx) {
    window.htmx.onLoad(function (element) {
      if (element instanceof Element && element !== document.body) {
        TextLab.initialise(element);
      }
    });
  }
})();
