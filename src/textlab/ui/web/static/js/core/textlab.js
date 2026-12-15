/*
 * The namespace window.TextLab, which the UI's other scripts share.
 *
 * The behaviour of the web UI that htmx does not cover lives in small
 * scripts, one per component (components/, loaded on every page by
 * base.html) or per page (pages/, loaded by that page's template in the
 * block "scripts"). Each is a function that runs once, wires itself
 * through data- attributes and listeners on the document, and takes what
 * it shares from here. There are no inline scripts: the Content Security
 * Policy forbids them.
 *
 * Load order (all with "defer", so in this order once the page is read):
 * core/textlab.js, core/notices.js, components/*.js, the page's script,
 * core/start.js last.
 *
 * What TextLab holds:
 *
 * - root: the base path the app is mounted under.
 * - calm: true when the reader asked for reduced motion.
 * - t(message, values): a text in the page's language. message is the
 *   English text, written out in the call so scripts/ui_messages.py finds
 *   it; {name} in it is replaced by values.name.
 * - number(value): a whole number with its thousands separated.
 * - fileSize(bytes), duration(seconds): text for sizes and times.
 * - showNotice(level, title, text), showError(title, text): from
 *   core/notices.js.
 * - selectTab(tab): from components/tabs.js.
 * - keepOpen(scope): from components/results.js.
 * - onInit(fn): fn(scope) runs on the document at the start and on every
 *   element htmx puts into the page, to set up the new content.
 * - onStart(fn): fn() runs once at the start, after the first onInit.
 *
 * Events on the document, for scripts that act on others' changes:
 *
 * - textlab:theme: the colour theme changed (components/theme-switch.js).
 * - textlab:beforeupdate, textlab:update: before and after the job
 *   stream puts an update into the page (components/jobs.js).
 */
(function () {
  "use strict";

  var initialisers = [];
  var starters = [];

  /* ---- Language ------------------------------------------------------- */

  /* The translations of the scripts' texts; a page in English has none. */
  var messages = JSON.parse(document.body.getAttribute("data-messages") || "{}");

  function t(message, values) {
    return (messages[message] || message).replace(/\{(\w+)\}/g, function (place, name) {
      return values && name in values ? String(values[name]) : place;
    });
  }

  /* ---- Formatting ----------------------------------------------------- */

  function number(value) {
    var language = document.documentElement.lang || "en";
    return value.toLocaleString(language === "de" ? "de-CH" : language);
  }

  function fileSize(bytes) {
    if (bytes < 1000) {
      return t("{count} bytes", { count: bytes });
    }
    var units = ["kB", "MB", "GB", "TB"];
    var size = bytes;
    for (var index = 0; index < units.length; index += 1) {
      size /= 1000;
      if (size < 1000 || index === units.length - 1) {
        return size.toFixed(1).replace(/\.0$/, "") + " " + units[index];
      }
    }
    return t("{count} bytes", { count: bytes });
  }

  function duration(seconds) {
    seconds = Math.max(0, Math.floor(seconds));
    var hours = Math.floor(seconds / 3600);
    var minutes = Math.floor((seconds % 3600) / 60);
    var rest = seconds % 60;
    var pad = function (value) {
      return value < 10 ? "0" + value : String(value);
    };
    if (hours) {
      return hours + " h " + pad(minutes) + " min";
    }
    if (minutes) {
      return minutes + " min " + pad(rest) + " s";
    }
    return rest + " s";
  }

  /* ---- Set-up --------------------------------------------------------- */

  /* Run every onInit function on scope: the document, or new content. */
  function initialise(scope) {
    initialisers.forEach(function (fn) {
      fn(scope);
    });
  }

  /* Run once, from core/start.js: set up the page, then start. */
  function start() {
    initialise(document);
    starters.forEach(function (fn) {
      fn();
    });
  }

  window.TextLab = {
    root: document.body.getAttribute("data-root") || "",
    calm: Boolean(
      window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches
    ),
    t: t,
    number: number,
    fileSize: fileSize,
    duration: duration,
    onInit: function (fn) {
      initialisers.push(fn);
    },
    onStart: function (fn) {
      starters.push(fn);
    },
    initialise: initialise,
    start: start
  };
})();
