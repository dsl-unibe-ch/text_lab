/*
 * Jobs: live updates of their cards and the job indicator, and their
 * running times.
 *
 * One server-sent event stream per page, open only while a job of the
 * session waits or runs (an element with data-job-active is on the page).
 * Browsers allow only six connections to the portal for all its tabs, so
 * a page never holds more than one. Around each update the document gets
 * textlab:beforeupdate and textlab:update, for a page's own script to
 * act on what changed (Chat follows its reply). A card the page has in
 * the same version (data-version) is not replaced at all, so its charts
 * are not drawn again, nor its player reset.
 */
(function () {
  "use strict";

  var TextLab = window.TextLab;
  var root = TextLab.root;
  var duration = TextLab.duration;

  /* ---- Live job updates ----------------------------------------------- */

  var stream = null;

  function closeStream() {
    if (stream) {
      stream.close();
      stream = null;
    }
  }

  function openStream() {
    var page = document.body.getAttribute("data-page") || "";
    stream = new EventSource(root + "/events?page=" + encodeURIComponent(page));
    stream.addEventListener("update", function (event) {
      // The data holds out-of-band fragments only: job cards and the job
      // indicator, each replacing the element with its id.
      document.dispatchEvent(new CustomEvent("textlab:beforeupdate"));
      window.htmx.swap(document.body, event.data, { swapStyle: "none" });
      document.dispatchEvent(new CustomEvent("textlab:update"));
      syncStream();
    });
    stream.addEventListener("idle", closeStream);
    stream.addEventListener("error", function () {
      // The browser reconnects by itself after network errors. A stream it
      // gave up on was refused: the login ended or the server stopped.
      if (stream && stream.readyState === EventSource.CLOSED) {
        closeStream();
        window.location.reload();
      }
    });
  }

  function syncStream() {
    if (!window.htmx || !window.EventSource) {
      return;
    }
    var active = document.querySelector("[data-job-active]") !== null;
    if (active && !stream) {
      openStream();
    } else if (!active && stream) {
      closeStream();
    }
  }

  document.addEventListener("htmx:afterSettle", syncStream);
  window.addEventListener("pagehide", closeStream);

  /* Running times count on between updates. */
  var counters = new WeakMap();
  window.setInterval(function () {
    var now = Date.now();
    document.querySelectorAll("[data-elapsed]").forEach(function (element) {
      if (!counters.has(element)) {
        counters.set(element, now - Number(element.getAttribute("data-elapsed")) * 1000);
      }
      element.textContent = duration((now - counters.get(element)) / 1000);
    });
  }, 1000);

  // An event stream that opens sends every card of the page; one the page
  // has in the same version stays, so its charts are not drawn again, nor
  // its player reset.
  document.addEventListener("htmx:oobBeforeSwap", function (event) {
    var target = event.detail.target;
    var incoming = event.detail.fragment ? event.detail.fragment.firstElementChild : null;
    if (
      target instanceof Element &&
      incoming &&
      target.hasAttribute("data-version") &&
      target.getAttribute("data-version") === incoming.getAttribute("data-version")
    ) {
      event.detail.shouldSwap = false;
    }
  });

  TextLab.onStart(syncStream);
})();
