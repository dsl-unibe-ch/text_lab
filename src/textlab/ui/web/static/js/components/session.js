/*
 * The session's time left, in the status bar ([data-session-left]), and
 * in its last ten minutes a warning (the template #session-warning) to
 * download the session's outputs.
 */
(function () {
  "use strict";

  var TextLab = window.TextLab;
  var root = TextLab.root;
  var notices = document.getElementById("notices");

  /* The session's time left, in the status bar; red in the last 15 min. */
  function timeLeft(seconds) {
    var minutes = Math.floor(Math.max(0, seconds) / 60);
    if (minutes < 1) {
      return TextLab.t("under 1 min");
    }
    var hours = Math.floor(minutes / 60);
    minutes %= 60;
    if (hours) {
      return hours + " h " + (minutes < 10 ? "0" : "") + minutes + " min";
    }
    return minutes + " min";
  }

  /* In the session's last minutes the status bar's outputs turn red and a
     warning (the template #session-warning) asks to download them. Once
     dismissed, it stays away in this tab; the key names the session by its
     base path, which is new for every session. */
  var SESSION_WARNING_SECONDS = 10 * 60;
  var warningKey = "textlab-session-warning:" + root;

  function warningDismissed() {
    try {
      return window.sessionStorage.getItem(warningKey) === "dismissed";
    } catch (error) {
      return false;
    }
  }

  function dismissWarning() {
    try {
      window.sessionStorage.setItem(warningKey, "dismissed");
    } catch (error) {
      // The warning then comes back on the next page.
    }
  }

  function showSessionWarning(left) {
    var warning = document.querySelector("[data-session-warning]");
    if (!warning) {
      var template = document.getElementById("session-warning");
      if (!template || !notices || warningDismissed()) {
        return;
      }
      notices.prepend(template.content.cloneNode(true));
      warning = notices.querySelector("[data-session-warning]");
    }
    var countdown = warning.querySelector("[data-session-countdown]");
    if (countdown) {
      countdown.textContent = timeLeft(left);
    }
    // The download is offered once a job has finished with files.
    var download = warning.querySelector("[data-outputs-only]");
    if (download) {
      download.hidden = !document.querySelector("#session-outputs[href]");
    }
  }

  var session = document.querySelector("[data-session-left]");
  if (session) {
    var sessionEnd = Date.now() + Number(session.getAttribute("data-session-left")) * 1000;
    var countdown = session.querySelector("[data-session-countdown]");
    var statusbar = session.closest(".statusbar");
    var showTimeLeft = function () {
      var left = (sessionEnd - Date.now()) / 1000;
      if (countdown) {
        countdown.textContent = timeLeft(left);
      }
      session.classList.toggle("is-ending", left < 15 * 60);
      var closing = left < SESSION_WARNING_SECONDS;
      if (statusbar) {
        statusbar.classList.toggle("is-closing", closing);
      }
      if (closing) {
        showSessionWarning(left);
      }
    };
    showTimeLeft();
    window.setInterval(showTimeLeft, 30000);
  }

  document.addEventListener("click", function (event) {
    var target = event.target instanceof Element ? event.target : null;
    if (target && target.closest("[data-session-warning] [data-dismiss]")) {
      dismissWarning();
    }
  });
})();
