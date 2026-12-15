/*
 * Notices: messages put into the page's notices (#notices), such as the
 * error of an htmx request that failed. Gives TextLab.showNotice and
 * TextLab.showError; a notice's [data-dismiss] button removes it.
 */
(function () {
  "use strict";

  var TextLab = window.TextLab;
  var t = TextLab.t;

  var notices = document.getElementById("notices");

  var noticeLabels = { info: t("Note"), warning: t("Warning"), error: t("Error") };

  function showError(title, text) {
    showNotice("error", title, text);
  }

  function showNotice(level, title, text) {
    if (!notices) {
      return;
    }
    var notice = document.createElement("div");
    notice.className = "notice notice--" + level;
    notice.setAttribute("role", level === "error" ? "alert" : "status");
    var label = document.createElement("p");
    label.className = "label notice__label";
    label.textContent = noticeLabels[level] || noticeLabels.info;
    var body = document.createElement("div");
    body.className = "notice__body";
    var heading = document.createElement("p");
    heading.className = "notice__title";
    heading.textContent = title;
    var message = document.createElement("div");
    message.className = "notice__text";
    message.textContent = text;
    var close = document.createElement("button");
    close.className = "icon-button";
    close.type = "button";
    close.setAttribute("data-dismiss", "");
    close.setAttribute("aria-label", t("Dismiss"));
    close.textContent = "\u00d7";
    body.appendChild(heading);
    body.appendChild(message);
    notice.appendChild(label);
    notice.appendChild(body);
    notice.appendChild(close);
    notices.prepend(notice);
  }

  TextLab.showNotice = showNotice;
  TextLab.showError = showError;

  /* An error answer the server marked (X-Textlab-Notice) is a notice. */
  document.addEventListener("htmx:responseError", function (event) {
    var xhr = event.detail.xhr;
    if (xhr.getResponseHeader("X-Textlab-Notice") && window.htmx) {
      window.htmx.swap(notices, xhr.responseText, { swapStyle: "afterbegin" });
    } else {
      showError(
        t("The request failed (status {status})", { status: xhr.status }),
        t("Reload the page and try again. If it keeps failing, the session may have ended.")
      );
    }
  });

  document.addEventListener("htmx:sendError", function () {
    showError(
      t("Text Lab cannot be reached"),
      t("Check in Open OnDemand that the session still runs.")
    );
  });

  document.addEventListener("click", function (event) {
    var dismiss = event.target instanceof Element ? event.target.closest("[data-dismiss]") : null;
    var notice = dismiss ? dismiss.closest(".notice") : null;
    if (notice) {
      notice.remove();
    }
  });
})();
