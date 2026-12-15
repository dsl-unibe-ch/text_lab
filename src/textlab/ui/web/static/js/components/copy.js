/*
 * Copy buttons, of three kinds:
 *
 * - [data-copy] copies the <pre> of its <details>: an error's details for
 *   a problem report.
 * - [data-copy-from] copies the text of the element with that id: a
 *   translation, an answer, a page's text.
 * - [data-copy-code] copies the code beside it; components/results.js
 *   adds these to code in the data agents' answers.
 */
(function () {
  "use strict";

  var TextLab = window.TextLab;
  var t = TextLab.t;

  document.addEventListener("click", function (event) {
    var target = event.target;
    if (!(target instanceof Element)) {
      return;
    }

    var copy = target.closest("[data-copy]");
    if (copy) {
      var details = copy.closest("details");
      var text = details ? details.querySelector("pre") : null;
      if (text && navigator.clipboard) {
        navigator.clipboard.writeText(text.textContent).then(function () {
          copy.textContent = t("Copied");
        });
      }
      return;
    }

    var copyFrom = target.closest("[data-copy-from]");
    if (copyFrom) {
      var from = document.getElementById(copyFrom.getAttribute("data-copy-from"));
      if (from && navigator.clipboard) {
        var label = copyFrom.innerHTML;
        navigator.clipboard.writeText(from.textContent).then(
          function () {
            copyFrom.textContent = t("Copied");
            window.setTimeout(function () {
              copyFrom.innerHTML = label;
            }, 1500);
          },
          function () {
            TextLab.showError(t("The text could not be copied"), t("Select it and copy it yourself."));
          }
        );
      }
      return;
    }

    var copyCode = target.closest("[data-copy-code]");
    if (copyCode && navigator.clipboard) {
      var code = copyCode.parentNode.querySelector("pre");
      navigator.clipboard.writeText(code ? code.textContent : "").then(function () {
        copyCode.textContent = t("Copied");
        window.setTimeout(function () {
          copyCode.textContent = t("Copy");
        }, 1500);
      });
    }
  });
})();
