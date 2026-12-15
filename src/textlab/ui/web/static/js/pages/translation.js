/*
 * The translation editor: counts, clearing, Ctrl+Enter, translating as
 * you type, swapping the languages, the glossary's rows.
 */
(function () {
  "use strict";

  var TextLab = window.TextLab;
  var t = TextLab.t;

  /*
   * The form [data-translator] holds the source text ([data-text-source]),
   * its Translate button ([data-text-submit]) and the output pane
   * (#text-output), whose card the server replaces as the translation
   * waits, runs and ends. A finished card carries data-detected (the
   * detected language's code) and data-detected-name.
   */
  var liveDelay = 900;
  var liveTimer = 0;
  var livePending = false;

  function translator() {
    return document.querySelector("[data-translator]");
  }

  function textSubmit(form) {
    return form ? form.querySelector("[data-text-submit]") : null;
  }

  function outputCard() {
    return document.querySelector("#text-output .output");
  }

  /* Translate now, or as soon as the request in flight has ended. */
  function translateNow() {
    var form = translator();
    var button = textSubmit(form);
    var source = form ? form.querySelector("[data-text-source]") : null;
    if (!button || !source || button.closest("[hidden]") || !source.value.trim()) {
      return;
    }
    if (button.disabled) {
      livePending = true;
      return;
    }
    livePending = false;
    button.click();
  }

  function liveOn() {
    var toggle = document.querySelector("[data-live-toggle]");
    return toggle !== null && toggle.checked;
  }

  function scheduleLive() {
    window.clearTimeout(liveTimer);
    if (liveOn()) {
      liveTimer = window.setTimeout(translateNow, liveDelay);
    }
  }

  function showCount(area) {
    var count = document.getElementById(area.getAttribute("data-count"));
    if (!count) {
      return;
    }
    var limit = Number(count.getAttribute("data-limit")) || 0;
    var length = area.value.length;
    count.textContent = TextLab.number(length) + " / " + TextLab.number(limit);
    count.classList.toggle("is-near", limit > 0 && length >= limit * 0.9 && length < limit);
    count.classList.toggle("is-full", limit > 0 && length >= limit);
  }

  /* "Detect language" names the language found for the last translation. */
  function showDetected() {
    var select = document.querySelector("[data-source-language]");
    var option = select ? select.querySelector("option[value='auto']") : null;
    if (!option) {
      return;
    }
    var card = outputCard();
    var name = card ? card.getAttribute("data-detected-name") : "";
    option.textContent = name ? t("Detect language ({language})", { language: name }) : t("Detect language");
  }

  function glossaryRows(box) {
    return Array.prototype.slice.call(box.querySelectorAll(".glossary__row"));
  }

  function countGlossary(details) {
    var box = details.querySelector("[data-glossary-rows]");
    var out = details.querySelector("[data-glossary-count]");
    if (!box || !out) {
      return;
    }
    var terms = glossaryRows(box).filter(function (row) {
      var inputs = row.querySelectorAll("input");
      return inputs[0].value.trim() && inputs[1].value.trim();
    }).length;
    if (terms === 0) {
      out.textContent = t("No terms");
    } else {
      out.textContent = terms === 1 ? t("1 term") : t("{count} terms", { count: terms });
    }
    var add = details.querySelector("[data-glossary-add]");
    if (add) {
      add.disabled = glossaryRows(box).length >= Number(box.getAttribute("data-glossary-limit") || 50);
    }
  }

  function addGlossaryRow(details) {
    var box = details.querySelector("[data-glossary-rows]");
    var template = details.querySelector("[data-glossary-template]");
    if (!box || !template) {
      return null;
    }
    var row = template.content.firstElementChild.cloneNode(true);
    box.appendChild(row);
    countGlossary(details);
    row.querySelector("input").focus();
    return row;
  }

  function swapLanguages(form) {
    var source = form.querySelector("[data-source-language]");
    var target = form.querySelector("[data-target-language]");
    var card = outputCard();
    var from = source.value;
    if (from === "auto") {
      from = card ? card.getAttribute("data-detected") || "" : "";
    }
    if (!from) {
      TextLab.showNotice(
        "info",
        t("The language to swap is not known yet"),
        t("Choose it under From, or translate the text first so that it is detected.")
      );
      source.focus();
      return;
    }
    source.value = target.value;
    target.value = from;
    showDetected();
    var text = card ? card.querySelector("[data-output-text]") : null;
    var area = form.querySelector("[data-text-source]");
    if (text && area && !area.closest("[hidden]")) {
      // Translate the translation back.
      area.value = text.textContent;
      showCount(area);
      translateNow();
    }
  }

  document.addEventListener("click", function (event) {
    var target = event.target;
    if (!(target instanceof Element)) {
      return;
    }
    var form = target.closest("[data-translator]");
    if (target.closest("[data-swap-languages]") && form) {
      swapLanguages(form);
      return;
    }
    if (target.closest("[data-clear-text]") && form) {
      var area = form.querySelector("[data-text-source]");
      area.value = "";
      showCount(area);
      area.focus();
      return;
    }
    var details = target.closest("[data-glossary]");
    if (details && target.closest("[data-glossary-add]")) {
      addGlossaryRow(details);
      return;
    }
    var remove = details ? target.closest("[data-glossary-remove]") : null;
    if (remove) {
      var row = remove.closest(".glossary__row");
      if (glossaryRows(row.parentElement).length > 1) {
        var next = row.nextElementSibling || row.previousElementSibling;
        row.remove();
        if (next && next.querySelector("input")) {
          next.querySelector("input").focus();
        }
      } else {
        row.querySelectorAll("input").forEach(function (input) {
          input.value = "";
        });
        row.querySelector("input").focus();
      }
      countGlossary(details);
    }
  });

  document.addEventListener("keydown", function (event) {
    var target = event.target;
    if (!(target instanceof Element)) {
      return;
    }
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && target.matches("[data-text-source]")) {
      window.clearTimeout(liveTimer);
      translateNow();
      event.preventDefault();
      return;
    }
    // In the glossary, Enter goes on to the next field instead of sending.
    var row = event.key === "Enter" ? target.closest(".glossary__row") : null;
    if (row && target.matches("input")) {
      event.preventDefault();
      var inputs = row.querySelectorAll("input");
      if (target === inputs[0]) {
        inputs[1].focus();
      } else if (row.nextElementSibling && row.nextElementSibling.querySelector("input")) {
        row.nextElementSibling.querySelector("input").focus();
      } else {
        addGlossaryRow(row.closest("[data-glossary]"));
      }
    }
  });

  document.addEventListener("input", function (event) {
    var target = event.target;
    if (!(target instanceof Element)) {
      return;
    }
    if (target.matches("[data-text-source]")) {
      showCount(target);
      scheduleLive();
    }
    var details = target.closest("[data-glossary]");
    if (details) {
      countGlossary(details);
    }
  });

  document.addEventListener("change", function (event) {
    var target = event.target;
    if (!(target instanceof Element) || !target.closest("[data-translator]")) {
      return;
    }
    if (target.matches("[data-live-toggle]")) {
      try {
        window.localStorage.setItem("textlab-live-translation", target.checked ? "on" : "off");
      } catch (error) {
        // The choice then lasts for this page only.
      }
      if (target.checked) {
        translateNow();
      }
      return;
    }
    if (target.matches("[data-source-language]")) {
      showDetected();
    }
    // Another language or engine: translate again when typing does.
    if (target.matches("select, input[type='radio']") && target.name !== "mode") {
      scheduleLive();
    }
  });

  /* A translation that was asked for while one was being sent. */
  document.addEventListener("htmx:afterRequest", function (event) {
    if (livePending && event.detail.elt && event.detail.elt.matches("[data-text-submit]")) {
      window.setTimeout(translateNow, 0);
    }
  });

  function initialiseTranslator(scope) {
    scope.querySelectorAll("[data-text-source]").forEach(showCount);
    scope.querySelectorAll("[data-glossary]").forEach(countGlossary);
    var toggle = scope.querySelector("[data-live-toggle]");
    if (toggle) {
      try {
        toggle.checked = window.localStorage.getItem("textlab-live-translation") === "on";
      } catch (error) {
        toggle.checked = false;
      }
    }
    showDetected();
  }

  /* A finished translation that came in names the detected language. */
  document.addEventListener("textlab:update", showDetected);
  document.addEventListener("htmx:afterSettle", showDetected);

  TextLab.onStart(function () {
    initialiseTranslator(document);
  });
})();
