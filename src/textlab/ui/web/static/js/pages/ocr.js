/*
 * OCR results: a pager ([data-pager]) shows one of its [data-pager-page]
 * sections, chosen with [data-pager-select] or the [data-pager-step]
 * buttons. The outlines on a page and their text are linked by
 * components/regions.js.
 */
(function () {
  "use strict";

  function showPage(pager, index) {
    var pages = pager.querySelectorAll("[data-pager-page]");
    index = Math.max(0, Math.min(pages.length - 1, index));
    pages.forEach(function (page) {
      page.hidden = Number(page.getAttribute("data-pager-page")) !== index;
    });
    var select = pager.querySelector("[data-pager-select]");
    if (select) {
      select.value = String(index);
    }
    pager.querySelectorAll("[data-pager-step]").forEach(function (button) {
      var step = Number(button.getAttribute("data-pager-step"));
      button.disabled = (step < 0 && index === 0) || (step > 0 && index === pages.length - 1);
    });
  }

  document.addEventListener("change", function (event) {
    var target = event.target;
    if (target instanceof Element && target.matches("[data-pager-select]")) {
      showPage(target.closest("[data-pager]"), Number(target.value));
    }
  });

  document.addEventListener("click", function (event) {
    var step = event.target instanceof Element ? event.target.closest("[data-pager-step]") : null;
    if (step) {
      var pager = step.closest("[data-pager]");
      var select = pager.querySelector("[data-pager-select]");
      showPage(pager, Number(select ? select.value : 0) + Number(step.getAttribute("data-pager-step")));
    }
  });
})();
