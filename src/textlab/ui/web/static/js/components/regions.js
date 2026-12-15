/*
 * Linked regions: elements with the same data-region in one result, such
 * as an outline on an OCR page image and the block of its text, or a topic
 * across a topic model's charts and lists, are marked together while one
 * is pointed at. Clicking an outline (.box) brings its text into view.
 */
(function () {
  "use strict";

  var calm = window.TextLab.calm;

  function linkRegion(element, on) {
    var result = element.closest(".result") || document;
    var id = element.getAttribute("data-region");
    result.querySelectorAll("[data-region='" + id + "']").forEach(function (other) {
      other.classList.toggle("is-linked", on);
    });
  }

  document.addEventListener("click", function (event) {
    var box = event.target instanceof Element ? event.target.closest(".box[data-region]") : null;
    if (box) {
      var page = box.closest("[data-pager-page], [role='tabpanel']") || document;
      var block = page.querySelector("[data-region='" + box.getAttribute("data-region") + "']:not(.box)");
      if (block) {
        block.scrollIntoView({ block: "nearest", behavior: calm ? "auto" : "smooth" });
      }
    }
  });

  document.addEventListener("mouseover", function (event) {
    var region = event.target instanceof Element ? event.target.closest("[data-region]") : null;
    if (region) {
      linkRegion(region, true);
    }
  });

  document.addEventListener("mouseout", function (event) {
    var region = event.target instanceof Element ? event.target.closest("[data-region]") : null;
    if (region) {
      linkRegion(region, false);
    }
  });
})();
