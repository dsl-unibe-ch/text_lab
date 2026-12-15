/*
 * Form helpers:
 *
 * - Drop zones ([data-dropzone]) list the files chosen, with their sizes,
 *   and refuse types and sizes the page does not take.
 * - Upload progress ([data-upload-progress] in the form).
 * - Switches ([data-switch]) that show the parts of a form for a choice,
 *   check boxes that reveal a part ([data-reveal]), readouts that follow
 *   a choice ([data-readout]) and the values of ranges.
 * - Check boxes of one name ticked or cleared together ([data-check]),
 *   with their count ([data-check-count]), such as the columns of a table
 *   to analyze.
 * - Buttons that fill a field ([data-fill]).
 */
(function () {
  "use strict";

  var TextLab = window.TextLab;
  var t = TextLab.t;
  var fileSize = TextLab.fileSize;

  function listFiles(input) {
    var zone = input.closest("[data-dropzone]");
    var list = document.querySelector("[data-file-list='" + input.id + "']");
    var errorLine = document.querySelector("[data-file-error='" + input.id + "']");
    var limit = zone ? Number(zone.getAttribute("data-max-bytes")) : 0;
    var accepted = (input.getAttribute("accept") || "")
      .split(",")
      .map(function (item) {
        return item.trim().toLowerCase();
      })
      .filter(Boolean);
    var problem = "";
    if (list) {
      list.textContent = "";
    }
    Array.prototype.forEach.call(input.files || [], function (file) {
      var name = file.name.toLowerCase();
      var typeOk = !accepted.length || accepted.some(function (suffix) {
        return name.endsWith(suffix);
      });
      var sizeOk = !limit || file.size <= limit;
      if (!typeOk) {
        problem = t("{name} is not a type this page reads ({types}).", {
          name: file.name,
          types: accepted.join(", ")
        });
      } else if (!sizeOk) {
        problem = t("{name} is larger than {size}.", { name: file.name, size: fileSize(limit) });
      }
      if (list) {
        var item = document.createElement("li");
        item.className = "file-chip" + (typeOk && sizeOk ? "" : " file-chip--error");
        var label = document.createElement("span");
        label.className = "file-chip__name";
        label.textContent = file.name;
        var size = document.createElement("span");
        size.className = "file-chip__size";
        size.textContent = fileSize(file.size);
        item.appendChild(label);
        item.appendChild(size);
        list.appendChild(item);
      }
    });
    input.setCustomValidity(problem);
    if (errorLine) {
      errorLine.textContent = problem;
      errorLine.hidden = !problem;
    }
  }

  /* A switch ([data-switch], naming a radio group) shows its [data-when]
     parts that list the chosen value. Switches can be nested: a part
     belongs to the closest switch around it. */
  function applySwitch(form) {
    var name = form.getAttribute("data-switch");
    var chosen = form.querySelector("input[name='" + name + "']:checked");
    var value = chosen ? chosen.value : "";
    form.querySelectorAll("[data-when]").forEach(function (part) {
      if (part.parentElement.closest("[data-switch]") !== form) {
        return;
      }
      var shown = part.getAttribute("data-when").split(" ").indexOf(value) !== -1;
      part.hidden = !shown;
      // Controls in hidden parts are neither checked nor sent.
      part.querySelectorAll("input, select, textarea, button").forEach(function (control) {
        control.disabled = !shown;
      });
      if (part.matches("button")) {
        part.disabled = !shown;
      }
    });
    // Showing a part enabled every control in it, also those of the
    // parts a switch inside it hides; let that switch hide them again.
    form.querySelectorAll("[data-switch]").forEach(function (inner) {
      if (inner.closest("[hidden]") === null) {
        applySwitch(inner);
      }
    });
  }

  function applyReveal(input) {
    var target = document.getElementById(input.getAttribute("data-reveal"));
    if (target) {
      target.hidden = !input.checked;
    }
  }

  /* A select with data-readout shows its option's data-readout-text in
     the element with that id, such as the model a language uses; a radio
     button with data-readout shows its own, when it is checked. */
  function showReadout(control) {
    var readout = document.getElementById(control.getAttribute("data-readout"));
    var source = control.matches("select") ? control.options[control.selectedIndex] : control;
    if (!readout || !source || (control.type === "radio" && !control.checked)) {
      return;
    }
    readout.textContent = source.getAttribute("data-readout-text") || "";
  }

  function showRange(input) {
    document.querySelectorAll("[data-output-of='" + input.id + "']").forEach(function (output) {
      output.textContent = input.value;
    });
  }

  document.addEventListener("change", function (event) {
    var target = event.target;
    if (!(target instanceof Element)) {
      return;
    }
    if (target.matches("[data-dropzone] input[type='file']")) {
      listFiles(target);
    }
    if (target.matches("[data-reveal]")) {
      applyReveal(target);
    }
    if (target.matches("select[data-readout], input[type='radio'][data-readout]")) {
      showReadout(target);
    }
    var switchForm = target.closest("[data-switch]");
    if (switchForm && target.name === switchForm.getAttribute("data-switch")) {
      applySwitch(switchForm);
    }
    if (target.matches("input[type='checkbox'][name]")) {
      countChecks(target.closest("form") || document, target.name);
    }
  });

  /* A group of check boxes of one name: buttons with data-check="all" or
     "none" and data-check-name tick or clear them all, and an element with
     data-check-count="name" says how many of them are ticked. */
  function checkBoxes(scope, name) {
    return Array.prototype.filter.call(
      scope.querySelectorAll("input[type='checkbox']"),
      function (box) {
        return box.name === name;
      }
    );
  }

  function countChecks(scope, name) {
    var readout = Array.prototype.find.call(scope.querySelectorAll("[data-check-count]"), function (element) {
      return element.getAttribute("data-check-count") === name;
    });
    if (!readout) {
      return;
    }
    var boxes = checkBoxes(scope, name);
    var ticked = boxes.filter(function (box) {
      return box.checked;
    }).length;
    readout.textContent = t("{count} of {total}", { count: ticked, total: boxes.length });
  }

  document.addEventListener("input", function (event) {
    if (event.target instanceof Element && event.target.matches("input[type='range']")) {
      showRange(event.target);
    }
  });

  ["dragenter", "dragover"].forEach(function (type) {
    document.addEventListener(type, function (event) {
      var zone = event.target instanceof Element ? event.target.closest("[data-dropzone]") : null;
      if (zone) {
        zone.classList.add("is-dragover");
      }
    });
  });
  ["dragleave", "drop"].forEach(function (type) {
    document.addEventListener(type, function (event) {
      var zone = event.target instanceof Element ? event.target.closest("[data-dropzone]") : null;
      if (zone) {
        zone.classList.remove("is-dragover");
      }
    });
  });

  /* Upload progress: a form with [data-upload-progress] inside shows it. */
  document.addEventListener("htmx:xhr:progress", function (event) {
    var form = event.target instanceof Element ? event.target.closest("form") : null;
    var box = form ? form.querySelector("[data-upload-progress]") : null;
    if (!box || !event.detail.lengthComputable || !event.detail.total) {
      return;
    }
    var share = event.detail.loaded / event.detail.total;
    box.hidden = share >= 1;
    box.querySelector("progress").value = share;
    box.querySelector("[data-upload-progress-text]").textContent = t(
      "Uploading: {done} of {total}",
      { done: fileSize(event.detail.loaded), total: fileSize(event.detail.total) }
    );
  });

  document.addEventListener("htmx:afterRequest", function (event) {
    var form = event.target instanceof Element ? event.target.closest("form") : null;
    var box = form ? form.querySelector("[data-upload-progress]") : null;
    if (box) {
      box.hidden = true;
    }
    var sent = event.detail.elt === form || (event.detail.elt && event.detail.elt.hasAttribute("hx-encoding"));
    if (form && event.detail.successful && form.hasAttribute("data-upload-form") && sent) {
      // The files are sent; the settings stay for the next one.
      form.querySelectorAll("[data-dropzone] input[type='file']").forEach(function (input) {
        input.value = "";
        listFiles(input);
      });
    }
  });

  document.addEventListener("click", function (event) {
    var target = event.target;
    if (!(target instanceof Element)) {
      return;
    }
    var check = target.closest("[data-check]");
    if (check) {
      var group = check.closest("form") || document;
      var name = check.getAttribute("data-check-name");
      var boxes = checkBoxes(group, name);
      boxes.forEach(function (input) {
        input.checked = check.getAttribute("data-check") === "all";
      });
      countChecks(group, name);
      if (boxes.length) {
        // A form that acts on changes, such as a graph's options, does.
        boxes[0].dispatchEvent(new Event("change", { bubbles: true }));
      }
      return;
    }
    // A button with data-fill puts its data-fill-value into the field with
    // that id, such as a downloaded model's name into the model field.
    var fill = target.closest("[data-fill]");
    if (fill) {
      var field = document.getElementById(fill.getAttribute("data-fill"));
      if (field) {
        field.value = fill.getAttribute("data-fill-value") || "";
        field.dispatchEvent(new Event("input", { bubbles: true }));
        field.focus();
      }
    }
  });

  TextLab.onInit(function (scope) {
    scope.querySelectorAll("[data-reveal]").forEach(applyReveal);
    scope.querySelectorAll("[data-switch]").forEach(applySwitch);
    scope.querySelectorAll("input[type='range']").forEach(showRange);
    scope.querySelectorAll("select[data-readout], input[type='radio'][data-readout]").forEach(showReadout);
  });
})();
