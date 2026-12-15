/*
 * The data agents' results, in Chat and Visualize Data: their charts
 * ([data-chart]) are drawn with plotly.js, loaded only then, in the
 * page's colours; code in answers gets a Copy button (components/copy.js
 * copies); boxes the reader opened or closed (details[data-keep-open])
 * stay so when their card is replaced. Gives TextLab.keepOpen.
 */
(function () {
  "use strict";

  var TextLab = window.TextLab;
  var keptOpen = {};
  var plotlyLoading = null;

  // Details the reader opened or closed stay so when the card is replaced
  // (details[data-keep-open] with an id that stays).
  function keepOpen(scope) {
    scope.querySelectorAll("details[data-keep-open]").forEach(function (details) {
      if (Object.prototype.hasOwnProperty.call(keptOpen, details.id)) {
        details.open = keptOpen[details.id];
      }
    });
  }

  // A box the reader opened or closed stays so when its card is
  // replaced; the click opens or closes it after this.
  document.addEventListener("click", function (event) {
    var summary = event.target instanceof Element ? event.target.closest("details[data-keep-open] > summary") : null;
    if (summary && summary.parentNode.id) {
      keptOpen[summary.parentNode.id] = !summary.parentNode.open;
    }
  });

  /* Code in answers gets a Copy button. */
  function addCopyButtons(scope) {
    scope.querySelectorAll(".answer__text pre, .code-block pre").forEach(function (pre) {
      if (pre.parentNode.classList.contains("code")) {
        return;
      }
      var box = document.createElement("div");
      box.className = "code";
      pre.parentNode.insertBefore(box, pre);
      box.appendChild(pre);
      var button = document.createElement("button");
      button.type = "button";
      button.className = "text-button code__copy";
      button.setAttribute("data-copy-code", "");
      button.textContent = window.TextLab.t("Copy");
      box.appendChild(button);
    });
  }

  /* The data agents' interactive charts, drawn with plotly.js. */
  function loadPlotly(element) {
    if (window.Plotly) {
      return Promise.resolve(window.Plotly);
    }
    if (!plotlyLoading) {
      // plotly.js adds its style rules to the page unless this element is
      // there: the Content Security Policy would block them.
      if (!document.getElementById("plotly.js-style-global")) {
        var sheet = document.createElement("link");
        sheet.rel = "stylesheet";
        sheet.id = "plotly.js-style-global";
        sheet.className = "no-inline-styles";
        sheet.href = element.getAttribute("data-plotly-css");
        document.head.appendChild(sheet);
      }
      plotlyLoading = new Promise(function (resolve, reject) {
        var script = document.createElement("script");
        script.src = element.getAttribute("data-plotly");
        script.addEventListener("load", function () {
          resolve(window.Plotly);
        });
        script.addEventListener("error", function () {
          plotlyLoading = null;
          reject(new Error("plotly.js did not load"));
        });
        document.head.appendChild(script);
      });
    }
    return plotlyLoading;
  }

  function chartColours() {
    var style = window.getComputedStyle(document.body);
    var read = function (name) {
      return style.getPropertyValue(name).trim();
    };
    return {
      ink: read("--ink"),
      text: read("--ink-2"),
      rule: read("--rule"),
      strong: read("--rule-strong"),
      font: read("--font-sans")
    };
  }

  // The page's colours and type for a chart's layout, as relayout updates.
  function chartTheme(layout) {
    var colours = chartColours();
    var update = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      "font.family": colours.font,
      "font.color": colours.text,
      "title.font.color": colours.ink,
      "legend.bgcolor": "rgba(0,0,0,0)"
    };
    Object.keys(layout || {})
      .concat(["xaxis", "yaxis"])
      .forEach(function (key) {
        if (/^[xy]axis\d*$/.test(key)) {
          update[key + ".gridcolor"] = colours.rule;
          update[key + ".linecolor"] = colours.strong;
          update[key + ".zerolinecolor"] = colours.strong;
        }
      });
    return update;
  }

  function drawChart(element) {
    if (element.hasAttribute("data-drawn")) {
      return;
    }
    element.setAttribute("data-drawn", "");
    var figure = window.fetch(element.getAttribute("data-chart"), { credentials: "same-origin" }).then(
      function (response) {
        if (!response.ok) {
          throw new Error("status " + response.status);
        }
        return response.json();
      }
    );
    Promise.all([loadPlotly(element), figure])
      .then(function (loaded) {
        var Plotly = loaded[0];
        var layout = loaded[1].layout || {};
        element.textContent = "";
        return Plotly.newPlot(element, loaded[1].data || [], layout, {
          responsive: true,
          displaylogo: false
        }).then(function () {
          return Plotly.relayout(element, chartTheme(layout));
        });
      })
      .catch(function () {
        element.textContent = window.TextLab.t("The chart could not be drawn. It is in the downloads.");
      });
  }

  document.addEventListener("textlab:theme", function () {
    if (!window.Plotly) {
      return;
    }
    // The theme's colours apply once the style sheet has switched.
    window.requestAnimationFrame(function () {
      document.querySelectorAll("[data-chart][data-drawn].js-plotly-plot").forEach(function (element) {
        window.Plotly.relayout(element, chartTheme(element.layout));
      });
    });
  });

  // The data agents' results in new content: charts, code, open boxes.
  function initialiseResults(scope) {
    scope.querySelectorAll("[data-chart]").forEach(drawChart);
    addCopyButtons(scope);
    keepOpen(scope);
  }

  TextLab.keepOpen = keepOpen;
  TextLab.onInit(initialiseResults);
})();
